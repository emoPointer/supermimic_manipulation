"""Check hinge-state world models against CLab's measured poses, expert and contact sensors.

From proto/ with the CLab-kuka Python environment and CUDA, run
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest --rootdir=. -q -s test_articulated_mdp.py`.
For the FP32 training controller's 4,096-row transition, use a fresh Inductor cache
and run `TRITON_DEFAULT_FP_FUSION=0 python test_articulated_mdp.py knob_turn`
or substitute door_open. Add `--replay <batch.pt> ... --audit <report.csv>` to
recheck recorded batches on CPU, or add `--replay-device cuda` for GPU replay.
The expert tests save tensors and a disagreement CSV under pytest's temporary
directory. Replay writes or replaces the audit CSV. Positions are metres in iiwa_link_0,
hinge angles are radians, angular speeds are rad/s, and time counts 20 Hz policy steps.
"""

import argparse
import csv
from collections import Counter
from functools import partial
from pathlib import Path

import pytest
import torch
from clab.cell import names
from clab.control.actions import arm_term
from clab.env.make import reset_episodes
from clab.env.task import robot_touches, rotation_z
from clab.eval.graph_step import GraphStep
from clab.tasks.door_open import task as door
from clab.tasks.knob_turn import task as knob
from mjlab.envs import ManagerBasedRlEnv
from test_kuka_mdp import (
    _check_imagined_gradients,
    _check_mixed,
    _expert_action,
    _mixed_trace,
    _relative_env_cfg,
    benchmark_transition,
)

from clab.tasks import load_task

TASKS = ("knob_turn", "door_open")


def _direct_actor_frame(env, task):
    from kuka_mdp import actor_frame

    model, data = env.sim.mj_model, env.sim.data
    if task == "knob_turn":
        body = model.body("knob/knob").id
        obj = data.xpos[:, body]
        obj_r = data.xmat[:, body].reshape(-1, 3, 3)
        goal, goal_r = obj, rotation_z(knob.goal_angle(env))
    else:
        bar = model.geom("cabinet/handle_collision_0").id
        obj = data.geom_xpos[:, bar]
        obj_r = data.geom_xmat[:, bar].reshape(-1, 3, 3)
        pivot = data.xpos[:, model.body("cabinet/door").id]
        # Rotate the measured pull around the measured pivot to the expert's endpoint.
        # Double products keep this reference independent of the MLP's TF32 mode.
        turn = rotation_z(door.door_angle(env).double() - door.EXPERT_ANGLE)
        goal = (pivot + (turn @ (obj - pivot).double().unsqueeze(-1)).squeeze(-1)).float()
        goal_r = (turn @ obj_r.double()).float()
    tcp = model.site("robot/" + names.TCP_SITE).id
    tendon = model.tendon("robot/" + names.GRIPPER_TENDON).id
    return actor_frame(
        obj,
        obj_r,
        goal,
        goal_r,
        env.action_manager.action,
        arm_term(env).joint_state()[0],
        data.ten_length[:, tendon, None],
        data.site_xpos[:, tcp],
        data.site_xmat[:, tcp].reshape(-1, 3, 3),
    )


@pytest.mark.parametrize("task_name", TASKS)
@torch.inference_mode()
def test_live_mixed(task_name, tmp_path):
    from capture import KukaAdapter

    task = load_task(task_name)
    env = ManagerBasedRlEnv(_relative_env_cfg(task), device="cuda:0")
    try:
        adapter = KukaAdapter(env)
        graph = GraphStep(env)
        trace = _mixed_trace(
            env,
            task,
            adapter,
            frame_reader=partial(_direct_actor_frame, task=task_name),
            step=graph.step,
        )
        path = tmp_path / f"{task_name}_mixed.pt"
        torch.save(tuple(t.cpu() for t in trace), path)
        print(f"{task_name} mixed trace: {path}", flush=True)
        original = torch.backends.cuda.matmul.allow_tf32
        try:
            for tf32 in (False, True):
                torch.backends.cuda.matmul.allow_tf32 = tf32
                print(f"{task_name} TF32={tf32} {graph.stats}", flush=True)
                errors = _check_mixed(adapter.mdp, trace)
                assert max(errors[key] for key in adapter.mdp.delta.slices) == 0
        finally:
            torch.backends.cuda.matmul.allow_tf32 = original
    finally:
        env.close()


def _native_terms(task, env):
    if task.name == "knob_turn":
        terms = knob.success_terms(env)
        return torch.stack((terms["on_mark"], terms["still"], terms["released"]), -1)
    state = env.scene["cabinet"].data
    return torch.stack(
        (
            state.joint_pos[:, 0] >= door.SUCCESS_ANGLE,
            state.joint_vel[:, 0].abs() <= 0.1,
            ~robot_touches(env, "cabinet"),
        ),
        -1,
    )


def _collect_batch(task, env, adapter, graph, first):
    seeds = list(range(first, first + env.num_envs))
    reset_episodes(env, seeds)
    expert, arm = task.expert(env), arm_term(env)
    phase_name = "turn" if task.name == "knob_turn" else "swing"
    phase = next(i for i, item in enumerate(expert.phases) if item.name == phase_name)
    _, context = adapter.read()
    active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    native_count = torch.zeros_like(active, dtype=torch.int32)
    rows = []
    mismatches = active.new_zeros((), dtype=torch.long)
    for _ in range(adapter.mdp.max_steps):
        action = _expert_action(expert, arm)
        graph.step(action)
        state = adapter.post_step()
        native = _native_terms(task, env)
        mismatches += (native.all(-1) != adapter.native_candidate).sum()
        phase_contact = (expert.index == phase) & (action[:, 6] < 0) & ~native[:, 2]
        native_count = native.all(-1) * (native_count + 1)
        mismatches += (native_count != adapter.native_counter).sum()
        rows.append((state, native, active, phase_contact, native_count))
        active = active & (native_count < adapter.mdp.required_steps)
    assert int(mismatches) == 0
    state, native, active_steps, phase_contact, native_count = (
        torch.stack(items).cpu() for items in zip(*rows, strict=True)
    )
    return dict(
        first=first,
        context=context.cpu(),
        state=state,
        native=native,
        active=active_steps,
        phase_contact=phase_contact,
        successes=int((~active).sum()),
        native_count=native_count,
    )


def _compare_batch(mdp, record, device, audit):
    steps, worlds = record["active"].shape
    native = record["native"].flatten(0, 1)
    active = record["active"].flatten()
    context = record["context"].to(device)
    state = record["state"].flatten(0, 1)
    phase_contact = record["phase_contact"].flatten()
    names = ("on_mark" if mdp.task == "knob_turn" else "open", "still", "released")
    totals = torch.zeros(4, dtype=torch.long)
    all_hits = torch.empty_like(active)
    held, openings = [], []
    for idx in torch.arange(len(active)).split(256):
        s, c = state[idx].to(device), context[idx.to(device) % worlds]
        checks = native[idx]
        surrogate = (mdp._candidate(s, c) > 0.5).cpu()
        all_hits[idx] = surrogate
        native_hit = checks.all(-1)
        cell = 2 * native_hit.long() + surrogate.long()
        totals += torch.bincount(cell[active[idx]], minlength=4)
        mismatched = active[idx] & (surrogate != native_hit)
        if mismatched.any():
            m = mismatched.to(device)
            margins = mdp._candidate_margins(s[m], c[m])
            estimated = torch.stack(
                (margins[names[0]] >= 0, margins["still"] >= 0, margins["released"] > 0), -1
            ).cpu()
            assert torch.equal(estimated.all(-1), surrogate[mismatched])
            for row, native_checks, predicted in zip(
                idx[mismatched].tolist(),
                checks[mismatched].tolist(),
                estimated.tolist(),
                strict=True,
            ):
                source = "native_only" if all(native_checks) else "surrogate_only"
                failed = predicted if source == "native_only" else native_checks
                failure = "+".join(name for name, ok in zip(names, failed, strict=True) if not ok)
                audit.append((record["first"] + row % worlds, 1 + row // worlds, source, failure))
        swinging = (active[idx] & phase_contact[idx]).to(device)
        if swinging.any():
            grasp, opening = mdp._grasp(s[swinging], c[swinging])
            held.append(grasp.cpu())
            openings.append(opening.cpu())
    holds = all_hits.reshape(steps, worlds).unfold(0, mdp.required_steps, 1).all(-1).any(0).sum()
    full_counts = torch.bincount(2 * native.all(-1).long() + all_hits.long(), minlength=4)
    print(
        f"{mdp.task} seeds {record['first']}..{record['first'] + worlds - 1}: "
        f"{steps} vector steps, native holds={record['successes']}, surrogate holds={int(holds)} "
        f"[neither, surrogate-only, native-only, both]={totals.tolist()}",
        flush=True,
    )
    return totals, full_counts, torch.cat(held), torch.cat(openings), int(holds)


def _compare_records(mdp, records, device, report):
    audit, batches = [], []
    wins = episodes = 0
    for record in records:
        batches.append(_compare_batch(mdp, record, device, audit))
        wins += record["successes"]
        episodes += len(record["context"])
    counts, full_counts, held, openings, surrogate_holds = zip(*batches, strict=True)
    counts = torch.stack(counts).sum(0)
    held, openings = torch.cat(held), torch.cat(openings)
    print(
        f"{mdp.task} native holds={wins}/{episodes}, surrogate holds={sum(surrogate_holds)}/{episodes}, "
        f"[neither, surrogate-only, native-only, both]="
        f"{counts.tolist()}",
        flush=True,
    )
    print(f"Full-horizon confusion in the same order: {torch.stack(full_counts).sum(0).tolist()}")
    print(
        f"Exclusive failed checks by direction: {dict(Counter(row[2:] for row in audit))}",
        flush=True,
    )
    print(
        f"Turn/swing endpoints with closed command and native contact: {int(held.sum())}/"
        f"{len(held)} classified as grasped; opening p05/p50/p95 [m] = "
        f"{openings.quantile(torch.tensor([0.05, 0.5, 0.95])).tolist()}",
        flush=True,
    )
    with report.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "step", "direction", "failed_checks"))
        writer.writerows(audit)
    print(f"Disagreement audit: {report}", flush=True)
    assert int(counts[1] + counts[2]) == len(audit)
    assert counts[-1] > 0 and held.sum() > 0


@pytest.mark.parametrize("task_name", TASKS)
@torch.inference_mode()
def test_expert_agreement(task_name, tmp_path):
    from capture import KukaAdapter

    task = load_task(task_name)
    env = ManagerBasedRlEnv(_relative_env_cfg(task), device="cuda:0")
    try:
        adapter, graph = KukaAdapter(env), GraphStep(env)

        def records():
            for first in range(0, 256, env.num_envs):
                record = _collect_batch(task, env, adapter, graph, first)
                torch.save(record, tmp_path / f"{task_name}_{first}.pt")
                yield record

        _compare_records(
            adapter.mdp, records(), env.device, tmp_path / f"{task_name}_disagreements.csv"
        )
        print(f"Replay: {tmp_path}, {graph.stats}", flush=True)
    finally:
        env.close()


def _rollout_inputs(task_name, rows, device):
    from capture import _mdp_class, context_fields_for
    from clab.cell.robot import robot_spec
    from kinematics import GripperKinematics, IiwaKinematics
    from kuka_mdp import matrix_to_six

    gripper = GripperKinematics(robot_spec(actuation="torque").compile(), prefix="")
    mdp = _mdp_class(task_name)(
        gripper, context_fields_for(task_name), controller_dtype=torch.float32
    )
    s = torch.zeros(rows, mdp.state_dim, device=device)
    c = torch.zeros(rows, mdp.context_dim, device=device)
    rng = torch.Generator(device=device).manual_seed(621)
    q = s.new_tensor(names.HOME_POSE_DEG).deg2rad() + 0.03 * torch.randn(
        rows, 7, generator=rng, device=device
    )
    p, rotation = IiwaKinematics.tcp_pose(q)
    g, h = mdp.state.get, mdp.context.get
    g(s, "arm_q").copy_(q)
    g(s, "q_des").copy_(q)
    g(s, "setpoint_position").copy_(p)
    g(s, "setpoint_rotation").copy_(matrix_to_six(rotation))
    h(c, "fixture_position").copy_(s.new_tensor((0.52, -0.10, 0.0)))
    h(c, "fixture_rotation").copy_(matrix_to_six(torch.eye(3, device=device)))
    # The knob has no mechanical stop. Exercise unwrapped angles on either side of pi.
    angles = (0, 110, 40, 45) if task_name == "door_open" else (-180, 180, 0, 90)
    g(s, "hinge_q")[:, 0] = s.new_tensor(angles).deg2rad()[torch.arange(rows, device=device) % 4]
    # Avoid a ten-step success termination cutting off later gradient probes.
    g(s, "hinge_dq").fill_(0.25)
    return mdp, s, c


@pytest.mark.parametrize("task_name", TASKS)
@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_imagined_gradients(task_name, device):
    mdp, s, c = _rollout_inputs(task_name, 4, device)
    (initial_grad,) = _check_imagined_gradients((mdp, s.requires_grad_(), c))
    hinge_grad = mdp.state.get(initial_grad, "hinge_q")
    print(f"{task_name} {device} d(return)/d(initial hinge [rad])={hinge_grad.flatten().tolist()}")
    assert torch.isfinite(hinge_grad).all()


@pytest.mark.parametrize("task_name", TASKS)
@torch.inference_mode()
def test_articulated_context(task_name):
    """Check nominal addresses, EVD2 samples, and distinct hinge coefficients in two worlds."""
    from capture import KukaAdapter
    from clab.eval.dynamics import EvalDynamics, EvalDynamicsCfg
    from kuka_mdp import matrix_to_six
    from mjlab.utils.lab_api.math import matrix_from_quat

    task = load_task(task_name)
    fixture, body, hinge = (
        ("knob", "knob/knob", "knob/knob_hinge")
        if task_name == "knob_turn"
        else ("cabinet", "cabinet/door", "cabinet/hinge")
    )
    env = ManagerBasedRlEnv(_relative_env_cfg(task, worlds=2), device="cuda:0")
    try:
        seeds = [47, 53]
        reset_episodes(env, seeds)
        adapter = KukaAdapter(env)
        state, nominal = adapter.read()
        mdp = adapter.mdp
        c = mdp.context.get
        fixture_data = env.scene[fixture].data
        torch.testing.assert_close(mdp.state.get(state, "hinge_q"), fixture_data.joint_pos)
        torch.testing.assert_close(mdp.state.get(state, "hinge_dq"), fixture_data.joint_vel)
        torch.testing.assert_close(c(nominal, "fixture_position"), fixture_data.root_link_pos_w)
        torch.testing.assert_close(
            c(nominal, "fixture_rotation"),
            matrix_to_six(matrix_from_quat(fixture_data.root_link_quat_w)),
        )
        model = env.sim.mj_model
        dof = int(model.jnt_dofadr[model.joint(hinge).id])
        if task_name == "door_open":
            assert model.dof_armature[dof] == 0
        hinge_fields = (
            ("hinge_damping", "dof_damping", 0.001),
            ("hinge_armature", "dof_armature", 0.00001),
            ("hinge_frictionloss", "dof_frictionloss", 0.002),
        )
        for name, field, _ in hinge_fields:
            expected = torch.full_like(c(nominal, name), float(getattr(model, field)[dof]))
            torch.testing.assert_close(c(nominal, name), expected, rtol=0, atol=0)

        dr = EvalDynamics(env, EvalDynamicsCfg())
        samples = [dr.sample(seed) for seed in seeds]
        dr.apply(samples)
        # EVD2 randomizes arm DOFs only. Explicitly perturb the three hinge
        # coefficients in the expanded live model before the read; no physics
        # step runs on these diagnostic values.
        offsets = nominal.new_tensor([1, 2])
        probe = {
            field: float(getattr(model, field)[dof]) + offsets * step
            for _, field, step in hinge_fields
        }
        torch.cuda.synchronize(env.device)
        for field, values in probe.items():
            getattr(env.sim.model, field)[:, dof] = values
        torch.cuda.synchronize(env.device)
        _, ctx = adapter.read()
        for name, _, step in hinge_fields:
            torch.testing.assert_close(c(ctx, name), c(nominal, name) + offsets[:, None] * step)

        scale = ctx.new_tensor([[p["objects"][body]["mass"], *p["link_mass"]] for p in samples])
        torch.testing.assert_close(c(ctx, "body_mass"), c(nominal, "body_mass") * scale)
        torch.testing.assert_close(
            c(ctx, "body_inertia").view(2, 8, 3),
            c(nominal, "body_inertia").view(2, 8, 3) * scale.unsqueeze(-1),
        )
        com = c(nominal, "body_ipos").clone()
        com[:, :3] += ctx.new_tensor([p["objects"][body]["com"] for p in samples])
        torch.testing.assert_close(c(ctx, "body_ipos"), com)
        # Select all physical colliders of the fixture subtree from the compiled
        # scene independently of the capture path's manifest names.
        fixture_ids = [
            g
            for g in range(model.ngeom)
            if model.geom(g).name.startswith(fixture + "/")
            and (model.geom_contype[g] or model.geom_conaffinity[g])
        ]
        ids = [*mdp.gripper.geom_ids, *fixture_ids, model.geom("fixtures/table_top").id]
        friction = ctx.new_tensor(model.geom_friction[ids]).expand(2, -1, -1).clone()
        friction[:, list(mdp.gripper.pad_box_indices)] *= ctx.new_tensor(
            [p["finger_friction"] for p in samples]
        )[:, None, None]
        friction[:, 12:] *= ctx.new_tensor([p["surface_friction"] for p in samples])[:, None, None]
        torch.testing.assert_close(c(ctx, "geom_friction"), friction.flatten(1))
        for name, param in (
            ("arm_damping", "joint_damping"),
            ("arm_armature", "joint_armature"),
            ("arm_frictionloss", "joint_frictionloss"),
            ("gripper_damping", "gripper_damping"),
            ("gripper_gain", "grip_gain"),
        ):
            factor = ctx.new_tensor([p[param] for p in samples]).reshape(2, -1)
            torch.testing.assert_close(c(ctx, name), c(nominal, name) * factor)
        torch.testing.assert_close(
            c(ctx, "payload"),
            ctx.new_tensor([[p["payload_kg"]] for p in samples]),
            rtol=0,
            atol=1e-7,
        )
        torch.testing.assert_close(c(ctx, "cabinet_D"), arm_term(env).cabinet.D.float())
    finally:
        env.close()


@torch.inference_mode()
def test_hinge_streak_across_partial_autoreset():
    """The native tenth hit ends one world while its imagined terminal streak survives."""
    from capture import KukaAdapter, NativeSuccessHold, install_capture
    from mjlab.managers.termination_manager import TerminationTermCfg

    task = load_task("door_open")
    cfg = _relative_env_cfg(task, worlds=2)
    cfg.auto_reset = True
    cfg.terminations = {
        "success": TerminationTermCfg(func=NativeSuccessHold, params={"predicate": task.success})
    }
    install_capture(cfg)
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        reset_episodes(env, [47, 53])
        adapter = KukaAdapter(env)
        cabinet = env.scene["cabinet"]
        opened = torch.full_like(cabinet.data.joint_pos, door.EXPERT_ANGLE)
        cabinet.write_joint_state_to_sim(opened, torch.zeros_like(opened))
        env.sim.forward()
        env.sim.sense()
        a = torch.zeros((2, 7), device=env.device)
        a[:, 6] = 1
        streak = adapter.mdp.state.slices["success_count"]

        env.step(a)
        assert adapter.native_counter.tolist() == [1, 1]
        assert adapter.read()[0][:, streak].flatten().tolist() == [1, 1]
        # Seed the prior native streak in the first world to represent earlier
        # native-only candidates. Both doors are still at 45 degrees, so the next
        # step must increment both counters independently before resetting row 0.
        adapter.binding.success.counter[0] = adapter.mdp.required_steps - 1
        _, _, terminated, _, _ = env.step(a)
        assert terminated.tolist() == [True, False]
        terminal = adapter.post_step()
        assert terminal[:, streak].flatten().tolist() == [2, 2]
        assert adapter.native_counter.tolist() == [0, 2]
        for _ in range(2):
            live, _ = adapter.read()
            assert live[:, streak].flatten().tolist() == [0, 2]
            torch.testing.assert_close(adapter.post_step(), terminal, rtol=0, atol=0)

        env.reset(env_ids=torch.tensor([1], device=env.device))
        assert adapter.read()[0][:, streak].flatten().tolist() == [0, 0]
        assert adapter.native_counter.tolist() == [0, 0]
    finally:
        env.close()


@pytest.mark.parametrize("task_name", TASKS)
def test_grasp_release_and_success(task_name):
    """Test a closed-on-object pinch, loss on premature opening, release and the tenth hit."""
    from kuka_mdp import matrix_to_six
    from task_geometry import knob_goal

    mdp, state, context = _rollout_inputs(task_name, 4, "cpu")
    state.zero_()
    context.zero_()
    get = mdp.state.get
    get(state, "arm_q").copy_(state.new_tensor(names.HOME_POSE_DEG).deg2rad())
    get(state, "q_des").copy_(get(state, "arm_q"))
    # Four-bar configurations rounded from expert pinches on the wide skirt or thin bar.
    finger = (0.294, 0, 0.292, -0.293) if task_name == "knob_turn" else (0.665, 0, 0.662, -0.652)
    get(state, "gripper_q").copy_(state.new_tensor(finger * 2))
    hand = mdp._hand(state)
    midpoint = hand.geom_position[:, mdp.gripper.pad_box_indices].mean(1)
    offset = (0, 0, 0.014) if task_name == "knob_turn" else (-0.004, 0, 0.010)
    fixture_position = mdp.context.get(context, "fixture_position")
    fixture_rotation = mdp.context.get(context, "fixture_rotation")
    fixture_rotation.copy_(matrix_to_six(torch.eye(3)))
    key, *_ = mdp._actor_poses(state, context)
    fixture_position.copy_(midpoint - key - state.new_tensor(offset))
    assert mdp._grasp(state, context)[0].eq(1).all()

    action = state.new_zeros(4, 7)
    action[:, 6] = state.new_tensor((-2, -0.5, 0, 3))
    action.requires_grad_()
    opened = state.clone()
    get(opened, "gripper_q").zero_()
    # Even if POST drops the grasp, the cost is determined on PRE.
    reward = mdp._task_reward(state, action, opened, context)
    torch.testing.assert_close(reward[:2] - reward[2:], state.new_full((2,), 2))
    derivative = torch.autograd.grad(reward.sum(), action)[0]
    torch.testing.assert_close(derivative[:, 6], state.new_tensor((0, -1, -1, -1)))

    displaced = context.clone()
    mdp.context.get(displaced, "fixture_position")[:, 0] += 0.05
    assert mdp._grasp(state, displaced)[0].eq(0).all()
    torch.testing.assert_close(
        mdp._task_reward(state, action, state, displaced), state.new_zeros(4)
    )

    if task_name == "knob_turn":
        goal, _ = knob_goal(*mdp._fixture(state, context))
        get(state, "hinge_q")[:, 0] = goal
    else:
        angle = get(state, "hinge_q").fill_(door.EXPERT_ANGLE).squeeze(-1)
        # Preserve the measured pinch while putting the cabinet on the far side of the swing.
        fixture_rotation.copy_(matrix_to_six(rotation_z(angle)))
        fixture_position.zero_()
        key, *_ = mdp._actor_poses(state, context)
        fixture_position.copy_(midpoint - key - state.new_tensor(offset))
    opened = state.clone()
    get(opened, "gripper_q").zero_()
    assert mdp._candidate(state, context).eq(0).all()
    assert mdp._candidate(opened, context).eq(1).all()
    held = mdp._task_reward(state, action, state, context)
    let_go = mdp._task_reward(state, action, opened, context)
    torch.testing.assert_close(held, state.new_full((4,), 0.2))
    clear = mdp._candidate_margins(opened, context)["released"]
    torch.testing.assert_close(let_go - held, 0.2 + 0.05 * (clear / 0.02).clamp(0, 1))

    get(state, "success_count")[:, 0] = state.new_tensor((8, 9, 10, 11))
    reward, done = mdp.reward(state, torch.zeros_like(action), opened, context)
    torch.testing.assert_close(reward - reward[0], state.new_tensor((0, 10, 0, 0)))
    torch.testing.assert_close(done, state.new_tensor((0, 1, 1, 1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--replay", type=Path, nargs="+", help="Replay saved expert batches")
    parser.add_argument("--replay-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--audit", type=Path, help="Output path for the disagreement CSV")
    args = parser.parse_args()
    if args.replay:
        with torch.inference_mode():
            mdp, _, _ = _rollout_inputs(args.task, 4, args.replay_device)
            records = (torch.load(path, map_location="cpu") for path in args.replay)
            report = args.audit or args.replay[0].parent / f"{args.task}_replay.csv"
            _compare_records(mdp, records, args.replay_device, report)
    else:
        with torch.inference_mode():
            benchmark_transition(*_rollout_inputs(args.task, 4096, "cuda"))
