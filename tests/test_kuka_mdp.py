"""Compare box-in-bin state capture, actor frames and analytic rollout dynamics in SI, iiwa_link_0.

Run uv run pytest tests/test_kuka_mdp.py on the GPU or -m "not gpu" for the CPU
suite. Expert diagnostics write CSV to the pytest temporary directory.
"""

import csv
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg

from clab.cell import names
from clab.cell.control import DECIMATION, POLICY_DT, imp_action_cfg, imp_robot_cfg, sim_cfg
from clab.cell.scene import make_scene_cfg
from clab.control.actions import arm_term
from clab.control.arm import rotation_from_vector
from clab.control.impedance import rotvec
from clab.env.make import _reset, _root_body, reset_episodes
from clab.env.task import contact_sensor
from clab.rl.kuka_mdp import _bounded_square
from clab.tasks import load_task


def test_bounded_square_tangent_and_gradient():
    x = torch.cat((torch.linspace(0, 5, 513), torch.tensor([5.00001, 50.0]))).requires_grad_()
    cost = _bounded_square(x)
    grad, = torch.autograd.grad(cost.sum(), x)
    assert torch.equal(cost[:-2], x[:-2].square())
    assert torch.equal(grad[:-2], 2 * x[:-2])
    assert torch.equal(grad[-3:], torch.full((3,), 10.0))
    assert torch.equal(cost[-2:], 25 + 10 * (x[-2:] - 5))


def test_imagined_safety_costs_match_native_range(monkeypatch):
    from clab.rl import kuka_mdp

    mdp, state, _ = _rollout_inputs(4, "cpu", torch.float32)
    margins = torch.tensor([[-0.12], [-0.01], [0.02], [0.04]], requires_grad=True)
    load = torch.tensor([[2.6], [0.85], [0.6], [0.3]], requires_grad=True)
    monkeypatch.setattr(kuka_mdp, "workspace_margins", lambda _: margins)
    monkeypatch.setattr(kuka_mdp, "spring_load", lambda *args: load)
    reward, _ = mdp._reward_from_count(
        state, torch.zeros(4, 7), state, torch.zeros(4), torch.zeros(4)
    )
    workspace = (1 - margins / 0.03).relu().square().sum(-1)
    spring = ((load - 0.6).relu() / 0.4).square().sum(-1)
    expected = -0.5 * (workspace + spring) * POLICY_DT
    assert torch.equal(reward, expected)
    actual_grad = torch.autograd.grad(reward.sum(), (margins, load))
    expected_grad = torch.autograd.grad(expected.sum(), (margins, load))
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    with torch.no_grad():
        load[0] = 30
    reward, _ = mdp._reward_from_count(
        state, torch.zeros(4, 7), state, torch.zeros(4), torch.zeros(4)
    )
    grad, = torch.autograd.grad(reward[0], load)
    assert reward[0] == -0.5 * (25 + 710) * POLICY_DT
    assert grad[0, 0] == -0.5 * 25 * POLICY_DT


def _relative_env_cfg(task, worlds=64):
    scene = make_scene_cfg(
        num_envs=worlds, joint_pos=np.radians(names.HOME_POSE_DEG), actuation="torque"
    )
    props = task.entities()
    robot = ("robot", names.ROOT_BODY)
    touches = tuple(
        contact_sensor(f"robot_{name}", robot, (name, _root_body(props[name])))
        for name in task.objects
    )
    scene = replace(
        scene,
        entities={**scene.entities, "robot": imp_robot_cfg(scene.entities["robot"]), **props},
        sensors=(*touches, *task.sensors),
    )
    return ManagerBasedRlEnvCfg(
        scene=scene,
        observations={},
        actions={"arm": imp_action_cfg(input_mode="relative")},
        events={"reset": EventTermCfg(func=_reset, mode="reset", params=dict(task=task, seed=0))},
        rewards={},
        terminations={},
        sim=sim_cfg(nconmax=task.nconmax, njmax=task.njmax),
        decimation=DECIMATION,
        episode_length_s=task.horizon_s,
        auto_reset=False,
    )


def _expert_action(expert, arm):
    absolute = expert.act().double()
    p, R = arm.controller.tcp_pose(arm.joint_state()[0])
    delta_p = (absolute[:, :3] - p) / arm.cfg.position_scale
    delta_R = rotation_from_vector(absolute[:, 3:6]) @ R.mT
    delta_r = rotvec(delta_R) / arm.cfg.orientation_scale
    return torch.cat((delta_p.clamp(-1, 1), delta_r.clamp(-1, 1), absolute[:, 6:]), -1).float()


def _direct_actor_frame(env):
    from mjlab.utils.lab_api.math import matrix_from_quat

    from clab.rl.kuka_mdp import actor_frame

    box, bin_ = (env.scene[name].data for name in ("box", "bin"))
    arm = arm_term(env)
    site = env.sim.mj_model.site("robot/" + names.TCP_SITE).id
    tendon = env.sim.mj_model.tendon("robot/" + names.GRIPPER_TENDON).id
    return actor_frame(
        box.root_link_pos_w,
        matrix_from_quat(box.root_link_quat_w),
        bin_.root_link_pos_w,
        matrix_from_quat(bin_.root_link_quat_w),
        env.action_manager.action,
        arm.joint_state()[0],
        env.sim.data.ten_length[:, tendon, None],
        env.sim.data.site_xpos[:, site],
        env.sim.data.site_xmat[:, site].reshape(-1, 3, 3),
    )


@torch.inference_mode()
def test_raw_actor_frame_at_half_turns():
    """Check a banked half-turn wrist and a box half turn in the TCP frame."""
    from mjlab.utils.lab_api.math import quat_from_matrix

    from clab.rl.adapter import KukaAdapter
    from clab.rl.env_cfg import make_train_env_cfg
    from clab.rl.kinematics import IiwaKinematics

    env = ManagerBasedRlEnv(make_train_env_cfg("box_in_bin", 2, play=True), device="cpu")
    try:
        env.reset()
        arm = arm_term(env)
        q, dq = arm.joint_state()
        # First posture is the banked wrist. The second was measured at step 110 of seed 0.
        q[0] = q.new_tensor((
            -0.2353740185, 0.7208640575, -0.0576215275, -1.5765463114,
            0.0509428307, 0.8456726074, -0.2013231963,
        ))
        q[1] = q.new_tensor((
            -0.0291453023, 0.5557700992, -0.3088943660, -1.4802322388,
            0.1840726584, 1.0435347557, 1.0262949467,
        ))
        env.scene["robot"].write_joint_state_to_sim(q, dq, arm.arm_ids)
        _, rotations = IiwaKinematics.tcp_pose(q)
        half_turn = torch.diag(q.new_tensor((1, -1, -1)))
        box = env.scene["box"]
        env.sim.data.qpos[:, box.indexing.free_joint_q_adr[3:7]] = quat_from_matrix(
            rotations @ half_turn
        )
        env.sim.forward()
        adapter = KukaAdapter(env)
        state, context = adapter.read()
        actual = env.observation_manager.compute(update_history=True)["actor"]
        assert adapter.validate_observation(state, context, actual) <= 1e-5

        # Independently verify the actual rotations using MuJoCo site and body frames.
        site = env.sim.mj_model.site("robot/" + names.TCP_SITE).id
        site_R = env.sim.data.site_xmat[:, site].reshape(-1, 3, 3)
        box_R = env.sim.data.xmat[:, box.indexing.root_body_id].reshape(-1, 3, 3)
        frame = actual[:, -51:]
        for columns, reference in ((frame[:, 27:33], site_R), (frame[:, 36:42], site_R.mT @ box_R)):
            torch.testing.assert_close(columns[:, :3], reference[:, :, 0], atol=2e-6, rtol=0)
            torch.testing.assert_close(columns[:, 3:], reference[:, :, 1], atol=2e-6, rtol=0)
    finally:
        env.close()


@pytest.mark.parametrize(("task_name", "kind", "part"), [
    ("banana", "body", "banana/banana"),
    ("shelf_place", "body", "bowl/bowl"),
    ("knob_turn", "body", "knob/knob"),
    ("door_open", "geom", "cabinet/handle_collision_0"),
])
@torch.inference_mode()
def test_task_actor_pose_against_mujoco(task_name, kind, part):
    """Decode the clean actor's TCP-relative object pose and compare to MuJoCo's world frame."""
    from clab.rl.adapter import KukaAdapter
    from clab.rl.env_cfg import make_train_env_cfg

    env = ManagerBasedRlEnv(make_train_env_cfg(task_name, 2, play=True), device="cpu")
    try:
        reset_episodes(env, [47, 53])
        if task_name in ("knob_turn", "door_open"):
            hinge = env.scene["knob" if task_name == "knob_turn" else "cabinet"]
            angles = torch.tensor([[0.31], [0.69]])
            hinge.write_joint_state_to_sim(angles, torch.zeros_like(angles))
            env.sim.forward()
            env.sim.sense()
        adapter = KukaAdapter(env)
        observed = env.observation_manager.compute(update_history=True)
        live = adapter.read()
        assert adapter.validate_observation(*live, observed["actor"]) <= 1e-5
        torch.testing.assert_close(adapter.read(observed), live, rtol=0, atol=0)

        frame = observed["actor"][:, -51:]
        model, data = env.sim.mj_model, env.sim.data
        site = model.site("robot/" + names.TCP_SITE).id
        tcp = data.site_xpos[:, site]
        tcp_rotation = data.site_xmat[:, site].reshape(-1, 3, 3)
        if kind == "body":
            key = model.body(part).id
            position, rotation = data.xpos[:, key], data.xmat[:, key]
        else:
            key = model.geom(part).id
            position, rotation = data.geom_xpos[:, key], data.geom_xmat[:, key]
        torch.testing.assert_close(frame[:, 24:27], tcp, rtol=0, atol=1e-6)
        torch.testing.assert_close(frame[:, 27:33].reshape(-1, 2, 3).mT, tcp_rotation[..., :2], rtol=0, atol=2e-6)
        torch.testing.assert_close(
            tcp + (tcp_rotation @ frame[:, 33:36, None]).squeeze(-1), position, rtol=0, atol=2e-6,
        )
        torch.testing.assert_close(
            tcp_rotation @ frame[:, 36:42].reshape(-1, 2, 3).mT, rotation.reshape(-1, 3, 3)[..., :2], rtol=0, atol=2e-6,
        )
    finally:
        env.close()


def _mixed_trace(env, task, adapter):
    rng = torch.Generator(device=env.device).manual_seed(219)
    reset_episodes(env, list(range(17, 17 + env.num_envs)))
    expert, arm = task.expert(env), arm_term(env)
    home_p, home_R = arm.controller.tcp_pose(arm.joint_state()[0])
    center = home_p + home_p.new_tensor((0.035, 0, 0.015))
    random_rows = env.num_envs // 2
    rows = []
    for _ in range(200):
        s, c = adapter.read()
        action = _expert_action(expert, arm)
        p, R = arm.controller.tcp_pose(arm.joint_state()[0][:random_rows])
        noise = 2 * torch.rand((random_rows, 7), device=env.device, generator=rng) - 1
        # Keep the random walk in the workspace, with full-strength gripper commands.
        noise[:, :3] = 0.50 * noise[:, :3] + (center[:random_rows] - p) / 0.04
        noise[:, 3:6] = 0.40 * noise[:, 3:6] + rotvec(home_R[:random_rows] @ R.mT) / 0.15
        action[:random_rows] = noise
        env.step(action)
        s1, _ = adapter.read()
        rows.append((s, action, s1, c, _direct_actor_frame(env)))
    return tuple(torch.stack(column) for column in zip(*rows, strict=True))


def _check_mixed(mdp, trace):
    s, a, s1, c, frame = trace
    # Batch short blocks of contiguous real transitions without changing their coordinates.
    obs_err = s.new_zeros(mdp.frame_dim)
    state_err = s.new_zeros(mdp.state_dim)
    for start in range(0, s.shape[0], 4):
        state, action, post, context, reference = (
            t[start : start + 4].flatten(0, 1) for t in trace
        )
        rebuilt = mdp.observe(post, context)
        integrated = mdp.integrate(state, mdp.targets(state, post), action, context)
        obs_err = torch.maximum(obs_err, (rebuilt - reference).abs().amax(0))
        state_err = torch.maximum(state_err, (integrated - post).abs().amax(0))
    # The network sees the executed command from PRE, including a measured-base
    # rotation increment, and none of the previous action/clock/streak columns.
    from clab.rl.kuka_mdp import rotation_vector, six_to_matrix

    features = mdp.inputs(state, action, context)
    g, f = mdp.state.get, mdp.input.get
    torch.testing.assert_close(features[:, :82], state[:, :82], rtol=0, atol=0)
    torch.testing.assert_close(features[:, 102:], context, rtol=0, atol=0)
    measured_turn = rotation_vector(
        six_to_matrix(g(post, "setpoint_rotation").double())
        @ six_to_matrix(g(state, "setpoint_rotation").double()).mT
    )
    for name, measured in (
        ("setpoint_translation", g(post, "setpoint_position") - g(state, "setpoint_position")),
        ("setpoint_turn", measured_turn.float()),
        ("new_setpoint_velocity", g(post, "setpoint_velocity")),
        ("new_gripper_target", g(post, "gripper_target")),
        (
            "relative_delta",
            action[:, :6].clamp(-1, 1) * action.new_tensor((0.02,) * 3 + (0.1,) * 3),
        ),
        ("commands_open", (action[:, 6:] >= 0).float()),
    ):
        torch.testing.assert_close(f(features, name), measured, rtol=0, atol=1e-5)
    names = (
        ("object_in_target", 9),
        ("previous_action", 7),
        ("arm_q", 7),
        ("driver", 1),
        ("tcp", 9),
        ("object_in_tcp", 9),
        ("target_in_tcp", 9),
    )
    errors = {
        name: float(x.max())
        for (name, _), x in zip(names, obs_err.split([width for _, width in names]), strict=True)
    }
    field_errors = {name: float(state_err[sl].max()) for name, sl in mdp.state.slices.items()}
    print("64 worlds x 200 steps, max raw actor-frame error per feature:", errors, flush=True)
    print("target integration max absolute error by state field:", field_errors, flush=True)
    prior = torch.cat(tuple(frame[:5].unbind(0)), dim=-1)
    reference_history = torch.cat(tuple(frame[1:6].unbind(0)), dim=-1)
    shifted = mdp.advance_obs(prior, s1[5], a[5], c[5])
    torch.testing.assert_close(shifted, reference_history, atol=1e-5, rtol=0)
    assert obs_err.max() <= 1e-5
    assert state_err[: mdp.state.slices["command_velocity"].stop].max() <= 1e-6
    assert state_err[mdp.state.slices["previous_action"].start :].max() == 0
    assert state_err.max() <= 1e-5


@torch.inference_mode()
@pytest.mark.gpu
def test_capture_observation_and_integration():
    from clab.rl.adapter import KukaAdapter

    task = load_task("box_in_bin")
    env = ManagerBasedRlEnv(_relative_env_cfg(task), device="cuda:0")
    try:
        adapter = KukaAdapter(env)
        trace = _mixed_trace(env, task, adapter)
        original = torch.backends.cuda.matmul.allow_tf32
        try:
            for tf32 in (False, True):
                torch.backends.cuda.matmul.allow_tf32 = tf32
                print(f"MLP TF32 setting: {tf32}")
                _check_mixed(adapter.mdp, trace)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = original
    finally:
        env.close()


_NATIVE_CHECKS = {
    "footprint_x": "ref_x",
    "footprint_y": "ref_y",
    "height": "ref_height",
    "linear_speed": "ref_linear_slow",
    "angular_speed": "ref_angular_slow",
    "bin_support": "ref_supported",
    "released": "ref_released",
}


def _native_box_checks(env):
    """Read the native component checks and both speeds on the post-sense endpoint."""
    from test_task_geometry import native_simple

    from clab.tasks.box_in_bin import task as box

    conditions = native_simple(env, "box_in_bin", box)
    checks = torch.stack([conditions[k] for k in _NATIVE_CHECKS.values()], dim=-1)
    obj = env.scene["box"].data
    speeds = torch.stack(
        (obj.root_link_lin_vel_w.norm(dim=-1), obj.root_link_ang_vel_w.norm(dim=-1)), dim=-1
    )
    return checks, speeds


@torch.inference_mode()
@pytest.mark.gpu
def test_expert_candidate_agreement(tmp_path):
    from clab.env.make import success_steps
    from clab.rl.adapter import KukaAdapter

    task = load_task("box_in_bin")
    env = ManagerBasedRlEnv(_relative_env_cfg(task), device="cuda:0")
    try:
        arm, adapter = arm_term(env), KukaAdapter(env)
        totals = torch.zeros(4, dtype=torch.int64, device=env.device)
        successes = 0
        native_mismatches = totals.new_zeros(())
        bits = 1 << torch.arange(len(_NATIVE_CHECKS), device=env.device)
        audit = []
        for first in range(0, 256, env.num_envs):
            seeds = list(range(first, first + env.num_envs))
            reset_episodes(env, seeds)
            expert = task.expert(env)
            _, c = adapter.read()
            active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
            counts = torch.zeros_like(totals)
            failed_codes, speeds = [], []
            for _step in range(round(task.horizon_s / env.step_dt)):
                env.step(_expert_action(expert, arm))
                post = adapter.post_step()
                surrogate, native = adapter.candidate_comparison(post, c)
                checks, speed = _native_box_checks(env)
                native_mismatches += (checks.all(-1) != native).sum()
                failure_code = ((~checks) * bits).sum(-1)
                failed_codes.append(torch.where(active & surrogate & ~native, failure_code, 0))
                speeds.append(speed)
                for index, flags in enumerate(
                    (
                        ~surrogate & ~native,
                        surrogate & ~native,
                        ~surrogate & native,
                        surrogate & native,
                    )
                ):
                    counts[index] += (active & flags).sum()
                active &= adapter.mdp.state.get(post, "success_count").squeeze(-1) < success_steps()
                if not active.any():
                    break
            # Transfer once per seed batch. Code bits identify every failed native
            # check, including overlaps; steps are one-based completed policy steps.
            codes = torch.stack(failed_codes).cpu()
            speed = torch.stack(speeds).cpu()
            for step, world in codes.nonzero().tolist():
                audit.append(
                    (seeds[world], step + 1, *speed[step, world].tolist(), int(codes[step, world]))
                )
            won = int((~active).sum())
            totals += counts
            successes += won
            print(
                f"seeds {first}..{seeds[-1]} max steps {_step + 1}: "
                f"successes {won}, [neither, surrogate-only, native-only, both] {counts.tolist()}",
                flush=True,
            )
        print(
            f"256 expert episodes: native successes {successes}, "
            f"[neither, surrogate-only, native-only, both] {totals.tolist()}",
            flush=True,
        )
        assert native_mismatches == 0
        assert len(audit) == int(totals[1])
        combinations = Counter(record[-1] for record in audit)
        marginal = {
            name: sum(n for code, n in combinations.items() if code & (1 << i))
            for i, name in enumerate(_NATIVE_CHECKS)
        }
        exclusive = {
            "+".join(name for i, name in enumerate(_NATIVE_CHECKS) if code & (1 << i)): n
            for code, n in sorted(combinations.items())
        }
        print(
            f"Native conjunction mismatches: {int(native_mismatches)} on "
            f"{env.common_step_counter * env.num_envs} simulated endpoints",
            flush=True,
        )
        print(f"Surrogate-only failed native checks (including overlaps): {marginal}", flush=True)
        print(f"Surrogate-only exclusive failure combinations: {exclusive}", flush=True)
        report = tmp_path / "surrogate_only.csv"
        with report.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                (
                    "episode_seed",
                    "policy_step",
                    "linear_speed_m_s",
                    "angular_speed_rad_s",
                    "native_failure_mask",
                    *(f"failed_{name}" for name in _NATIVE_CHECKS),
                )
            )
            for record in audit:
                writer.writerow(
                    (
                        *record,
                        *[int(bool(record[-1] & (1 << i))) for i in range(len(_NATIVE_CHECKS))],
                    )
                )
        print(f"Per-step disagreement audit: {report}", flush=True)
        assert totals.sum() > 0 and totals[-1] > 0
    finally:
        env.close()


def test_box_grasp_release_and_success():
    """A held box at home earns opening only after placement; test both sides of the raw decision."""
    from clab.cell.robot import robot_spec
    from clab.rl.kinematics import GripperKinematics
    from clab.rl.kuka_mdp import Fields, matrix_to_six
    from clab.rl.tasks.box_in_bin.mdp import BoxInBinMDP

    gripper = GripperKinematics(robot_spec().compile(), prefix="")
    mdp = BoxInBinMDP(gripper, Fields((("fixture_position", 3), ("fixture_rotation", 6))))
    s = torch.zeros(4, mdp.state_dim)
    get = mdp.state.get
    get(s, "arm_q").copy_(s.new_tensor(names.HOME_POSE_DEG).deg2rad())
    get(s, "q_des").copy_(get(s, "arm_q"))
    identity = matrix_to_six(torch.eye(3)).expand(4, -1)
    get(s, "object_rotation").copy_(identity)
    # Under load the coupler hardly turns and the spring-link and follower oppose each other.
    get(s, "gripper_q").copy_(s.new_tensor((0.405, 0.0, 0.4025, -0.399) * 2))
    obj = get(s, "object_position")
    obj.copy_(mdp._pads(mdp._geometry(s))[0].mean(dim=1))
    fixture = obj + s.new_tensor((0.2, 0.0, -0.06))
    c = torch.cat((fixture, identity), -1)
    action = s.new_zeros(4, 7)
    action[:, 6] = s.new_tensor((-2, -0.5, 0, 3))
    action.requires_grad_()
    task_reward = mdp._task_reward(s, action, s, c)
    assert mdp._grasp(s)[0].eq(1).all()
    torch.testing.assert_close(task_reward[:2] - task_reward[2:], s.new_full((2,), 2 * POLICY_DT))
    gradient = torch.autograd.grad(task_reward.sum(), action)[0]
    torch.testing.assert_close(gradient[:, 6], POLICY_DT * s.new_tensor((0, -1, -1, -1)))

    # A squeezed grasp has no forward release credit and a slope across the 43–47 mm band.
    opening = s.new_tensor([0.0447], requires_grad=True)
    progress = mdp._release_progress(opening)
    assert progress.item() == 0
    assert torch.autograd.grad(progress.sum(), opening)[0].item() == pytest.approx(250.0)

    # Vary only box height relative to the bin. Transport should lower the held box
    # through the 75 mm placement threshold, all the way to the 60 mm resting height.
    height = s.new_tensor([0.140, 0.076, 0.062, 0.058], requires_grad=True)
    z = torch.zeros_like(height)
    under_box = obj - torch.stack((z, z, height), -1)
    centred = torch.cat((under_box, identity), -1)
    carrying = mdp._task_reward(s, action.detach(), s, centred)
    (vertical,) = torch.autograd.grad(carrying.sum(), height)
    assert vertical[:3].lt(0).all() and vertical[3] > 0

    c[:, 0] -= 0.2
    opened = s.clone()
    get(opened, "gripper_q").zero_()
    assert mdp._candidate(s, c).eq(0).all()
    assert mdp._candidate(opened, c).eq(1).all()
    released = mdp._task_reward(s, action, opened, c)
    held = mdp._task_reward(s, action, s, c)
    torch.testing.assert_close(released - held, s.new_full((4,), 0.2 * 0.05))

    # The tenth consecutive candidate earns the event exactly once.
    get(s, "success_count").copy_(s.new_tensor((8, 9, 10, 11)).unsqueeze(-1))
    noop = torch.zeros_like(action)
    reward, done = mdp.reward(s, noop, opened, c)
    torch.testing.assert_close(reward - reward[0], s.new_tensor((0, 10, 0, 0)))
    torch.testing.assert_close(done, s.new_tensor((0, 1, 1, 1)))
    # A clock-only truncation still contributes its bootstrapped value target.
    get(opened, "clock")[:] = mdp.max_steps
    _, at_limit = mdp.reward(s, noop, opened, c)
    torch.testing.assert_close(at_limit, done)
    # Continuous rewards are scaled by policy_dt so infinite-horizon hovering stays below +10.
    assert (released.max() / (1 - 0.99)).item() < 10.0



@pytest.mark.parametrize("corruption", [False, True])
@torch.inference_mode()
def test_observation_history_and_terminal_snapshot(corruption):
    from clab.rl.adapter import KukaAdapter
    from clab.rl.env_cfg import make_train_env_cfg
    from clab.rl.terms import actor_observation

    cfg = make_train_env_cfg("box_in_bin", num_envs=2, play=not corruption, seed=47)
    cfg.episode_length_s = 2 * cfg.decimation * cfg.sim.mujoco.timestep
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        initial_history = env.obs_buf["actor"].clone()
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        _, context = adapter.read()
        a = torch.full((2, 7), 0.1, device=env.device)
        obs, *_ = env.step(a)
        post = adapter.post_step()
        live, _ = adapter.read()
        torch.testing.assert_close(post, live, atol=1e-6, rtol=0)
        box = env.scene["box"].data
        torch.testing.assert_close(
            mdp.state.get(live, "object_velocity"),
            torch.cat((box.root_link_lin_vel_w, box.root_link_ang_vel_w), dim=-1),
            atol=1e-5,
            rtol=0,
        )
        clean = actor_observation(env, "box_in_bin")
        torch.testing.assert_close(clean, _direct_actor_frame(env), atol=1e-5, rtol=0)
        history = obs["actor"]
        torch.testing.assert_close(history[:, :-51], initial_history[:, 51:], atol=0, rtol=0)
        assert bool((history[:, -51:] != clean).any()) == corruption
        error = adapter.validate_observation(live, context, history)
        assert error <= 1e-5
        torch.testing.assert_close(obs["critic"], mdp.critic_features(live, context, history),
                                   rtol=0, atol=0)
        with pytest.raises(RuntimeError, match="Actor frame"):
            adapter.validate_observation(live, context, history + 0.02)
        _, _, _, timeout, _ = env.step(a)
        post, (reset, _) = adapter.post_step(), adapter.read()
        state = mdp.state.get
        assert (
            timeout.all()
            and (state(post, "clock") == 2).all()
            and (state(reset, "clock") == 0).all()
        )
        torch.testing.assert_close(state(post, "previous_action"), a)
        surrogate, native = adapter.candidate_comparison(post, context)
        assert not (surrogate | native).any()
        print(
            f"2 worlds, actor corruption={corruption}, raw frame error={error:.9g};"
            " two terminal snapshots retained through autoreset",
            flush=True,
        )
    finally:
        env.close()


@pytest.mark.gpu
@torch.inference_mode()
def test_randomized_context():
    from clab.eval.dynamics import EvalDynamics, EvalDynamicsCfg
    from clab.rl.adapter import KukaAdapter

    task = load_task("box_in_bin")
    env = ManagerBasedRlEnv(_relative_env_cfg(task, worlds=2), device="cuda:0")
    try:
        seeds = [47, 53]
        reset_episodes(env, seeds)
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        _, nominal = adapter.read()
        dr = EvalDynamics(env, EvalDynamicsCfg())
        params = [dr.sample(seed) for seed in seeds]
        dr.apply(params)
        _, randomized = adapter.read()
        c = mdp.context.get
        mass_factor = c(nominal, "body_mass").new_tensor(
            [[p["objects"]["box/box"]["mass"], *p["link_mass"]] for p in params]
        )
        torch.testing.assert_close(
            c(randomized, "body_mass"), c(nominal, "body_mass") * mass_factor
        )
        payload = randomized.new_tensor([[p["payload_kg"]] for p in params])
        torch.testing.assert_close(c(randomized, "payload"), payload, rtol=0, atol=1e-7)
        inertia = c(nominal, "body_inertia").reshape(2, 8, 3)
        torch.testing.assert_close(
            c(randomized, "body_inertia").reshape(2, 8, 3), inertia * mass_factor[:, :, None]
        )
        com = c(nominal, "body_ipos").clone()
        com[:, :3] += randomized.new_tensor([p["objects"]["box/box"]["com"] for p in params])
        torch.testing.assert_close(c(randomized, "body_ipos"), com)
        for field, key in (
            ("arm_armature", "joint_armature"),
            ("arm_damping", "joint_damping"),
            ("arm_frictionloss", "joint_frictionloss"),
            ("gripper_damping", "gripper_damping"),
            ("gripper_gain", "grip_gain"),
        ):
            factors = randomized.new_tensor([p[key] for p in params]).reshape(2, -1)
            torch.testing.assert_close(c(randomized, field), c(nominal, field) * factors)
        friction = c(nominal, "geom_friction").reshape(2, -1, 3).clone()
        pads = list(mdp.gripper.pad_box_indices)
        friction[:, pads] *= randomized.new_tensor([p["finger_friction"] for p in params])[
            :, None, None
        ]
        # The box, bin and table follow the twelve finger collision geoms.
        friction[:, len(mdp.gripper.geom_ids) :] *= randomized.new_tensor(
            [p["surface_friction"] for p in params]
        )[:, None, None]
        torch.testing.assert_close(c(randomized, "geom_friction"), friction.flatten(1))
        torch.testing.assert_close(c(randomized, "cabinet_D"), arm_term(env).cabinet.D.float())

    finally:
        env.close()


def _rollout_inputs(rows, device, dtype):
    from clab.cell.robot import robot_spec
    from clab.rl.kinematics import GripperKinematics, IiwaKinematics
    from clab.rl.kuka_mdp import Fields, matrix_to_six
    from clab.rl.tasks.box_in_bin.capture import BOX_CONTEXT_FIELDS
    from clab.rl.tasks.box_in_bin.mdp import BoxInBinMDP

    gripper = GripperKinematics(robot_spec(actuation="torque").compile(), prefix="")
    mdp = BoxInBinMDP(gripper, Fields(BOX_CONTEXT_FIELDS), action_cfg=imp_action_cfg(dtype=dtype))
    s = torch.zeros(rows, mdp.state_dim, device=device)
    c = torch.zeros(rows, mdp.context_dim, device=device)
    rng = torch.Generator(device=device).manual_seed(621)
    q = s.new_tensor(names.HOME_POSE_DEG).deg2rad() + 0.03 * torch.randn(
        rows, 7, generator=rng, device=device
    )
    p, rotation = IiwaKinematics.tcp_pose(q)
    ident = matrix_to_six(torch.eye(3, device=device))
    g, h = mdp.state.get, mdp.context.get
    g(s, "arm_q").copy_(q)
    g(s, "q_des").copy_(q)
    g(s, "setpoint_position").copy_(p)
    g(s, "setpoint_rotation").copy_(matrix_to_six(rotation))
    g(s, "object_position").copy_(s.new_tensor((0.48, 0.07, 0.05)))
    g(s, "object_rotation").copy_(ident)
    h(c, "fixture_position").copy_(s.new_tensor((0.42, -0.15, 0.0)))
    h(c, "fixture_rotation").copy_(ident)
    return mdp, s, c


@pytest.mark.parametrize("member", [None, 1])
def test_world_model_fit_matches_full_task_rollout(member):
    """Compare fit-only masked BPTT with complete, independently truncated task episodes."""
    from clab.algorithms.supermimic.agent import SuperMimicAgent
    from clab.algorithms.supermimic.config import SuperMimicConfig

    torch.manual_seed(415)
    batch, window = 4, 3
    mdp, state, context = _rollout_inputs(batch, "cpu", torch.float32)
    cfg = SuperMimicConfig(
        wm_hidden=(16, 16),
        policy_hidden=(8,),
        critic_hidden=(8,),
        amp="none",
        wm_ensemble_size=1 if member is None else 2,
        wm_batch_size=batch,
        wm_window=window,
    )
    agent = SuperMimicAgent(mdp, cfg, "cpu")
    net = agent.wm.net if member is None else agent.wm.nets[member]
    with torch.no_grad():
        net[-1].weight.normal_(std=3e-3)
    initial = state.requires_grad_()
    lengths = [window, 1, 0, 2]
    mask = torch.arange(window)[None, :] < torch.tensor(lengths)[:, None]
    target = state.detach()[:, None] + 0.002 * torch.randn(batch, window, mdp.state_dim)
    actions = torch.randn(batch, window, mdp.action_dim)
    windows = {
        "s": initial[:, None].expand(-1, window, -1),
        "a": actions.masked_fill(~mask[..., None], float("nan")),
        "context": context[:, None].expand(-1, window, -1),
        "s1": target.masked_fill(~mask[..., None], float("nan")),
        "mask": mask,
    }
    scale = torch.maximum(agent.wm.out_norm.std(), agent.error_floor)
    errors, final_errors = [], []
    for world, length in enumerate(lengths):
        pred = initial[world : world + 1]
        for t in range(length):
            args = (pred, actions[world : world + 1, t], context[world : world + 1])
            pred = agent.wm.step(*args) if member is None else agent.wm.step(*args, member)
            err = (mdp.state_error(pred, target[world : world + 1, t]) / scale).square().mean()
            errors.append(err)
            if t == window - 1:
                final_errors.append(err)
    expected = torch.stack(errors).sum() / batch
    loss, stats, ok = agent._world_model_loss(windows, member)
    assert ok
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(stats[0], torch.stack(errors).mean())
    torch.testing.assert_close(stats[1], torch.stack(final_errors).mean())
    assert stats[2:].tolist() == [len(final_errors), sum(lengths)]
    trainable = [initial, *net.parameters()]
    for actual, reference in zip(
        torch.autograd.grad(loss, trainable), torch.autograd.grad(expected, trainable), strict=True
    ):
        torch.testing.assert_close(actual, reference, rtol=3e-5, atol=2e-7)


@pytest.mark.parametrize("centre", [-torch.pi / 2, torch.pi / 2])
def test_top_down_yaw_keeps_continuous_actor_pose_columns(centre):
    """Top-down yaw across either quarter turn leaves each actor pose continuous."""
    from clab.expert import top_down
    from clab.rl.kuka_mdp import actor_frame

    angles = centre + torch.tensor([-1e-5, 1e-5])
    rotations = top_down(angles)
    identity = torch.eye(3).expand_as(rotations)
    pos, arm = torch.zeros(2, 3), torch.zeros(2, 7)
    frame = actor_frame(pos, identity, pos, rotations, arm, arm, arm[:, :1], pos, rotations)
    assert frame.shape == (2, 51)
    for start, expected in ((3, rotations.mT), (27, rotations), (36, rotations.mT), (45, identity)):
        torch.testing.assert_close(frame[:, start : start + 3], expected[..., 0])
        torch.testing.assert_close(frame[:, start + 3 : start + 6], expected[..., 1])
    assert (frame[0] - frame[1]).abs().max() < 3e-5


def test_physical_rotation_increments_use_the_shortest_turn():
    from clab.rl.kuka_mdp import rotation_vector

    angles = torch.tensor([torch.pi - 2e-7, torch.pi + 2e-7])
    rotations = rotation_from_vector(torch.tensor([0.0, 1.0, 0.0]) * angles[:, None])
    increments = rotation_vector(rotations)
    assert increments[0, 1] > 0 and increments[1, 1] < 0
    torch.testing.assert_close(rotation_from_vector(increments), rotations, atol=5e-7, rtol=0)


def test_fp32_setpoint_retains_live_rotation_roundoff():
    from clab.control.impedance import ImpedanceController
    from clab.rl.kuka_mdp import matrix_to_six, six_to_matrix

    mdp, state, _ = _rollout_inputs(4, "cpu", torch.float32)
    controller = ImpedanceController(mdp.cfg, len(state), "cpu")
    q = mdp.state.get(state, "arm_q")
    controller.reset(torch.arange(len(state)), q)
    p, rotation = controller.tcp_pose(q)
    rng = torch.Generator().manual_seed(219)
    for _ in range(12):
        turn = 0.1 * torch.randn(len(q), 3, generator=rng)
        controller.set_target(p, rotation_from_vector(turn) @ rotation)
        for _ in range(10):
            controller.step_pre(q, mdp.cfg.host_dt)

    measured = matrix_to_six(controller.setpoint_rotation)
    assert not torch.equal(measured, matrix_to_six(six_to_matrix(measured)))
    mdp.state.get(state, "setpoint_position").copy_(controller.setpoint_position)
    mdp.state.get(state, "setpoint_rotation").copy_(measured)
    mdp.state.get(state, "setpoint_velocity").copy_(controller.setpoint_velocity)
    old, new, _ = mdp._command(state, torch.zeros(len(q), 7))
    assert torch.equal(matrix_to_six(old.rotation), measured)
    controller.set_target(p, rotation)
    for _ in range(10):
        controller.step_pre(q, mdp.cfg.host_dt)
    torch.testing.assert_close(matrix_to_six(new.rotation), matrix_to_six(controller.setpoint_rotation),
                               atol=1e-5, rtol=0)
    torch.testing.assert_close(new.velocity, controller.setpoint_velocity, atol=1e-5, rtol=0)


def test_joint_imagination_matches_individual_terms_and_gradients():
    """The shared command, POST geometry and success event keep the separate API's autograd paths."""
    torch.manual_seed(219)
    mdp, state, context = _rollout_inputs(12, "cpu", torch.float32)
    obs = mdp.observe(state, context).repeat(1, 5)
    action = torch.randn(len(state), 7)
    weight = 0.0002 * torch.randn(mdp.input_dim, mdp.delta_dim)
    # Exercise both ordinary approach and the bin placement band.
    fixture = mdp.context.get(context[:4], "fixture_position")
    state[:4, mdp.state.slices["object_position"]] = fixture + state.new_tensor((0, 0, 0.027))
    gradients = []
    endpoints = []
    for joint in (False, True):
        s = state.detach().requires_grad_()
        a = action.detach().requires_grad_()
        if joint:
            features, setpoint, tendon = mdp.command_inputs(s, a, context)
            outputs = mdp.imagine_endpoint(s, a, context, obs, features @ weight, setpoint, tendon)
        else:
            post = mdp.integrate(s, mdp.inputs(s, a, context) @ weight, a, context)
            candidate = mdp._candidate(post, context)
            prior = mdp.state.get(s, "success_count").squeeze(-1)
            reward, done = mdp._reward_from_count(
                s, a, post, mdp._task_reward(s, a, post, context), candidate * (prior + 1)
            )
            outputs = post, reward, done, mdp.advance_obs(obs, post, a, context)
        endpoints.append(tuple(x.detach() for x in outputs))
        objective = sum(x.square().mean() for x in outputs)
        gradients.append(torch.autograd.grad(objective, (s, a)))
    for old, new in zip(*endpoints, strict=True):
        torch.testing.assert_close(new, old, atol=0, rtol=0)
    for old, new in zip(*gradients, strict=True):
        torch.testing.assert_close(new, old, atol=2e-6, rtol=2e-5)


def test_imagination_uses_task_plant_and_actor_poses(monkeypatch):
    """Tasks choose the plant update and the tracked frame independently of the shared setpoint."""
    mdp, state, context = _rollout_inputs(4, "cpu", torch.float32)
    action = state.new_zeros(len(state), mdp.action_dim)
    delta = state.new_zeros(len(state), mdp.delta_dim)
    obs = mdp.observe(state, context).repeat(1, 5)
    _, command, tendon = mdp.command_inputs(state, action, context)
    expected = mdp.integrate(state, delta, action, context)
    expected[:, mdp.state.slices["object_position"]] += 0.02
    end = mdp.state.slices["command_velocity"].stop
    monkeypatch.setattr(mdp, "_integrate_plant", lambda s, d: expected[:, :end])
    # An articulated task tracks its moving key frame in actor observations.
    tracked = expected.clone()
    tracked[:, mdp.state.slices["object_position"]] += 0.04
    expected_obs = mdp.observe(tracked, context)
    poses = mdp._actor_poses(tracked, context)
    monkeypatch.setattr(mdp, "_actor_poses", lambda s, c: poses)

    fit_state = mdp.integrate_command(state, delta, action, command, tendon)
    post, _, _, next_obs = mdp.imagine_endpoint(state, action, context, obs, delta, command, tendon)
    torch.testing.assert_close(fit_state[:, :end], expected[:, :end], atol=0, rtol=0)
    torch.testing.assert_close(post[:, :end], expected[:, :end], atol=0, rtol=0)
    torch.testing.assert_close(next_obs[:, -51:], expected_obs, atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_imagined_gradients(device, dtype):
    torch.manual_seed(87)
    mdp, s, c = _rollout_inputs(4, device, dtype)
    mlp = torch.nn.Sequential(
        torch.nn.Linear(mdp.input_dim, 64), torch.nn.SiLU(), torch.nn.Linear(64, mdp.delta_dim)
    ).to(device)
    mlp.requires_grad_(False)
    a = torch.randn(16, 4, 7, device=device)
    a[:, 0, 6] = 0.0
    a[:, 1, :6] = 2.0
    a[:, 1, 6] = -4
    a[:, 2, :6] = -2.0
    a[:, 2, 6] = 4
    a.requires_grad_()
    obs = mdp.observe(s, c).repeat(1, 5)
    alive = s.new_ones(s.shape[0])
    ret = 0
    for t in range(16):
        # Small metric increments keep the random model in the physical rollout regime.
        delta = 0.01 * mlp(mdp.inputs(s, a[t], c))
        post = mdp.integrate(s, delta, a[t], c)
        reward, done = mdp.reward(s, a[t], post, c)
        ret = ret + 0.99**t * alive * (reward - mdp.action_bound_cost(a[t]))
        alive = alive * (1 - done)
        obs = mdp.advance_obs(obs, post, a[t], c)
        s = post
    (grad,) = torch.autograd.grad(ret.sum(), a)
    print(
        f"{device} 16-step action derivatives finite={grad.isfinite().sum().item()}/{grad.numel()} "
        f"max_abs={grad.abs().max().item():.8g} boundary_grip_min_abs="
        f"{grad[:, 0, 6].abs().min().item():.8g} saturated_pose_min_abs="
        f"{grad[:, 1:3, :6].abs().min().item():.8g}"
    )
    assert grad.isfinite().all() and obs.isfinite().all()
    assert grad[:, 0, 6].abs().min() > 0 and grad[:, 1:3].abs().min() > 0


def test_outer_link_contact_and_bin_support():
    """Check the imagined gates against native mesh distance with an open gripper."""
    import mujoco

    from clab.cell.robot import robot_spec
    from clab.rl.kinematics import GripperKinematics
    from clab.rl.kuka_mdp import Fields, matrix_to_six
    from clab.rl.tasks.box_in_bin.mdp import _BOX_HALF, BoxInBinMDP

    spec = robot_spec()
    probe = spec.worldbody.add_body(name="probe", mocap=True)
    probe.add_geom(name="box_probe", type=mujoco.mjtGeom.mjGEOM_BOX, size=_BOX_HALF, margin=0.001)
    model = spec.compile()
    data = mujoco.MjData(model)
    gripper = GripperKinematics(model, prefix="")
    mdp = BoxInBinMDP(gripper, Fields((("fixture_position", 3), ("fixture_rotation", 6))))
    data.qpos[:7] = np.deg2rad(names.HOME_POSE_DEG)
    mujoco.mj_forward(model, data)
    s = torch.zeros(3, mdp.state_dim)
    mdp.state.get(s, "arm_q").copy_(torch.as_tensor(data.qpos[:7]))
    identity = matrix_to_six(torch.eye(3)).expand(len(s), -1)
    mdp.state.get(s, "object_rotation").copy_(identity)
    driver = gripper.geom_ids[0]
    centre = (
        data.geom_xpos[driver] + data.geom_xmat[driver].reshape(3, 3) @ model.geom_aabb[driver, :3]
    )
    # At this offset the box grazes the spring link while both open jaws are clear.
    positions = mdp.state.get(s, "object_position")
    positions[:] = torch.as_tensor(centre + (0.075, 0, 0))
    data.mocap_pos[model.body("probe").mocapid] = positions[0].numpy()
    mujoco.mj_forward(model, data)
    exact = np.array(
        [
            mujoco.mj_geomDistance(model, data, gid, model.geom("box_probe").id, 1.0, None)
            for gid in gripper.geom_ids
        ]
    )
    pad_gap, link_gap = exact[list(gripper.pad_box_indices)].min(), exact.min()
    print(f"open-hand native gaps: pads {pad_gap:.6f} m, outer links {link_gap:.6f} m")
    assert pad_gap > 0.001 and -0.001 < link_gap < 0

    # Supported with link contact, supported and clear, then airborne but still
    # within native height tolerance (6 mm clearance, within the ±15 mm band).
    positions[1:, 0] += 0.3
    floor = positions + s.new_tensor((0, 0, -0.060))
    floor[2, 2] -= 0.006
    c = torch.cat((floor, identity), -1)
    assert mdp._placed(s, c).eq(1).all()
    s.requires_grad_()
    candidate = mdp._candidate(s, c)
    torch.testing.assert_close(candidate, s.new_tensor((0, 1, 0)))
    assert torch.isfinite(torch.autograd.grad(candidate.sum(), s)[0]).all()

    # Sample 1,024 box poses around one open hand. A 1 mm MuJoCo contact margin
    # gives a native reference with the same clearance threshold as the OBBs.
    from clab.env.task import rotation_z
    from clab.rl.task_geometry import pad_gaps_at_pose, part_boxes_on

    count = 1024
    q = torch.as_tensor(data.qpos[:7]).expand(count, -1)
    hand = gripper(q, q.new_zeros(count, 8))
    boxes = hand.collision_boxes()
    rng = torch.Generator().manual_seed(123)
    offsets = 2 * torch.rand(count, 3, generator=rng, dtype=q.dtype) - 1
    points = boxes[0][:, 0] + 0.12 * offsets
    yaw = 2 * torch.pi * torch.rand(count, generator=rng, dtype=q.dtype)
    box_bounds = part_boxes_on("box_in_bin", "box", q)
    box_R = rotation_z(yaw)
    enclosure = pad_gaps_at_pose(boxes, (points, box_R), box_bounds)
    mesh_gap = hand.mesh_gaps_on_box_axes(points, box_R, box_bounds[1][0])
    coarse_clear = enclosure.amin(-1) > 0.001
    clear = torch.maximum(enclosure, mesh_gap).amin(-1) > 0.001
    native = np.ones(count, dtype=bool)
    probe_id = model.geom("box_probe").id
    mocap = model.body("probe").mocapid[0]
    for i, angle in enumerate(yaw.numpy()):
        data.mocap_pos[mocap] = points[i].numpy()
        data.mocap_quat[mocap] = (np.cos(angle / 2), 0, 0, np.sin(angle / 2))
        mujoco.mj_forward(model, data)
        first, second = data.contact.geom.T
        touched = ((first == probe_id) & np.isin(second, gripper.geom_ids)) | (
            (second == probe_id) & np.isin(first, gripper.geom_ids)
        )
        native[i] = not touched.any()
    ref = torch.as_tensor(native)
    counts = [
        int((u & v).sum()) for u, v in ((ref, clear), (ref, ~clear), (~ref, clear), (~ref, ~clear))
    ]
    print(
        "1024 near-hand probes [both clear, native-only clear, surrogate-only clear, neither clear]:",
        counts,
    )
    print("Native-clear rejected by enclosure only:", int((ref & ~coarse_clear).sum()))
    assert counts[0] and not counts[2] and counts[3]
    assert counts[1] < int((ref & ~coarse_clear).sum())


def test_all_tasks_bound_bootstrap_and_success_counter_scale():
    from clab.rl.kuka_mdp import Fields
    from clab.rl.tasks import TASK_BINDINGS

    for name, binding in TASK_BINDINGS.items():
        mdp = binding.mdp(None, Fields(binding.context_fields))
        # These tasks cap continuation below the +10 terminal reward.
        expected = {"shape_sorter": 4.0, "color_sort": 6.0, "sweep": 6.0}.get(name, 12.0)
        assert mdp.bootstrap_limit == expected, name
        assert mdp.critic_std_floor.shape == (mdp.critic_dim,), name
        nonzero = mdp.critic_std_floor.nonzero().flatten().tolist()
        assert len(nonzero) == 1, (name, nonzero)
        slot = nonzero[0]
        s0 = torch.zeros(1, mdp.state_dim)
        s1 = s0.clone()
        mdp.state.get(s1, "success_count").fill_(1.0)
        c = torch.zeros(1, mdp.context_dim)
        obs0 = torch.zeros(1, mdp.obs_dim)
        obs1 = obs0.clone()
        if name == "drawer":
            obs1[:, -2] = 1.0 / mdp.required_steps
        diff = mdp.critic_features(s1, c, obs1) - mdp.critic_features(s0, c, obs0)
        assert diff.nonzero(as_tuple=False)[:, 1].tolist() == [slot], name
        expected = 1.0 / mdp.required_steps if name == "drawer" else 1.0
        assert mdp.critic_std_floor[slot].item() == pytest.approx(expected), name
