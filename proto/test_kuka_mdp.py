"""Exercise the world-model MDP against live, seeded box-in-bin transitions.

From proto/ with CLab-kuka's environment active and CUDA available, run
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest --rootdir=. -s -q test_kuka_mdp.py`.
Run `TRITON_DEFAULT_FP_FUSION=0 python test_kuka_mdp.py` with a fresh Inductor
cache for the eager and compiled 4,096-row FP32 training transition.
The environment uses CLab's 20 Hz impedance policy step. Poses are in
iiwa_link_0, lengths in metres and angles in radians. The expert comparison
writes a per-step disagreement CSV in pytest's temporary directory. Pytest's
cache and MuJoCo's log may be written in the working directory.
"""

import csv
import statistics
import sys
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from clab.cell import names
from clab.cell.control import DECIMATION, imp_action_cfg, imp_robot_cfg, sim_cfg
from clab.cell.scene import make_scene_cfg
from clab.control.actions import arm_term
from clab.control.arm import rotation_from_vector
from clab.control.impedance import rotvec
from clab.env.make import _reset, _root_body, reset_episodes
from clab.env.task import contact_sensor
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg

from clab.tasks import load_task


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
    absolute = expert.act().to(arm.controller.setpoint_position.dtype)
    p, R = arm.controller.tcp_pose(arm.joint_state()[0])
    delta_p = (absolute[:, :3] - p) / arm.cfg.position_scale
    delta_R = rotation_from_vector(absolute[:, 3:6]) @ R.mT
    delta_r = rotvec(delta_R) / arm.cfg.orientation_scale
    return torch.cat((delta_p.clamp(-1, 1), delta_r.clamp(-1, 1), absolute[:, 6:]), -1).float()


def _direct_actor_inputs(env, entities):
    from mjlab.utils.lab_api.math import matrix_from_quat

    obj, fixture = (env.scene[name].data for name in entities)
    arm = arm_term(env)
    site = env.sim.mj_model.site("robot/" + names.TCP_SITE).id
    tendon = env.sim.mj_model.tendon("robot/" + names.GRIPPER_TENDON).id
    return (
        obj.root_link_pos_w,
        matrix_from_quat(obj.root_link_quat_w),
        fixture.root_link_pos_w,
        matrix_from_quat(fixture.root_link_quat_w),
        env.action_manager.action,
        arm.joint_state()[0],
        env.sim.data.ten_length[:, tendon, None],
        env.sim.data.site_xpos[:, site],
        env.sim.data.site_xmat[:, site].reshape(-1, 3, 3),
    )


def _direct_actor_frame(env, entities=("box", "bin"), direct_readings=None):
    from kuka_mdp import actor_frame

    direct = _direct_actor_inputs(env, entities)
    if direct_readings is not None:
        direct_readings.append(tuple(x.clone() for x in direct))
    return actor_frame(*direct)


def test_actor_axis_angle_across_half_turn():
    from kuka_mdp import actor_frame, rotation_vector

    axis = torch.tensor([0.94, 0.34, 0.0003], dtype=torch.float64)
    axis = axis / axis.norm()
    angles = axis.new_tensor([torch.pi - 1e-7, torch.pi + 1e-7])
    rotations = rotation_from_vector(angles[:, None] * axis)
    pos = axis.new_zeros(2, 3)
    joints = axis.new_zeros(2, 7)
    basis = torch.eye(3, dtype=axis.dtype).expand_as(rotations)
    frame = actor_frame(pos, basis, pos, basis, joints, joints, joints[:, :1], pos, rotations)
    tcp_angle = frame[:, 24:27]
    torch.testing.assert_close(tcp_angle, angles[:, None] * axis, atol=2e-14, rtol=0)
    torch.testing.assert_close(rotation_from_vector(tcp_angle), rotations, atol=2e-14, rtol=0)
    principal = rotation_vector(rotations)
    torch.testing.assert_close(principal[0], -principal[1], atol=2e-14, rtol=0)
    torch.testing.assert_close(rotation_from_vector(principal), rotations, atol=2e-14, rtol=0)


def _mixed_trace(
    env,
    task,
    adapter,
    entities=("box", "bin"),
    direct_readings=None,
    *,
    frame_reader=None,
    step=None,
):
    if frame_reader is None:
        frame_reader = partial(
            _direct_actor_frame, entities=entities, direct_readings=direct_readings
        )
    step = env.step if step is None else step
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
        step(action)
        s1, _ = adapter.read()
        rows.append((s, action, s1, c, frame_reader(env)))
    return tuple(torch.stack(column) for column in zip(*rows, strict=True))


def _check_mixed(mdp, trace):
    s, a, s1, c, frame = trace
    # Batch short blocks of contiguous real transitions without changing their coordinates.
    obs_err = s.new_zeros(39)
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
    from kuka_mdp import rotation_vector, six_to_matrix

    features = mdp.inputs(state, action, context)
    g, f = mdp.state.get, mdp.input.get
    model_end = mdp.state.slices["previous_action"].start
    torch.testing.assert_close(features[:, :model_end], state[:, :model_end], rtol=0, atol=0)
    torch.testing.assert_close(features[:, -mdp.context_dim :], context, rtol=0, atol=0)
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
        ("object_in_target", 6),
        ("previous_action", 7),
        ("arm_q", 7),
        ("driver", 1),
        ("tcp", 6),
        ("object_in_tcp", 6),
        ("target_in_tcp", 6),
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
    return field_errors


@torch.inference_mode()
def test_capture_observation_and_integration():
    from capture import KukaAdapter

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
def test_expert_candidate_agreement(tmp_path):
    from capture import KukaAdapter
    from clab.env.make import success_steps
    from clab.eval.graph_step import GraphStep

    task = load_task("box_in_bin")
    env = ManagerBasedRlEnv(_relative_env_cfg(task), device="cuda:0")
    try:
        arm, graph, adapter = arm_term(env), GraphStep(env), KukaAdapter(env)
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
                graph.step(_expert_action(expert, arm))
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
            f"[neither, surrogate-only, native-only, both] {totals.tolist()}, {graph.stats}",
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
            f"{graph.stats['graph_steps'] * env.num_envs} simulated endpoints",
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
    from box_in_bin_mdp import BoxInBinMDP
    from clab.cell.robot import robot_spec
    from kinematics import GripperKinematics
    from kuka_mdp import Fields, matrix_to_six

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
    torch.testing.assert_close(task_reward[:2] - task_reward[2:], s.new_full((2,), 2))
    gradient = torch.autograd.grad(task_reward.sum(), action)[0]
    torch.testing.assert_close(gradient[:, 6], s.new_tensor((0, -1, -1, -1)))

    c[:, 0] -= 0.2
    opened = s.clone()
    get(opened, "gripper_q").zero_()
    assert mdp._candidate(s, c).eq(0).all()
    assert mdp._candidate(opened, c).eq(1).all()
    released = mdp._task_reward(s, action, opened, c)
    held = mdp._task_reward(s, action, s, c)
    torch.testing.assert_close(released - held, s.new_full((4,), 0.2))

    # The tenth consecutive candidate earns the event exactly once.
    get(s, "success_count").copy_(s.new_tensor((8, 9, 10, 11)).unsqueeze(-1))
    noop = torch.zeros_like(action)
    reward, done = mdp.reward(s, noop, opened, c)
    torch.testing.assert_close(reward - reward[0], s.new_tensor((0, 10, 0, 0)))
    torch.testing.assert_close(done, s.new_tensor((0, 1, 1, 1)))


def _task_factory(task_name, monkeypatch):
    """Bind the proto module to the checked-in production task factory for this test."""
    import capture

    import clab
    import clab.tasks

    # The installed core provides the hardware and native tasks; this checkout
    # supplies the SuperMimic factory until the core is vendored.
    source = Path(__file__).resolve().parents[1] / "src" / "clab"
    for package, path in ((clab, source), (clab.tasks, source / "tasks")):
        monkeypatch.setattr(package, "__path__", [*package.__path__, str(path)])
    from clab.tasks.base import ManipulationTask

    monkeypatch.setitem(sys.modules, f"clab.tasks.{task_name}.supermimic", capture)
    task = ManipulationTask()
    task.name = task_name
    task.supermimic_adapter = "KukaAdapter"
    return task


@pytest.mark.parametrize(
    ("task_name", "obj", "fixture", "task_colliders"),
    (
        ("box_in_bin", "box", "bin", 6),
        ("banana", "banana", "plate", 25),
        ("shelf_place", "bowl", "shelf", 41),
    ),
)
@torch.inference_mode()
def test_randomized_context_and_terminal_snapshot(
    task_name, obj, fixture, task_colliders, monkeypatch
):
    from capture import NativeSuccessHold, install_capture
    from clab.eval.dynamics import EvalDynamics, EvalDynamicsCfg
    from mjlab.managers.termination_manager import TerminationTermCfg

    task = load_task(task_name)
    cfg = _relative_env_cfg(task, worlds=2)
    cfg.events["reset_from_bank"] = cfg.events.pop("reset")
    cfg.auto_reset = True
    cfg.terminations = {
        "success": TerminationTermCfg(func=NativeSuccessHold, params={"predicate": task.success}),
        "two_steps": TerminationTermCfg(
            func=lambda env: env.episode_length_buf >= 2, time_out=True
        ),
    }
    install_capture(cfg)
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        seeds = [47, 53]
        reset_episodes(env, seeds)
        factory = _task_factory(task_name, monkeypatch)
        recorder = env.recorder_manager
        contract = factory.supermimic_contract(env)
        assert not hasattr(env, "_kuka_mdp_capture") and env.recorder_manager is recorder
        adapter = factory.make_supermimic_adapter(env)
        mdp = adapter.mdp
        assert mdp.contract() == contract and contract["task"] == task_name
        assert "largest quaternion component positive" in contract["coordinates"]
        _, nominal = adapter.read()
        assert nominal.shape == (2, 103 + 3 * (12 + task_colliders + 1))
        body = f"{obj}/{obj}"
        dr = EvalDynamics(env, EvalDynamicsCfg())
        params = [dr.sample(seed) for seed in seeds]
        dr.apply(params)
        _, randomized = adapter.read()
        c = mdp.context.get
        mass_factor = c(nominal, "body_mass").new_tensor(
            [[p["objects"][body]["mass"], *p["link_mass"]] for p in params]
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
        com[:, :3] += randomized.new_tensor([p["objects"][body]["com"] for p in params])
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
        # The object, fixture and table follow the twelve finger collision geoms.
        friction[:, len(mdp.gripper.geom_ids) :] *= randomized.new_tensor(
            [p["surface_friction"] for p in params]
        )[:, None, None]
        torch.testing.assert_close(c(randomized, "geom_friction"), friction.flatten(1))
        torch.testing.assert_close(c(randomized, "cabinet_D"), arm_term(env).cabinet.D.float())

        a = torch.full((2, 7), 0.1, device=env.device)
        env.step(a)
        post = adapter.post_step()
        live, _ = adapter.read()
        torch.testing.assert_close(post, live, atol=1e-6, rtol=0)
        physical = env.scene[obj].data
        torch.testing.assert_close(
            mdp.state.get(live, "object_velocity"),
            torch.cat((physical.root_link_lin_vel_w, physical.root_link_ang_vel_w), dim=-1),
            atol=1e-5,
            rtol=0,
        )
        direct = _direct_actor_frame(env, (obj, fixture))
        history = direct.repeat(1, 5)
        assert adapter.validate_observation(live, randomized, history) <= 1e-5
        _, _, _, timeout, _ = env.step(a)
        post, (reset, _) = adapter.post_step(), adapter.read()
        state = mdp.state.get
        assert (
            timeout.all()
            and (state(post, "clock") == 2).all()
            and (state(reset, "clock") == 0).all()
        )
        torch.testing.assert_close(state(post, "previous_action"), a)
        surrogate, native = adapter.candidate_comparison(post, randomized)
        assert not (surrogate | native).any()
        print(
            f"{task_name}, 2 randomized worlds: all 11 physical context fields verified;"
            " two terminal snapshots retained through autoreset",
            flush=True,
        )
    finally:
        env.close()


@torch.inference_mode()
def test_positive_candidate_survives_autoreset():
    from capture import KukaAdapter, NativeSuccessHold, install_capture
    from mjlab.managers.termination_manager import TerminationTermCfg

    cfg = _relative_env_cfg(load_task("banana"), worlds=2)
    cfg.auto_reset = True
    cfg.terminations = {
        "success": TerminationTermCfg(
            func=NativeSuccessHold,
            params={"predicate": lambda env: torch.arange(env.num_envs, device=env.device) == 0},
        ),
        "one_step": TerminationTermCfg(func=lambda env: env.episode_length_buf >= 1, time_out=True),
    }
    install_capture(cfg)
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        reset_episodes(env, [47, 53])
        adapter = KukaAdapter(env)
        _, context = adapter.read()
        env.step(torch.zeros(2, 7, device=env.device))
        post = adapter.post_step()
        _, native = adapter.candidate_comparison(post, context)
        assert native.tolist() == [True, False]
        assert adapter.mdp.state.get(post, "success_count").flatten().tolist() == [1, 0]
        assert not adapter.native_candidate.any()
        assert not adapter.mdp.state.get(adapter.read()[0], "success_count").any()
    finally:
        env.close()


def _rollout_inputs(rows, device, mdp=None):
    from box_in_bin_mdp import BoxInBinMDP
    from capture import BOX_CONTEXT_FIELDS
    from clab.cell.robot import robot_spec
    from kinematics import GripperKinematics, IiwaKinematics
    from kuka_mdp import Fields, matrix_to_six

    if mdp is None:
        gripper = GripperKinematics(robot_spec(actuation="torque").compile(), prefix="")
        mdp = BoxInBinMDP(gripper, Fields(BOX_CONTEXT_FIELDS), controller_dtype=torch.float32)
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


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_imagined_gradients(device):
    _check_imagined_gradients(_rollout_inputs(4, device))


def _check_imagined_gradients(inputs):
    torch.manual_seed(87)
    mdp, s, c = inputs
    device = s.device
    initial = s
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
    variables = (a, initial) if initial.requires_grad else (a,)
    grad, *initial_grad = torch.autograd.grad(ret.sum(), variables)
    print(
        f"{device} 16-step action derivatives finite={grad.isfinite().sum().item()}/{grad.numel()} "
        f"max_abs={grad.abs().max().item():.8g} boundary_grip_min_abs="
        f"{grad[:, 0, 6].abs().min().item():.8g} saturated_pose_min_abs="
        f"{grad[:, 1:3, :6].abs().min().item():.8g}"
    )
    assert grad.isfinite().all() and obs.isfinite().all()
    assert grad[:, 0, 6].abs().min() > 0 and grad[:, 1:3].abs().min() > 0
    return initial_grad


def benchmark_imagination(mdp=None):
    benchmark_transition(*_rollout_inputs(4096, "cuda", mdp))


def benchmark_transition(mdp, s, c):
    obs = mdp.observe(s, c).repeat(1, 5)
    torch.manual_seed(151)
    a = torch.randn(4096, 7, device=s.device)
    delta = 0.01 * torch.randn(4096, mdp.delta_dim, device=s.device)

    def step(s, a, c, delta, obs):
        features = mdp.inputs(s, a, c)
        post = mdp.integrate(s, delta, a, c)
        reward, done = mdp.reward(s, a, post, c)
        return (
            features,
            post,
            reward - mdp.action_bound_cost(a),
            done,
            mdp.advance_obs(obs, post, a, c),
        )

    args = (s, a, c, delta, obs)
    runs = (step, torch.compile(step, fullgraph=True))
    for fn in runs:
        for _ in range(3):
            fn(*args)
    torch.cuda.synchronize()
    # Pair samples after compilation so both measurements see the same shared load.
    samples = [[], []]
    output = [None, None]
    for i in range(10):
        for index in (i % 2, 1 - i % 2):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            output[index] = runs[index](*args)
            end.record()
            end.synchronize()
            samples[index].append(start.elapsed_time(end))
    for label, times in zip(("eager", "compiled"), samples, strict=True):
        print(
            f"{label} rows=4096 median_ms={statistics.median(times):.3f} "
            f"range_ms=[{min(times):.3f}, {max(times):.3f}]",
            flush=True,
        )
    eager, compiled = output
    errors = [(x - y).abs().max().item() for x, y in zip(compiled, eager, strict=True)]
    print(f"max_abs_by_output={errors}", flush=True)
    for x, y in zip(compiled, eager, strict=True):
        torch.testing.assert_close(x, y, atol=1e-4, rtol=1e-4)


def test_actor_axis_at_a_half_turn():
    """Independent float32 readings either side of pi keep the same actor axis."""
    import math

    from kuka_mdp import actor_frame

    angles = torch.tensor([math.pi - 2e-7, math.pi + 2e-7])
    axes = torch.tensor([[0.0, 1.0, 0.0]]) * angles[:, None]
    rotations = rotation_from_vector(axes)
    pos, joints = torch.zeros(2, 3), torch.zeros(2, 7)
    basis = torch.eye(3).expand_as(rotations)
    encoded = actor_frame(pos, basis, pos, basis, joints, joints, joints[:, :1], pos, rotations)
    encoded = encoded[:, 24:27]
    torch.testing.assert_close(encoded, axes, rtol=0, atol=5e-7)
    torch.testing.assert_close(rotation_from_vector(encoded), rotations, rtol=0, atol=5e-7)


def test_outer_link_contact_and_bin_support():
    """Check the imagined gates against native mesh distance with an open gripper."""
    import mujoco
    from box_in_bin_mdp import _BOX_HALF, BoxInBinMDP
    from clab.cell.robot import robot_spec
    from kinematics import GripperKinematics
    from kuka_mdp import Fields, matrix_to_six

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
    from task_geometry import pad_gaps_at_pose, part_boxes_on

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


if __name__ == "__main__":
    benchmark_imagination()
