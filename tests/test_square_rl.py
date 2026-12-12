"""Check square expert targets, actor frames and imagined reward gradients on CPU.

Run `uv run pytest -qs tests/test_square_rl.py` with CUDA_VISIBLE_DEVICES empty.
Poses are in iiwa_link_0, distances in metres, angles in radians, quaternions wxyz.
Fixtures use the native task and its two-world simulation or controlled tensor poses.
"""

import math
from contextlib import closing

import mujoco
import numpy as np
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import (
    quat_apply,
    quat_apply_inverse,
    quat_from_matrix,
)

from clab.cell import names
from clab.cell.robot import robot_spec
from clab.cell.workspace import TABLE_Z
from clab.control.arm import rotation_from_vector, rotation_vector
from clab.env.make import make_env, reset_episodes
from clab.env.task import rotation_z, write_state, yaw_quaternion
from clab.expert import top_down
from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.kinematics import GripperKinematics, IiwaKinematics
from clab.rl.kuka_mdp import Fields, matrix_to_six
from clab.rl.reset_validation import validate_detailed
from clab.rl.resets import snapshot
from clab.rl.task_geometry import distance_reward, grasp_angle, grasp_symmetries
from clab.rl.tasks.square import geometry
from clab.rl.tasks.square.binding import (
    RESET_CATEGORIES,
    TASK_BINDING,
    reset_region_ok,
)
from clab.rl.tasks.square.mdp import SquareMDP
from clab.tasks import load_task
from clab.tasks.square import geometry as native
from clab.tasks.square import task


@pytest.fixture(scope="module")
def square_env():
    env = ManagerBasedRlEnv(make_train_env_cfg("square", 2, play=True), device="cpu")
    try:
        reset_episodes(env, [47, 53])
        yield env
    finally:
        env.close()


def test_bank_phases(square_env):
    phases = [p.name for p in load_task("square").expert(square_env).phases]
    categories = list(RESET_CATEGORIES.values())
    assert [(entry.phase, phases[phases.index(entry.phase) + 1]) for entry in categories] == [
        ("pick_approach", "pick_descend"),
        ("pick_descend", "close"),
        ("close", "pick_lift"),
        ("pick_lift", "align"),
        ("place_hover", "place_lower"),
        ("place_lower", "open"),
    ]
    assert [e.condition for e in categories] == ["approach", "pregrasp"] + ["grasped"] * 4


def test_native_geometry_grid():
    """Probe both ends of the rod, a rotated square bore, the height band and both nut faces."""
    index = torch.arange(60)
    peg_pos = torch.stack((0.43 + 0.004 * index, 0.12 * (index % 3 - 1), 0.05 + 0 * index), -1)
    peg_rot = rotation_z(0.07 * index) @ rotation_from_vector(
        torch.tensor((0.11, 0.08, 0.0)).expand(len(index), -1)
    )
    # Include centered 45-degree fits and near-threshold failures for both axial and lateral tests.
    offset = torch.zeros_like(peg_pos)
    offset[:, 0] = torch.tensor((0, 0.0016, 0.00774, 0.00776))[index % 4]
    offset[:, 2] = torch.tensor((-0.0221, -0.0206, -0.0179, 0, 0.0207, 0.040))[index % 6]
    roll = torch.zeros_like(offset)
    roll[:, 0] = torch.tensor((0, 4.9, 5.1, 90, 180)).deg2rad()[index % 5]
    nut_rot = peg_rot @ rotation_z((index % 2) * (math.pi / 4)) @ rotation_from_vector(roll)
    peg_q, nut_q = quat_from_matrix(peg_rot), quat_from_matrix(nut_rot)
    nut_pos = peg_pos + quat_apply(peg_q, offset)
    pose = nut_pos, nut_q, peg_pos, peg_q
    cfg = task.CRITERIA
    relative = quat_apply_inverse(peg_q, nut_pos - peg_pos)
    normal = torch.zeros_like(relative)
    normal[:, 2] = 1
    normal = quat_apply_inverse(peg_q, quat_apply(nut_q, normal))
    expected = dict(
        threaded=native.threaded_geometry(*pose, axial_tolerance=cfg.max_penetration),
        height=(relative[:, 2] - native.NUT_SEATED_OFFSET).abs() <= cfg.seated_height_tolerance,
        tilt=normal[:, 2].abs() >= math.cos(math.radians(cfg.max_tilt_degrees)),
    )
    actual = geometry.square_success_geometry(*pose)
    mismatches = {}
    for name, ref in expected.items():
        assert ref.any() and (~ref).any()
        mismatches[name] = int((actual[name] != ref).sum())
    seated = actual["threaded"] & actual["height"] & actual["tilt"]
    assert seated.any()
    mismatches["seated"] = int((seated != native.seating_geometry(*pose, cfg)).sum())
    print(f"Square geometry, {len(index)} poses, mismatch counts {mismatches}")
    assert max(mismatches.values()) == 0


@torch.no_grad()
def test_expert_targets_and_actor_history(square_env):
    """Compare six successive two-world poses with the actual expert, simulator sites and history."""
    env = square_env
    adapter = KukaAdapter(env)
    assert isinstance(adapter.mdp, SquareMDP)
    assert adapter.mdp.obs_dim == 255 and adapter.mdp.frame_dim == 51
    pose_noise = (0.001,) * 3 + (0.005,) * 6
    assert (
        TASK_BINDING.measurements.noise == pose_noise + (0.0,) * 7 + (0.001,) * 8 + pose_noise * 3
    )
    metric = dict(grasp_m=0.0, wrist_rad=0.0, goal_m=0.0, actor=0.0, dense=0.0, manipulation=0.0)
    ids = torch.arange(env.num_envs)
    expert = load_task("square").expert(env)
    measured = TASK_BINDING.measurements(env)
    history = env.observation_manager.compute(update_history=True)["actor"]
    for i in range(6):
        # Near and far workspace edges exercise plan_turn's reach-aware wrist choice.
        peg = torch.tensor(((0.439, -0.04, 0.05), (0.730, 0.04, 0.05)))
        peg_q = yaw_quaternion(torch.tensor((0.11, -0.28)) + i * 0.16)
        nut = peg + torch.tensor(((-0.09 + 0.01 * i, 0.08, -0.04), (0.0, 0.0, -0.02)))
        yaw = torch.tensor((0.65 + i * 0.62, -1.42 + i * 0.49))
        nut_q = quat_from_matrix(
            rotation_z(yaw)
            @ rotation_from_vector(torch.tensor(((0.25, -0.06, 0), (0.0, 0.0, 0.0))))
        )
        write_state(env, "nut", ids, nut, nut_q)
        write_state(env, "peg", ids, peg, peg_q)
        env.sim.forward()
        phase = i * 0.74 + torch.arange(6) * 0.5 + ids[:, None]
        grip = torch.where((ids + i) % 3 == 0, 1.0, -1.0)
        action = torch.cat((0.35 * phase.sin(), grip[:, None]), -1)
        observations, _, terminated, truncated, _ = env.step(action)
        assert not (terminated | truncated).any()

        pose = measured.pose(env)
        task.plan_turn(expert.ctx, ids)
        p_ref, yaw_ref = task.grasp(expert.ctx)
        r_ref = top_down(yaw_ref)
        goal_ref = task.goal(expert.ctx)
        p, r = geometry.square_grasp_pose(*pose)
        goal, _ = geometry.square_goal(pose[2])
        metric["grasp_m"] = max(metric["grasp_m"], float((p - p_ref).norm(dim=-1).max()))
        turn = rotation_vector(r.double() @ r_ref.double().mT)
        metric["wrist_rad"] = max(metric["wrist_rad"], float(turn.norm(dim=-1).max()))
        metric["goal_m"] = max(metric["goal_m"], float((goal - goal_ref).norm(dim=-1).max()))
        for symmetry in grasp_symmetries(r):
            assert grasp_angle(r_ref @ symmetry, r).max() < 1e-5

        tcp, tcp_r = measured.measured_tcp(env)
        reach, transport, placed = measured.targets(env, tcp, tcp_r)
        ref_distance = (tcp - p_ref).norm(dim=-1) + 0.05 * grasp_angle(tcp_r, r_ref)
        dense = torch.stack((reach, transport))
        ref = torch.stack(
            (distance_reward(ref_distance), distance_reward((pose[0] - goal_ref).norm(dim=-1)))
        )
        metric["dense"] = max(metric["dense"], float((dense - ref).abs().max()))
        seated = task.success_terms(env)["seated"]
        torch.testing.assert_close(placed, seated)
        assert seated.tolist() == [False, True]
        both_pads = env.scene["left_grasp"].data.found.flatten(1).any(-1) & (
            env.scene["right_grasp"].data.found.flatten(1).any(-1)
        )
        opened = measured.opening(env) >= measured.open_width
        assert opened.all() and not both_pads.any()
        gates = torch.stack(((opened | both_pads) & ~seated, both_pads | seated))
        gated = torch.stack(measured.manipulation(env))
        metric["manipulation"] = max(
            metric["manipulation"], float((gated - gates * ref).abs().max())
        )

        actual = observations["actor"]
        s, c = adapter.read()
        torch.testing.assert_close(actual[:, -51:][:, 9:16], action, atol=0, rtol=0)
        history = adapter.mdp.advance_obs(history, s, action, c)
        metric["actor"] = max(
            metric["actor"],
            adapter.validate_observation(s, c, actual),
            float((history - actual).abs().max()),
        )
    frames = history.reshape(2, 5, 51)
    spans = frames.amax(1) - frames.amin(1)
    assert (spans[:, 16:23] > 1e-5).all() and (spans[:, 23] > 1e-3).all()
    print(f"Square expert/actor, 12 states, maximum errors {metric}")
    assert max(metric.values()) <= 1e-5


@pytest.fixture(scope="module")
def mdp():
    return SquareMDP(
        GripperKinematics(robot_spec().compile(), prefix=""),
        Fields((("fixture_position", 3), ("fixture_rotation", 6))),
    )


def _held_state(mdp, n):
    s = torch.zeros(n, mdp.state_dim)
    get = mdp.state.get
    q = get(s, "arm_q")
    q.copy_(torch.tensor(names.HOME_POSE_DEG).deg2rad())
    get(s, "q_des").copy_(q)
    tcp, wrist = IiwaKinematics.tcp_pose(q)
    get(s, "setpoint_position").copy_(tcp)
    get(s, "setpoint_rotation").copy_(matrix_to_six(wrist))
    get(s, "object_rotation").copy_(matrix_to_six(torch.eye(3)))
    # 0.52 rad gives a 31.89 mm minimum between the opposed pad faces.
    get(s, "gripper_q").copy_(s.new_tensor((0.52, 0.0, 0.52, -0.52) * 2))
    # The expert puts the TCP above the nut; only the distal pad pair overlaps the handle.
    pinch_offset = s.new_tensor((task.HANDLE_X, 0, task.GRASP_HEIGHT))
    get(s, "object_position").copy_(tcp - pinch_offset)
    return s


def _context(mdp, s, relative):
    nut = mdp.state.get(s, "object_position")
    return torch.cat(
        (nut - nut.new_tensor(relative), matrix_to_six(torch.eye(3)).expand(len(s), -1)), -1
    )


@pytest.mark.parametrize(
    ("offset", "reward_difference", "slope"),
    [
        ((0.03, 0.0, 0.07), -0.025, (0, -0.0125, -0.0125, -0.0125)),
        ((0.005, 0.0, 0.07), 0.0125, (0.00625, 0.00625, 0.00625, 0)),
        ((0.0, 0.0, 0.00), 0.01, (0.005, 0.005, 0.005, 0)),
    ],
)
def test_gripper_decision_gradients(mdp, offset, reward_difference, slope):
    s = _held_state(mdp, 4)
    c = _context(mdp, s, offset)
    action = s.new_zeros(4, 7)
    action[:, 6] = s.new_tensor((-2, -0.5, 0, 2))
    action.requires_grad_()
    holding, _ = mdp._grasp(s, mdp._pose(s, c))
    assert holding.eq(1).all()
    reward = mdp._task_reward(s, action, s, c)
    torch.testing.assert_close(reward[2:] - reward[:2], s.new_full((2,), reward_difference))
    (grad,) = torch.autograd.grad(reward.sum(), action)
    assert grad.isfinite().all()
    torch.testing.assert_close(grad[:, 6], s.new_tensor(slope))


def test_open_hand_reaching_pose_gradient(mdp):
    """A local Cartesian command through the actual FK should point the open hand toward the grasp."""
    s = _held_state(mdp, 1)
    g = mdp.state.get
    q = g(s, "arm_q")
    q += s.new_tensor((0.05, 0.12, 0.1, 0.1, 0.06, -0.19, 0.12))
    g(s, "q_des").copy_(q)
    tcp, wrist = IiwaKinematics.tcp_pose(q)
    g(s, "setpoint_position").copy_(tcp)
    g(s, "setpoint_rotation").copy_(matrix_to_six(wrist))
    g(s, "gripper_q").zero_()
    g(s, "object_position").copy_(tcp + s.new_tensor((0.13, -0.06, -0.07)))
    g(s, "object_rotation").copy_(matrix_to_six(rotation_z(torch.tensor([0.37]))))
    c = _context(mdp, s, (0.1, 0.1, 0.0))
    goal, target = geometry.square_grasp_pose(*mdp._pose(s, c))
    expected = torch.cat((goal - tcp, rotation_vector(target @ wrist.mT)), -1)
    expected[:, 2] += 0.08

    def cartesian(joints):
        p, r = IiwaKinematics.tcp_pose(joints)
        d = r @ wrist[0].mT
        spin = torch.stack((d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]))
        return torch.cat((p, spin * 0.5))

    # Give the world model an exact local arm response. No trained network is needed for this derivative.
    inverse = torch.linalg.pinv(torch.autograd.functional.jacobian(cartesian, q[0]))
    action = s.new_zeros(1, 7, requires_grad=True)
    arm_delta = (action[:, :6] * s.new_tensor((0.02,) * 3 + (0.1,) * 3)) @ inverse.T
    delta = torch.cat((arm_delta, s.new_zeros(1, mdp.delta_dim - 7)), -1)
    _, command, tendon = mdp.command_inputs(s, action, c)
    obs = mdp.observe(s, c).repeat(1, 5)
    _, reward, _, _ = mdp.imagine_endpoint(s, action, c, obs, delta, command, tendon)
    (grad,) = torch.autograd.grad(reward.sum(), action)
    print(f"Square open-hand pose derivatives {grad[0, :6].tolist()}")
    assert grad.isfinite().all() and (grad[:, :6] * expected > 0).all()
    closed = s.clone()
    g(closed, "gripper_q").copy_(s.new_tensor((0.75, 0.0, 0.75, -0.75) * 2))
    closed_reward = mdp._task_reward(closed, action, closed, c)
    torch.testing.assert_close(closed_reward, mdp._task_reward(s, action, s, c) * 0.25)


def test_success_streak_support_speed_and_clearance(mdp):
    s = _held_state(mdp, 5)
    g = mdp.state.get
    nut = g(s, "object_position")
    nut.copy_(s.new_tensor((0.63, -0.1, 0.03)))
    c = _context(mdp, s, (0, 0, native.NUT_SEATED_OFFSET))
    nut[1, 2] += 0.0015  # inside the seated height band, above the support band
    nut[2, 2] -= mdp.shaping.imagined_penetration_tolerance + 0.0015
    g(s, "object_velocity")[3, 0] = mdp.shaping.rest_linear + 0.0001
    g(s, "object_velocity")[4, 4] = mdp.shaping.rest_angular + 0.001
    assert mdp._candidate(s, c).tolist() == [1, 0, 0, 0, 0]
    a = s.new_zeros(5, 7)
    obs = mdp.observe(s, c).repeat(1, 5)
    delta = s.new_zeros(5, mdp.delta_dim)
    for i in range(1, 12):
        _, command, tendon = mdp.command_inputs(s, a, c)
        next_s, reward, done, obs = mdp.imagine_endpoint(s, a, c, obs, delta, command, tendon)
        assert g(next_s, "success_count").flatten().tolist() == [i, 0, 0, 0, 0]
        assert done.tolist() == [int(i >= 10), 0, 0, 0, 0]
        if i == 1:
            ordinary = reward.detach().clone()
        expected = ordinary.clone()
        if i == 10:
            expected[0] += 10
        torch.testing.assert_close(reward, expected)
        s = next_s


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize(
    "z_mm, axis_mm, tilt_deg, threaded, failure",
    [
        (22, 0, 0, False, "thread_axial"),
        (42, 0, 0, False, "thread_axial"),
        (-20.643, 0, 0, True, None),
        (-23.5, 0, 0, True, None),
        (-25, 0, 0, True, None),
        (-25, 1.5, 3, True, None),
        (-23, 1.5, 6, True, None),
        # At 6 degrees the low rim adds 4.52 mm to the centre's 5 mm penetration.
        (-25, 1.5, 6, True, "no_penetration"),
        (-29.5, 0, 0, False, "no_penetration"),
        (-19, 0, 11, True, "tilt"),
        (-20, 8, 0, False, "thread_hole"),
        (-20, 0, 0, True, "released"),
        (-18.5, 0, 0, True, "supported"),
    ],
)
def test_square_seating_tolerances(mdp, flipped, z_mm, axis_mm, tilt_deg, threaded, failure):
    s = _held_state(mdp, 1)
    get = mdp.state.get
    offset = (axis_mm / 1000, 0, z_mm / 1000)
    if failure != "released":
        get(s, "gripper_q").zero_()
        peg = s.new_tensor((0.63, -0.1, TABLE_Z + task.PEG_ROOT_Z))
        get(s, "object_position").copy_(peg + s.new_tensor(offset))
    roll = math.radians(tilt_deg + 180 * flipped)
    rot = rotation_from_vector(s.new_tensor([[roll, 0, 0]]))
    get(s, "object_rotation").copy_(matrix_to_six(rot))
    c = _context(mdp, s, offset)
    action = s.new_zeros(1, 7)
    action[:, 6] = 1
    get(s, "previous_action").copy_(action)
    margins = mdp.candidate_margins(s, c)
    reward, done, candidate = mdp.reward_and_candidate(s, action, s, c)
    values = {key: margin.item() for key, margin in margins.items()}
    print(
        f"square {flipped=} {z_mm=} {axis_mm=} {tilt_deg=} {failure=} "
        f"reward={reward.item():.9f} margins={values}"
    )
    assert geometry.square_threaded(margins).item() == threaded
    assert not done.item() and candidate.item() == int(failure is None)
    if failure:
        assert margins[failure].item() < 0
    if failure is None or (threaded and failure == "no_penetration"):
        assert reward.item() > 0.06

    pose = mdp._pose(s, c)
    hand = mdp._hand(s)
    cfg = task.CRITERIA
    defaults = geometry.square_success_margins(*pose) | geometry.square_contact_margins(*pose, hand)
    explicit = geometry.square_success_margins(
        *pose,
        lower_axial_tolerance=cfg.max_penetration,
        height_tolerance=cfg.seated_height_tolerance,
        max_tilt_degrees=cfg.max_tilt_degrees,
    )
    explicit.update(geometry.square_contact_margins(*pose, hand, max_penetration=cfg.max_penetration))
    torch.testing.assert_close(defaults, explicit, rtol=0, atol=0)
    assert torch.equal(mdp._landing(pose, None), native.seating_geometry(*pose, cfg))
    for key in ("thread_axis", "thread_hole", "supported", "released"):
        assert torch.equal(margins[key], defaults[key])


def test_reset_regions(square_env):
    env = square_env
    ids = torch.arange(env.num_envs)
    peg = torch.tensor(((0.6, 0.1, 0.05), (0.6, -0.1, 0.05)))
    quat = yaw_quaternion(torch.tensor((0.34, 0.93)))
    write_state(env, "peg", ids, peg, quat)
    for name, offset in (
        ("grasped_on_table", ((0.08, 0, -0.05), (0.08, 0, 0.015))),
        ("grasped_in_air", ((0.08, 0, 0.05), (0.08, 0, -0.05))),
        ("over_peg", ((0.001, 0, 0.06), (0.08, 0, 0.06))),
        ("over_peg", ((0.001, 0, 0.06), (0.001, 0, 0.0))),
        ("threaded", ((0, 0, -0.017), (0, 0, 0.06))),
        ("threaded", ((0, 0, -0.017), (0.08, 0, -0.017))),
        ("threaded", ((0, 0, -0.017), (0, 0, -0.011))),
    ):
        write_state(env, "nut", ids, peg + peg.new_tensor(offset), quat)
        env.sim.forward()
        mask = reset_region_ok(env, RESET_CATEGORIES[name], drift_limit=0.005)
        assert mask.tolist() == [True, False], name


def test_threaded_hold_and_bank_restore(tmp_path):
    """Replay one CPU expert endpoint without running the full pick and carry in every test."""
    with closing(make_env(task.TASK, num_envs=1, device="cpu")) as env:
        reset_episodes(env, [0])
        layout = snapshot(env, torch.arange(1))
        # Seed 0, Expert.vary(1.0), step 263 at entry to open. Restore zeros all velocities.
        threaded = layout | {
            "qpos": torch.tensor([[
                0.30121750, 0.79328185, -0.17327647, -1.48520851, 0.16081597, 0.87690032, 1.06370759,
                0.52981377, 0.00064029, 0.52697575, -0.52123886,
                0.52981383, 0.00064024, 0.52699316, -0.52113980,
                0.54402107, 0.16090375, 0.03663882, 0.87986583, -0.01698858, -0.03175231, -0.47385588,
            ]]),
            "gripper_goal": torch.tensor([[0.8]]),
            "gripper_target": torch.tensor([[0.8]]),
        }
        result = validate_detailed(env, threaded, "threaded")
        assert result["accepted"].item(), result
        meta = dict(controller="imp", physics_dt=env.physics_dt, policy_dt=env.step_dt)

    # Stand in for older rows with a distinct layout to catch a misindexed threaded reset.
    legacy = {name: layout for name in RESET_CATEGORIES if name != "threaded"}
    for states, expected in ((legacy, layout), (legacy | {"threaded": threaded}, threaded)):
        count = len(states)
        path = tmp_path / f"square_{count}.pt"
        torch.save(dict(task="square", categories=list(states), states=states, meta=meta), path)
        cfg = make_train_env_cfg("square", 1, bank=path, play=True, forced_category=count)
        with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
            env.reset()
            assert env.event_manager.get_term_cfg("reset_from_bank").func.num_categories == count + 1
            assert env.extras["reset_category"].item() == count
            assert torch.equal(env.sim.data.qpos[:], expected["qpos"])


def test_moving_collider_release(square_env):
    """Cross the 1 mm pad threshold and separately put only a finger mesh inside a nut box."""
    model = square_env.sim.mj_model
    data = mujoco.MjData(model)
    gripper = GripperKinematics(model)
    q = torch.tensor(names.HOME_POSE_DEG).deg2rad().expand(3, 7)
    hand = gripper(q, q.new_zeros(3, 8))
    arm = square_env.action_manager.get_term("arm")
    data.qpos[model.jnt_qposadr[arm.arm_ids.cpu().numpy()]] = q[0].numpy()
    mujoco.mj_forward(model, data)
    pad_ids = np.asarray(gripper.geom_ids)[list(gripper.pad_box_indices)]
    pad = pad_ids[0]
    bottom = (
        data.geom_xpos[pad, 2] - abs(data.geom_xmat[pad].reshape(3, 3)[2]) @ model.geom_size[pad]
    )
    handle = data.geom_xpos[pad].copy()
    handle[0] -= task.HANDLE_X
    handle[2] = bottom - native.NUT_HALF_HEIGHT
    positions = np.stack(
        (handle - (0, 0, 0.0009), handle - (0, 0, 0.0011), data.geom_xpos[gripper.geom_ids[0]])
    )
    nut_geoms = [model.geom(f"nut/nut_collision_{i}").id for i in range(len(native.NUT_BOXES))]
    free = model.jnt_qposadr[model.body_jntadr[model.body("nut/nut").id]]
    for i, pos in enumerate(positions):
        data.qpos[free : free + 3] = pos
        mujoco.mj_forward(model, data)
        if i < 2:
            gap = mujoco.mj_geomDistance(model, data, pad, nut_geoms[-1], 0.1, None)
            assert gap == pytest.approx((0.0009, 0.0011)[i], abs=1e-7)
        else:
            gaps = np.asarray(
                [
                    min(
                        mujoco.mj_geomDistance(model, data, gid, nut, 0.1, None)
                        for nut in nut_geoms
                    )
                    for gid in gripper.geom_ids
                ]
            )
            assert gaps.min() < 0 and gaps[list(gripper.pad_box_indices)].min() > 0.001
    pos = torch.from_numpy(positions).float()
    quat = pos.new_tensor((1, 0, 0, 0)).expand(3, -1)
    fixture = pos.new_tensor((0.6, 0.0, TABLE_Z + task.PEG_ROOT_Z)).expand(3, -1)
    released = geometry.square_contact_margins(pos, quat, fixture, quat, hand)["released"]
    assert (released > 0).tolist() == [False, True, False]
    torch.testing.assert_close(released[:2], pos.new_tensor((-0.0001, 0.0001)), rtol=0, atol=1e-6)


def test_held_carry_and_alignment_gradients(mdp):
    """The handle remains attractive until threading. A released nut over the peg keeps its carry credit."""
    s = _held_state(mdp, 2)
    raw = s.new_zeros(2, 7)
    raw[:, 6] = -2
    c = torch.stack(
        (
            _context(mdp, s[:1], (0.30, -0.10, 0.09))[0],
            _context(mdp, s[1:], (0.005, 0.0, 0.07))[0],
        )
    )
    state = s.detach().requires_grad_()
    holding, opening = mdp._grasp(state, mdp._pose(state, c))
    assert holding.eq(1).all()
    (slope,) = torch.autograd.grad(holding.sum(), state)
    # An opposing-pair closure decreases the pad gap and pulls the grasp into its band.
    close = slope.new_tensor((1, 0, 1, -1) * 2)
    assert (mdp.state.get(slope, "gripper_q") @ close > 0).all()
    opened = s.clone()
    mdp.state.get(opened, "gripper_q").zero_()
    assert mdp._grasp(opened, mdp._pose(opened, c))[0].eq(0).all()
    assert (opening < mdp.held_band[1]).all()

    # Move the fixture while holding the hand and nut fixed; this isolates the transport gradient.
    c.requires_grad_()
    reward = mdp._task_reward(s, raw, s, c)
    (grad,) = torch.autograd.grad(reward.sum(), c)
    assert grad.isfinite().all()
    assert grad[0, 0] > 0 and grad[0, 1] < 0 and grad[1, 0] > 0
    no_alignment_bonus = SquareMDP(mdp.gripper, mdp.context, carry_weight=0)
    difference = reward - no_alignment_bonus._task_reward(s, raw, s, c)
    expected = 0.05 * 0.2 * math.exp(-(0.005 / 0.03) ** 2)
    torch.testing.assert_close(difference[1], s.new_tensor(expected))
    before = mdp._task_reward(s, raw, s, c)
    after = mdp._task_reward(s, raw, opened, c)
    assert before[0] > after[0]  # releasing away from the peg loses carry credit
    torch.testing.assert_close(before[1], after[1])  # dropping over the peg keeps it

    # A threaded nut has no residual reaching or holding incentive at the same jaw opening.
    on_peg = _context(mdp, s, (0, 0, 0))
    away = s.clone()
    mdp.state.get(away, "arm_q")[:, 0] += 1.0
    assert mdp._grasp(away, mdp._pose(away, on_peg))[0].eq(0).all()
    torch.testing.assert_close(
        mdp._task_reward(s, raw, s, on_peg), mdp._task_reward(s, raw, away, on_peg)
    )


def test_terminal_actor_scale_and_saturated_action_cost(mdp):
    s = _held_state(mdp, 2)
    a = s.new_tensor(((2,) * 6 + (-4,), (-2,) * 6 + (4,))).requires_grad_()
    cost = mdp.action_bound_cost(a)
    (grad,) = torch.autograd.grad(cost.sum(), a)
    torch.testing.assert_close(cost, s.new_full((2,), 7 * 0.05 * 0.05))
    torch.testing.assert_close(grad, 2 * 0.05 * 0.05 * a.sign())

    count = s.new_full((2,), float(mdp.required_steps), requires_grad=True)
    mdp.state.get(s, "success_count").fill_(mdp.required_steps - 1)
    reward, done = mdp._reward_from_count(s, a, s, s.new_zeros(2), count)
    (success_grad,) = torch.autograd.grad(reward.sum(), count)
    # The reference binary's logistic derivative at threshold is 0.25 / 0.5.
    torch.testing.assert_close(success_grad, s.new_full((2,), 10 * 0.02 * 0.25 / 0.5))
    assert done.eq(1).all()


def _held_pose_rewards(mdp, heights_mm, *, axis_mm=0, yaw_deg=0, flipped=False):
    """Rotate the peg by minus the relative yaw so the real handle pinch stays fixed."""
    state = _held_state(mdp, len(heights_mm)).double()
    if flipped:
        flip = state.new_tensor([1, -1, -1]).diag()
        mdp.state.get(state, "object_rotation").copy_(matrix_to_six(flip))
    yaw = state.new_tensor(yaw_deg).expand(len(state)).deg2rad().requires_grad_()
    offsets = state.new_zeros(len(state), 3)
    offsets[:, 0] = state.new_tensor(axis_mm) / 1000
    offsets[:, 2] = state.new_tensor(heights_mm) / 1000
    peg = mdp.state.get(state, "object_position") - offsets
    c = torch.cat((peg, matrix_to_six(rotation_z(-yaw))), -1)
    action = state.new_zeros(len(state), 7)
    action[:, 6] = -1.5
    mdp.state.get(state, "previous_action").copy_(action)
    post = state.clone().requires_grad_()
    assert mdp._grasp(post, mdp._pose(post, c))[0].eq(1).all()
    reward, done = mdp.reward(state, action, post, c)
    assert not done.any()
    grad, dyaw = torch.autograd.grad(reward.sum(), (post, yaw))
    return reward.detach(), mdp.state.get(grad, "object_position")[:, 2], dyaw


def test_square_fourfold_yaw(mdp):
    angles = [0, 20, 45, 70, 90]
    reward, _, dyaw = _held_pose_rewards(mdp, [55] * len(angles), yaw_deg=angles)
    print(f"square yaw_deg={angles} reward={reward.tolist()} dR/dyaw={dyaw.tolist()}")
    flipped, _, flipped_dyaw = _held_pose_rewards(mdp, [55] * len(angles), yaw_deg=angles, flipped=True)
    torch.testing.assert_close(flipped, reward)
    torch.testing.assert_close(flipped_dyaw, dyaw)
    assert dyaw[1] < 0 < dyaw[3]
    torch.testing.assert_close(reward[0], reward[4])
    assert reward[[0, 4]].min() > reward[[1, 2, 3]].max()


def test_square_aligned_descent(mdp):
    heights = [65, 50, 40, 20, 0, -17]
    reward, dz, _ = _held_pose_rewards(mdp, heights)
    print(f"square z_mm={heights} reward={reward.tolist()} dR/dnut_z={dz.tolist()}")
    assert (reward.diff() > 0).all()
    assert (dz < 0).all()


def test_square_misaligned_lift(mdp):
    _, dz, _ = _held_pose_rewards(mdp, [30, 30], axis_mm=[50, 0], yaw_deg=[0, 25])
    print(f"square 50 mm offset / 25 deg yaw dR/dnut_z={dz.tolist()}")
    assert (dz > 0).all()


def test_square_hover_to_release_values(mdp):
    """Compare stationary rewards from the aligned clearance height through release."""
    from test_reward_gradients import check_placement_rewards

    closed = _held_state(mdp, 1).double()
    opened = closed.clone()
    mdp.state.get(opened, "gripper_q").zero_()
    hover, entry, seat = (_context(mdp, closed, (0, 0, z)) for z in (0.065, 0.019, -0.019))
    check_placement_rewards(mdp, closed, closed, opened, hover, entry, seat)


def test_threading_and_release_reward(mdp):
    from test_reward_gradients import check_placement_rewards, command_slopes

    from clab.algorithms.supermimic.config import SuperMimicConfig

    state = _held_state(mdp, 1).double()
    hover_c = _context(mdp, state, (0, 0, 0.065)).to(state)
    entry_c = _context(mdp, state, (0, 0, 0.019)).to(state)
    seat_c = _context(mdp, state, (0, 0, -0.019)).to(state)
    g = mdp.state.get
    post = state.clone().requires_grad_()
    opened = state.clone()
    g(opened, "gripper_q").zero_()
    action = state.new_zeros(1, 7)
    action[:, 6] = -0.5
    g(state, "previous_action").copy_(action)
    hover, _ = mdp.reward(state, action, state, hover_c)
    # Cross the gate on a pre-threading close command. The next tick owns the hold cost.
    pre = state.clone()
    g(pre, "object_position")[:, 2] += 0.004
    assert not geometry.square_threaded(geometry.square_success_margins(*mdp._pose(pre, entry_c))).any()
    assert geometry.square_threaded(geometry.square_success_margins(*mdp._pose(post, entry_c))).all()
    assert mdp._grasp(pre, mdp._pose(pre, entry_c))[0].item() == 1
    check_placement_rewards(mdp, pre, state, opened, entry_c, entry_c, entry_c)
    threaded, done = mdp.reward(pre, action, post, entry_c)
    assert not done.any()
    (gradient,) = torch.autograd.grad(threaded.sum(), post)
    vertical = g(gradient, "object_position")[0, 2].item()
    _, hold_slope = command_slopes(mdp, state, post.detach(), entry_c, (-0.5, 0.5))
    _, early_slope = command_slopes(mdp, state, state, _context(mdp, state, (0.1, 0, 0.065)).to(state), (-0.5, 0.5))
    release, _ = mdp.reward(state, -action, opened, seat_c)
    gain = (release - hover).item()
    value = hover.item() / (1 - SuperMimicConfig().gamma)
    assert threaded.item() >= hover.item() and vertical < 0 and gain >= 0.008 and 0 < value < 3.0
    assert early_slope.tolist() == pytest.approx([-0.0125] * 2)
    assert hold_slope.tolist() == pytest.approx([0.005] * 2)
    print(f"square hover={hover.item():.12g} entry={threaded.item():.12g} release={release.item():.12g} "
          f"gain={gain:.12g} dR/dnut_z={vertical:.12g} V_hover={value:.12g} "
          f"grip={early_slope[0].item():.12g}/{hold_slope[0].item():.12g}")
