"""Check MugHang native CPU poses, policy observations and imagined reward gradients.

Run `uv run pytest -q -s tests/test_mug_hang_rl.py` with CUDA hidden. Positions are
metres in iiwa_link_0 unless tree-local, rotations are wxyz, and holds count 20 Hz steps.
"""

from types import SimpleNamespace

import mujoco
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, quat_from_matrix

from clab.cell import names
from clab.cell.control import POLICY_DT, imp_action_cfg
from clab.cell.robot import robot_spec
from clab.cell.workspace import TABLE_Z
from clab.control.actions import arm_term
from clab.control.arm import rotation_from_vector, rotation_vector
from clab.env.task import REST_ANGULAR, REST_LINEAR, at_rest, rotation_z
from clab.expert import object_goal_tcp, top_down
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.kinematics import GripperKinematics, IiwaKinematics
from clab.rl.kuka_mdp import Fields, matrix_to_six
from clab.rl.task_geometry import distance_reward, grasp_angle
from clab.rl.tasks.mug_hang import geometry as geo
from clab.rl.tasks.mug_hang.binding import (
    CONTACT_SENSOR_MAXMATCH,
    RESET_CATEGORIES,
    TASK_BINDING,
)
from clab.rl.tasks.mug_hang.mdp import MugHangMDP
from clab.tasks import load_task
from clab.tasks.mug_hang import task as native


@torch.inference_mode()
def test_expert_geometry_actor_and_reset_phases():
    from test_kuka_mdp import _expert_action

    from clab.rl.adapter import KukaAdapter

    cfg = make_train_env_cfg("mug_hang", 2, play=True, episode_seeds=[3, 23])
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        # The default compiled scene overlays the mug hulls with the tree before randomization.
        model = env.sim.mj_model
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        contacts = (model.sensor_type == mujoco.mjtSensor.mjSENS_CONTACT) & (
            (model.sensor_intprm[:, 0] & 1) != 0
        )
        assert 0 < data.ncon <= cfg.sim.nconmax == native.TASK.nconmax
        assert 0 < data.nefc <= cfg.sim.njmax == native.TASK.njmax
        assert 0 < data.sensordata[model.sensor_adr[contacts]].max() <= CONTACT_SENSOR_MAXMATCH
        obs, _ = env.reset()
        expert = load_task("mug_hang").expert(env)
        phases = [phase.name for phase in expert.phases]
        assert tuple(RESET_CATEGORIES) == (
            "approach",
            "pre_grasp",
            "grasped_on_table",
            "grasped_in_air",
            "handle_threaded",
        )
        ends = [spec.phase for spec in RESET_CATEGORIES.values()]
        assert ends == ["pick_approach", "pick_descend", "close", "pick_lift", "thread"]
        assert [phases[phases.index(end) + 1] for end in ends] == [
            "pick_descend",
            "close",
            "pick_lift",
            "carry",
            "seat",
        ]

        adapter, arm = KukaAdapter(env), arm_term(env)
        assert isinstance(adapter.mdp, MugHangMDP)
        history = obs["actor"]
        assert history.shape == (2, 270)
        obj, fixture = (env.scene[name].data for name in ("mug", "tree"))
        errors = {}
        for step in range(14):  # Leave the initial settle and enter the expert's first arm motion.
            if step:
                action = _expert_action(expert, arm)
                obs, *_ = env.step(action)
            s, c = adapter.read()
            if step:
                history = adapter.mdp.advance_obs(history, s, action, c)
            frame = adapter.mdp.observe(s, c)
            assert frame.shape == (2, 54)
            torch.testing.assert_close(adapter.read(obs), (s, c), atol=0, rtol=0)
            ctx = expert.ctx
            ctx.update()
            pose = (
                obj.root_link_pos_w,
                obj.root_link_quat_w,
                fixture.root_link_pos_w,
                fixture.root_link_quat_w,
            )
            p, r = geo.mug_grasp_pose(pose[0], pose[1], pose[3])
            ref_p, yaw = native.grasp(ctx)
            goal, rotation = geo.mug_goal(*pose[2:])
            tcp_goal = object_goal_tcp(ctx, "mug", goal, rotation)
            ref_goal = native.hang_target(native.HANG_X, drop=native.SEAT_DROP)(ctx)
            radial, projection, alignment = native.handle_geometry(obj, fixture)
            relative = quat_apply_inverse(pose[3], pose[0] - pose[2])
            margins = geo.mug_placement_margins(*pose)
            midpoint = (s.new_tensor(native.BRANCH_INNER) + s.new_tensor(native.BRANCH_OUTER)) / 2
            anchor = pose[0] + matrix_from_quat(pose[1]) @ s.new_tensor(native.HANDLE_ANCHOR)
            extra = midpoint - quat_apply_inverse(pose[3], anchor - pose[2])
            measured = {
                "grasp_xyz": (p, ref_p),
                "grasp_rot": (r, top_down(yaw)),
                "goal_xyz": (tcp_goal[0], ref_goal[0]),
                "goal_rot": (tcp_goal[1], ref_goal[1]),
                "root_x": (margins["x"], native.ROOT_BOX[0] - relative[:, 0].abs()),
                "root_y": (margins["y"], native.ROOT_BOX[1] - relative[:, 1].abs()),
                "height": (margins["height"], pose[0][:, 2] - (TABLE_Z + native.MIN_HEIGHT)),
                "radial": (margins["radial"], native.HANDLE_RADIAL - radial),
                "projection": (margins["inner"], projection + native.PROJECTION_MARGIN),
                "outer": (
                    margins["outer"],
                    native.BRANCH_LENGTH + native.PROJECTION_MARGIN - projection,
                ),
                "alignment": (margins["alignment"], alignment - native.MIN_ALIGNMENT),
                "handle_vector": (obs["actor"][:, -3:], extra),
                "actor_frame": (frame, obs["actor"][:, -54:]),
                "actor_history": (history, obs["actor"]),
            }
            measure = env._kuka_measurements
            reached, transported = measure.manipulation(env)
            tcp, wrist = measure.measured_tcp(env)
            distance = (tcp - ref_p).norm(dim=-1) + 0.05 * grasp_angle(wrist, top_down(yaw))
            assert not env.scene["left_grasp"].data.found.any()
            assert not geo.mug_landed(*pose).any()
            measured["native_reaching"] = (reached, distance_reward(distance))
            measured["native_transport"] = (transported, torch.zeros_like(transported))
            for key, (actual, reference) in measured.items():
                error = float((actual - reference).abs().max())
                errors[key] = max(error, errors.get(key, 0.0))
                torch.testing.assert_close(actual, reference, atol=1e-5, rtol=0)
        assert expert.phase_name(0) == "pick_approach"
        print("CPU expert max absolute errors", errors)
    finally:
        env.close()


def test_native_placement_and_jaw_symmetries():
    # Around each finite-segment end, off the branch, low, tilted, outside the root box.
    local = torch.tensor(
        [
            [0.060, -0.030, 0.055],
            [0.012, -0.030, 0.055],
            [0.006, -0.030, 0.055],
            [0.108, -0.030, 0.055],
            [0.060, -0.055, 0.055],
            [0.060, -0.030, 0.005],
            [0.060, -0.030, 0.055],
            [0.060, -0.030, 0.055],
        ]
    )
    n = len(local)
    tree = torch.tensor([0.44, -0.13, TABLE_Z + 0.095]).expand(n, 3)
    basis = rotation_z(torch.linspace(-3.05, 3.05, n))
    pos = tree + (basis @ local.unsqueeze(-1)).squeeze(-1)
    turn = torch.zeros(n, 3)
    turn[-2:, 2] = torch.tensor([1.15, 0.15])
    rotation = basis @ rotation_from_vector(turn)
    pose = (pos, quat_from_matrix(rotation), tree, quat_from_matrix(basis))
    zero = torch.zeros_like(pos)
    mug = SimpleNamespace(
        root_link_pos_w=pos,
        root_link_quat_w=pose[1],
        root_link_lin_vel_w=zero,
        root_link_ang_vel_w=zero,
    )
    fixture = SimpleNamespace(root_link_pos_w=tree, root_link_quat_w=pose[3])
    env = SimpleNamespace(
        scene={
            "mug": SimpleNamespace(data=mug),
            "tree": SimpleNamespace(data=fixture),
            "robot_mug": SimpleNamespace(data=SimpleNamespace(found=torch.zeros(n, 1))),
            "mug_on_tree": SimpleNamespace(data=SimpleNamespace(found=torch.ones(n, 1))),
        }
    )
    actual = geo.mug_landed(*pose).bool()
    assert actual.tolist() == [True, True, False, False, False, False, False, True]
    assert torch.equal(actual, native.success(env))
    assert torch.equal(MugHangMDP._landing(pose, None), actual.to(pos))
    speed = torch.tensor([1.0, 1.01, 0.99, 0.0, 1.01, 1.0, 0.0, 0.0])
    mug.root_link_lin_vel_w = torch.stack((speed * REST_LINEAR, zero[:, 0], zero[:, 0]), -1)
    mug.root_link_ang_vel_w = torch.stack(
        (zero[:, 0], speed.flip(0) * REST_ANGULAR, zero[:, 0]), -1
    )
    margins = geo.mug_success_margins(*pose, mug.root_link_lin_vel_w, mug.root_link_ang_vel_w)
    assert torch.equal((margins["linear_slow"] >= 0) & (margins["angular_slow"] >= 0), at_rest(mug))
    for got, want in zip(
        geo.handle_geometry(*pose), native.handle_geometry(mug, fixture), strict=True
    ):
        torch.testing.assert_close(got, want, atol=1e-5, rtol=0)
    ctx = SimpleNamespace(pose={"tree": (tree, basis), "mug": (pos, rotation)}.__getitem__)
    _, yaw = native.grasp(ctx)
    _, grip = geo.mug_grasp_pose(pose[0], pose[1], pose[3])
    torch.testing.assert_close(grip, top_down(yaw), atol=1e-5, rtol=0)
    swapped = grip @ torch.diag(pos.new_tensor((-1, -1, 1)))
    torch.testing.assert_close(grasp_angle(swapped, grip), torch.zeros(n), atol=1e-5, rtol=0)


@pytest.fixture(scope="module")
def mdp():
    gripper = GripperKinematics(robot_spec().compile(), prefix="")
    return MugHangMDP(
        gripper,
        Fields(TASK_BINDING.context_fields),
        action_cfg=imp_action_cfg(input_mode="relative", dtype=torch.float32),
    )


def held_states(mdp, rows=1):
    """Put the expert's upright wall pinch between the physical jaws at home."""
    s, c = torch.zeros(rows, mdp.state_dim), torch.zeros(rows, mdp.context_dim)
    g, h = mdp.state.get, mdp.context.get
    g(s, "arm_q").copy_(s.new_tensor(names.HOME_POSE_DEG).deg2rad())
    g(s, "q_des").copy_(g(s, "arm_q"))
    tcp, rotation = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    g(s, "setpoint_position").copy_(tcp)
    g(s, "setpoint_rotation").copy_(matrix_to_six(rotation))
    g(s, "gripper_q").copy_(s.new_tensor((0.76, 0.0, 0.76, -0.76) * 2))
    pads = mdp._pads(mdp._hand(s))[0]
    g(s, "object_position").copy_(pads.mean(1) - s.new_tensor(native.GRASP))
    g(s, "object_rotation").copy_(matrix_to_six(torch.eye(3)))
    h(c, "fixture_rotation").copy_(matrix_to_six(torch.eye(3)))
    h(c, "fixture_position").copy_(g(s, "object_position") + s.new_tensor((0.30, -0.03, 0.03)))
    return s, c


def seat_tree(mdp, s, c, drop=0.014):
    root_offset = s.new_tensor(
        (native.HANG_X, -native.HOLE[1], native.BRANCH_Z - drop - native.HOLE[2])
    )
    mdp.context.get(c, "fixture_position").copy_(mdp.state.get(s, "object_position") - root_offset)


def test_raw_gripper_decision_and_grasp_gates(mdp):
    s, c = held_states(mdp, 4)
    grip = mdp.state.get(s, "gripper_q")
    holding, _ = mdp._grasp(s, mdp._pose(s, c))
    assert holding.tolist() == [1] * 4
    open_step = torch.zeros((), requires_grad=True)
    loosening = s.clone()
    mdp.state.get(loosening, "gripper_q").copy_(grip - open_step * s.new_tensor((1, 0, 1, -1) * 2))
    retained, width = mdp._grasp(loosening, mdp._pose(loosening, c))
    (d_width,) = torch.autograd.grad(width.sum(), open_step, retain_graph=True)
    (d_grasp,) = torch.autograd.grad(retained.sum(), open_step)
    assert torch.isfinite(d_grasp) and d_width > 0 and d_grasp < 0
    a = torch.zeros(4, 7)
    a[:, 6] = torch.tensor([-1.5, -0.5, 0.5, 2.5]) * mdp.gripper_margin
    a.requires_grad_()
    reward = mdp._task_reward(s, a, s, c)
    grad = torch.autograd.grad(reward.sum(), a)[0]
    assert grad.isfinite().all()
    assert grad[0, 6] == 0
    assert (grad[1:, 6] < 0).all()
    torch.testing.assert_close(grad[1:, 6], grad[1, 6].expand(3))
    torch.testing.assert_close(
        reward[:2] - reward[2:], torch.full((2,), POLICY_DT * mdp.early_release_penalty)
    )

    # With an open command at a fixed distance, opening the empty hand quadruples reaching.
    mdp.state.get(s, "object_position")[:, 0] += 0.15
    empty = mdp._task_reward(s, a, s, c)
    grip.zero_()
    approach = mdp._task_reward(s, a, s, c)
    assert (empty[2:] > 0).all()
    torch.testing.assert_close(approach, empty + 3 * empty[2])


def test_bilateral_pads_require_mug_material():
    # Opposing pads pinch the wall or the handle beam. The hole is empty, and
    # a pair hovering on either side of the wall touches neither face.
    point = torch.tensor([native.GRASP, (0, 0.046, 0), native.HOLE, native.GRASP])
    axis = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    arm = axis * torch.tensor([[0.004], [0.006], [0.006], [0.020]])
    centres = torch.stack((point - arm, point - arm, point + arm, point + arm), 1)
    pads = (centres, torch.eye(3).expand(4, 4, 3, 3), torch.full((4, 3), 0.003))
    quat = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(4, -1)
    assert geo.mug_pad_grasp(pads, torch.zeros_like(point), quat).tolist() == [1.0, 1.0, 0.0, 0.0]


def test_carry_gradient_when_handle_faces_away(mdp, monkeypatch):
    s, c = held_states(mdp)
    # A pi turn of the tree reverses its branch direction. The carry bonus must
    # still pull the held handle toward the branch midpoint over this long reach.
    mdp.context.get(c, "fixture_rotation").copy_(
        matrix_to_six(rotation_z(s.new_tensor([torch.pi])))
    )
    c.requires_grad_()
    a = s.new_zeros((1, 7))
    with_bonus = mdp._task_reward(s, a, s, c)
    weight = mdp.carry_weight
    monkeypatch.setattr(mdp, "carry_weight", 0.0)
    bonus = with_bonus - mdp._task_reward(s, a, s, c)
    vector = geo.handle_to_hang_target(*mdp._pose(s, c))
    expected = 0.05 * weight * torch.exp(-vector.norm(dim=-1))
    torch.testing.assert_close(bonus, expected)
    (grad,) = torch.autograd.grad(bonus.sum(), c, retain_graph=True)
    (reference,) = torch.autograd.grad(expected.sum(), c)
    assert mdp.context.get(grad, "fixture_position").norm() > 0
    torch.testing.assert_close(grad, reference, atol=1e-6, rtol=0)


def test_release_and_contact_success_hold(mdp):
    s, c = held_states(mdp, 4)
    seat_tree(mdp, s, c, drop=native.SEAT_DROP)
    assert (mdp.candidate_margins(s, c)["supported"] < 0).all()
    seat_tree(mdp, s, c)
    g = mdp.state.get
    a = torch.zeros(4, 7)
    held = mdp._task_reward(s, a, s, c)
    opened = s.clone()
    g(opened, "gripper_q").zero_()
    assert (mdp._task_reward(s, a, opened, c) >= held + 0.05 * mdp.release_weight - 1e-5).all()
    assert mdp._candidate(s, c).eq(0).all()
    # Retreat the hand, leaving the mug on the branch and all other fields unchanged.
    g(opened, "arm_q")[:, 0] += 0.7
    assert mdp._candidate(opened, c).eq(1).all()
    g(s, "success_count")[:, 0] = torch.tensor([0, 8, 9, 10])
    rewards, done, _ = mdp.reward_and_candidate(s, a, opened, c)
    torch.testing.assert_close(rewards - rewards[0], torch.tensor([0.0, 0.0, 10.0, 0.0]))
    assert done.tolist() == [0.0, 0.0, 1.0, 1.0]
    # At the tenth candidate the straight-through hold sees the full bonus forward.
    # Through the velocity gate only, its gradient is 10 * 0.02 * sigmoid'(0) / 0.5 * 10.
    near_rest = opened[2:3].clone()
    g(near_rest, "object_velocity")[0, 0] = mdp.rest_linear - 0.001
    near_rest.requires_grad_()
    r, _, candidate = mdp.reward_and_candidate(s[2:3], a[2:3], near_rest, c[2:3])
    dr = torch.autograd.grad(r.sum(), near_rest, retain_graph=True)[0]
    dc = torch.autograd.grad(candidate.sum(), near_rest)[0]
    dv = mdp.state.slices["object_velocity"].start
    assert dc[0, dv] < 0
    torch.testing.assert_close(dr[0, dv], (10 * 0.02 * 0.25 / 0.5 * 10) * dc[0, dv])
    g(opened, "object_velocity")[1, 0] = mdp.rest_linear + 0.001
    g(opened, "object_velocity")[2, 4] = mdp.rest_angular + 0.001
    g(opened, "object_position")[3, 2] += 0.08
    assert mdp._candidate(opened, c).tolist() == [1.0, 0.0, 0.0, 0.0]


def test_imagination_arm_and_opening_gradients(mdp):
    """Drive a one-step test plant with the actual actor commands; isolate its known motion directions."""
    s, c = held_states(mdp, 3)
    g = mdp.state.get
    # An open reach, a held carry toward +x, and a held mug threaded on a branch.
    g(s, "gripper_q")[0].zero_()
    g(s, "arm_q")[0, 4:] += s.new_tensor((0.10, -0.18, 0.09))
    g(s, "q_des").copy_(g(s, "arm_q"))
    frames = IiwaKinematics.frames(g(s, "arm_q"))
    tcp, wrist = IiwaKinematics.tcp_from_frames(frames)
    g(s, "setpoint_position").copy_(tcp)
    g(s, "setpoint_rotation").copy_(matrix_to_six(wrist))
    goal_rotation = rotation_z(s.new_tensor([0.25]))
    g(s, "object_rotation")[0] = matrix_to_six(goal_rotation)[0]
    displacement = s.new_tensor((0.08, -0.04, -0.025))
    g(s, "object_position")[0] = (
        tcp[0] + displacement - goal_rotation[0] @ s.new_tensor(native.GRASP)
    )
    seat_tree(mdp, s[2:], c[2:])
    g(s, "gripper_target").fill_(0.76)
    a = torch.zeros(3, 7, requires_grad=True)
    features, command, tendon = mdp.command_inputs(s, a, c)
    motion = mdp.input.get(features, "relative_delta")
    # Resolve the six Cartesian command axes through the iiwa's geometric Jacobian.
    linear = torch.linalg.cross(frames.axis, tcp[:, None] - frames.origin)
    jacobian = torch.cat((linear, frames.axis), -1).mT
    joint_step = (torch.linalg.pinv(jacobian) @ motion.unsqueeze(-1)).squeeze(-1)
    delta = torch.zeros(3, mdp.delta_dim)
    mdp.delta.get(delta, "arm_q").copy_(joint_step)
    mdp.delta.get(delta, "q_des").copy_(joint_step)
    # The carried mug follows the hand in translation. In the release row, let the
    # actuator predict a small response instead of jumping immediately to full stroke.
    mdp.delta.get(delta, "object_position")[1] = motion[1, :3]
    mdp.delta.get(delta, "gripper_q")[2] = (
        0.10 * (tendon[2] - g(s, "gripper_target")[2]) * a.new_tensor((1, 0, 1, -1) * 2)
    )
    history = mdp.observe(s, c).repeat(1, 5)
    post, reward, done, obs = mdp.imagine_endpoint(s, a, c, history, delta, command, tendon)
    assert torch.equal(done, torch.zeros_like(done))
    torch.testing.assert_close(obs, mdp.advance_obs(history, post, a, c))
    grad = torch.autograd.grad(reward.sum(), a)[0]
    assert grad.isfinite().all()
    turn = rotation_vector(top_down(s.new_tensor([0.25])) @ wrist[:1].mT)[0]
    assert (grad[0, :6] * torch.cat((displacement + s.new_tensor((0, 0, 0.08)), turn)) > 0).all()
    assert grad[1, 0] > 0 and grad[1, 6] < 0  # Carry toward +x and retain the pinch.
    assert grad[2, 6] > 0  # Open on the branch.
    print(
        "One-step action gradients (reach x, carry x/grip, seated grip)",
        grad[0, 0].item(),
        grad[1, 0].item(),
        grad[1, 6].item(),
        grad[2, 6].item(),
    )

    away = torch.tensor([[2.0, -2.0, 2.0, -2.0, 2.0, -2.0, -4.0]], requires_grad=True)
    descent = torch.autograd.grad(-mdp.action_bound_cost(away).sum(), away)[0]
    assert (descent * away < 0).all()


def test_one_finger_blocks_release_at_one_millimetre(mdp):
    from clab.rl.task_geometry import part_boxes

    centre, half, rotation = part_boxes("mug_hang", "mug")
    # A wide horizontal contact box covers the topmost corner of every compiled mug box.
    top = (centre[:, 2] + (rotation[:, 2].abs() * half).sum(-1)).amax()
    s, c = held_states(mdp, 2)
    pose = mdp._pose(s, c)
    boxes, axes, sizes = mdp._hand(s).collision_boxes()
    nonpad = next(i for i in range(len(sizes)) if i not in mdp.gripper.pad_box_indices)
    boxes = (pose[0][:, None] + torch.tensor((0.0, 0.0, 0.50))).expand_as(boxes).clone()
    axes = torch.eye(3).expand_as(axes)
    sizes = sizes.clone()
    sizes[nonpad] = torch.tensor((0.15, 0.15, 0.003))
    boxes[:, nonpad, 2] = pose[0][:, 2] + top + sizes[nonpad, 2] + torch.tensor([0.0009, 0.0011])
    margin = geo.mug_contact_margins(*pose, (boxes, axes, sizes))["released"]
    torch.testing.assert_close(margin, torch.tensor([-0.0001, 0.0001]), atol=1e-6, rtol=0)


def test_hanging_and_release_reward(mdp):
    from test_reward_gradients import check_placement_rewards, command_slopes

    from clab.algorithms.supermimic.config import SuperMimicConfig

    state, c = held_states(mdp)
    state, c = state.double(), c.double()
    seat_tree(mdp, state, c, drop=native.SEAT_DROP)
    hover_c = c.clone()
    mdp.context.get(hover_c, "fixture_position")[:, 0] -= 0.026
    g = mdp.state.get
    for context, expected in ((hover_c, 0), (c, 1)):
        pose = mdp._pose(state, context)
        placed = mdp._landing(pose, mdp._goal(pose)[0])
        assert placed.item() == expected
        assert torch.equal(placed.bool(), geo.mug_landed(*pose))
    poses = tuple(torch.cat((a, b)) for a, b in zip(mdp._pose(state, hover_c), mdp._pose(state, c), strict=True))
    pos = poses[0].detach().requires_grad_()
    placed = mdp._landing((pos, *poses[1:]), None)
    (gradient,) = torch.autograd.grad(placed.sum(), pos)
    assert (gradient[:, 0] < 0).all()

    action = state.new_zeros(1, 7)
    action[:, 6] = -0.5
    g(state, "previous_action").copy_(action)
    hover, _ = mdp.reward(state, action, state, hover_c)
    pre = state.clone()
    g(pre, "object_position")[:, 0] += 0.026
    hung, _ = mdp.reward(pre, action, state, c)
    opened = state.clone()
    g(opened, "gripper_q").zero_()
    check_placement_rewards(mdp, state, state, opened, hover_c, c, c)
    release, _ = mdp.reward(state, -action, opened, c)
    _, early_slope = command_slopes(mdp, state, state, hover_c, (-0.5, 0.5))
    _, hold_slope = command_slopes(mdp, state, state, c, (-0.5, 0.5))
    gain = (release - hover).item()
    value = hover.item() / (1 - SuperMimicConfig().gamma)
    assert hung.item() >= hover.item() and gain >= 0.008 and 0 < value <= 4.5
    assert early_slope.tolist() == pytest.approx([-0.0125] * 2)
    assert hold_slope.tolist() == pytest.approx([0.005] * 2)
    print(f"mug_hang hover={hover.item():.12g} entry={hung.item():.12g} release={release.item():.12g} "
          f"gain={gain:.12g} V_hover={value:.12g} grip={early_slope[0].item():.12g}/{hold_slope[0].item():.12g}")
