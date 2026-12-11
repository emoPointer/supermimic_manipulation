"""Check imagined gripper decisions and arm recovery with physical KUKA pad geometry.

Run `uv run pytest -q tests/test_reward_gradients.py` on CPU. Distances and pad
openings are metres in iiwa_link_0, and command slopes are reward per raw action unit.
"""

import pytest
import torch

from clab.algorithms.supermimic.config import SuperMimicConfig
from clab.cell.control import POLICY_DT
from clab.cell.names import HOME_POSE_DEG
from clab.cell.robot import robot_spec
from clab.env.task import rotation_z
from clab.rl.articulated_mdp import ArticulatedMDP
from clab.rl.kinematics import GripperKinematics, IiwaKinematics
from clab.rl.kuka_mdp import Fields, matrix_to_six
from clab.rl.task_geometry import imagined_grasp_angle
from clab.rl.tasks import TASK_BINDINGS
from clab.rl.tasks.box_in_bin.mdp import BoxInBinMDP


@pytest.fixture(scope="module")
def gripper():
    return GripperKinematics(robot_spec().compile(), prefix="")


def grasp_position(mdp, s, c):
    if isinstance(mdp, ArticulatedMDP):
        return mdp.grasp_pose(*mdp._fixture(s, c))[0]
    if isinstance(mdp, BoxInBinMDP):
        return mdp._grasp_pose(s)[0]
    return mdp._grasp_target(mdp._pose(s, c))[0]


def grasped_body_position(mdp, s, c):
    if isinstance(mdp, ArticulatedMDP):
        return mdp.context.get(c, "fixture_position")
    return mdp.state.get(s, "object_position")


# Driver coordinates for pinching the box, fruit, rim, knob, pull bar and mug wall.
_PINCH = {
    "box_in_bin": 0.405,
    "banana": 0.405,
    "shelf_place": 0.70,
    "knob_turn": 0.29,
    "door_open": 0.67,
    "mug_hang": 0.76,
}


@pytest.fixture(params=_PINCH)
def pinch(request, gripper):
    task = request.param
    binding = TASK_BINDINGS[task]
    mdp = binding.mdp(gripper, Fields(binding.context_fields))
    s, c = torch.zeros(1, mdp.state_dim), torch.zeros(1, mdp.context_dim)
    g, h = mdp.state.get, mdp.context.get
    g(s, "arm_q").copy_(s.new_tensor(HOME_POSE_DEG).deg2rad())
    g(s, "q_des").copy_(g(s, "arm_q"))
    g(s, "gripper_q").copy_(_PINCH[task] * s.new_tensor((1, 0, 1, -1) * 2))
    identity = matrix_to_six(torch.eye(3))
    h(c, "fixture_rotation").copy_(identity)
    if not isinstance(mdp, ArticulatedMDP):
        g(s, "object_rotation").copy_(identity)
        h(c, "fixture_position").copy_(s.new_tensor((0.40, -0.35, 0.05)))
    tcp, _ = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    body = grasped_body_position(mdp, s, c)
    body.copy_(tcp)
    # The bowl's expert rim point changes azimuth as its centre moves.
    for _ in range(8):
        body.add_(tcp - grasp_position(mdp, s, c))
    torch.testing.assert_close(grasp_position(mdp, s, c), tcp, atol=1e-6, rtol=0)
    return mdp, s, c


def command_slopes(mdp, pre, post, c, commands):
    """Return full reward and the direct command gradient with shared action costs removed."""
    rows = len(commands)
    pre, post, c = (v.repeat(rows, 1) for v in (pre, post, c))
    a = torch.zeros(rows, 7)
    a[:, 6] = a.new_tensor(commands)
    mdp.state.get(pre, "previous_action").copy_(a)  # zero action-rate cost at this sample
    a.requires_grad_()
    reward, done = mdp.reward(pre, a, post, c)
    assert not done.any()
    (grad,) = torch.autograd.grad(reward.sum(), a)
    return reward.detach(), grad[:, 6] + 2e-4 * POLICY_DT * a[:, 6].detach()


def test_hold_before_placement(pinch):
    mdp, s, c = pinch
    reward, slope = command_slopes(mdp, s, s, c, (-0.5, 0.5))
    assert slope.tolist() == pytest.approx([-0.05, -0.05])
    assert (reward[0] - reward[1]).item() == pytest.approx(0.10)
    v_hover = reward[0].item() / (1 - SuperMimicConfig().gamma)
    if mdp.task == "box_in_bin":
        print(f"box_in_bin stationary pinch V_hover={v_hover:.12g}")
    assert 0 < v_hover < 10


@pytest.mark.parametrize("slipped", [False, True], ids=["held", "slipped"])
def test_placed_command_opens(pinch, slipped):
    mdp, s, c = pinch
    if isinstance(mdp, ArticulatedMDP):
        mdp.state.get(s, "hinge_q").fill_(torch.pi if mdp.task == "knob_turn" else torch.pi / 4)
        if mdp.task == "door_open":
            # Keep the placed pull bar aligned with the same physical pinch.
            rotation = rotation_z(mdp.state.get(s, "hinge_q")[:, 0])
            mdp.context.get(c, "fixture_rotation").copy_(matrix_to_six(rotation))
            tcp, _ = IiwaKinematics.tcp_pose(mdp.state.get(s, "arm_q"))
            grasped_body_position(mdp, s, c).add_(tcp - grasp_position(mdp, s, c))
    else:
        obj, fixture = mdp.state.get(s, "object_position"), mdp.context.get(c, "fixture_position")
        if isinstance(mdp, BoxInBinMDP):
            fixture.copy_(obj - s.new_tensor((0, 0, 0.060)))
        else:
            fixture.add_(obj - mdp._goal(mdp._pose(s, c))[0])
    # The predicted endpoint loses placement. The command must still pay its PRE cost.
    if slipped:
        mdp.state.get(s, "gripper_q").zero_()
    post = s.clone()
    if isinstance(mdp, ArticulatedMDP):
        mdp.state.get(post, "hinge_q").zero_()
    else:
        mdp.state.get(post, "object_position")[:, 2] += 0.15
    _, slope = command_slopes(mdp, s, post, c, (-1.2, -0.5, 1.0, 1.2))
    assert slope.tolist() == pytest.approx([0.05, 0.05, 0.0, 0.0], abs=1e-8)


def test_closed_empty_hand_recovers_on_approach(pinch):
    mdp, s, c = pinch
    # With a fully squeezed empty hand the pad faces meet.
    mdp.state.get(s, "gripper_q").copy_(s.new_tensor((0.8, 0, 0.8, -0.81) * 2))
    q = mdp.state.get(s, "arm_q")
    hand = mdp.gripper(q, mdp.state.get(s, "gripper_q"))
    assert mdp.gripper.opening(hand).item() == 0
    grasped_body_position(mdp, s, c)[:, 2] += 0.25
    _, slope = command_slopes(mdp, s, s, c, (-1.2,))
    assert slope.item() == pytest.approx(0.005)

    # Move the TCP toward the grasp along +z while keeping its rotation fixed.
    # Measure reaching independently of shared workspace and joint-load costs.
    frames = IiwaKinematics.frames(q)
    tcp, _ = IiwaKinematics.tcp_from_frames(frames)
    axes = torch.linalg.cross(frames.axis, tcp[:, None] - frames.origin)
    jacobian = torch.cat((axes, frames.axis), -1).mT
    dz = torch.zeros((), requires_grad=True)
    post = s.clone()
    mdp.state.get(post, "arm_q").copy_(q + dz * torch.linalg.pinv(jacobian)[:, :, 2])
    a = s.new_tensor([[0, 0, 0, 0, 0, 0, -1.2]])
    (toward_grasp,) = torch.autograd.grad(mdp._task_reward(s, a, post, c).sum(), dz)
    assert toward_grasp > 1e-4


def test_pre_grasp_is_free_to_close(pinch):
    mdp, s, c = pinch
    grasped_body_position(mdp, s, c)[:, 2] += 0.002
    mdp.state.get(s, "gripper_q").zero_()
    reward, slope = command_slopes(mdp, s, s, c, (-0.5, 0.5))
    torch.testing.assert_close(reward[0], reward[1], atol=0, rtol=0)
    assert slope.tolist() == pytest.approx([0.0, 0.0], abs=1e-8)


@pytest.mark.parametrize(("dx", "dz", "angle_deg", "z_sign"), [
    (0.15, 0.0, 0.0, 1),
    (0.0, 0.08, 0.0, -1),
    (0.20, 0.0, 50.0, 0),
], ids=["lift-before-traverse", "descend-when-aligned", "turn-from-afar"])
def test_box_reaching_gradients(gripper, dx, dz, angle_deg, z_sign):
    binding = TASK_BINDINGS["box_in_bin"]
    mdp = binding.mdp(gripper, Fields(binding.context_fields))
    s = torch.zeros(1, mdp.state_dim, dtype=torch.float64)
    c = torch.zeros(1, mdp.context_dim, dtype=s.dtype)
    mdp.state.get(s, "arm_q").copy_(s.new_tensor(HOME_POSE_DEG).deg2rad())
    mdp.state.get(s, "object_position").copy_(s.new_tensor((0.5, 0.0, 0.0505)))
    mdp.state.get(s, "object_rotation").copy_(matrix_to_six(torch.eye(3, dtype=s.dtype)))
    mdp.context.get(c, "fixture_position").copy_(s.new_tensor((0.5, 0.3, 0.0)))
    mdp.context.get(c, "fixture_rotation").copy_(matrix_to_six(torch.eye(3, dtype=s.dtype)))
    grasp, grasp_R = mdp._grasp_pose(s)
    z = s.new_tensor(dz, requires_grad=True)
    angle = s.new_tensor([angle_deg]).deg2rad().requires_grad_()
    tcp = grasp + torch.stack((z.new_tensor(dx), z.new_zeros(()), z))
    tcp_R = rotation_z(angle) @ grasp_R
    action = s.new_tensor([[0, 0, 0, 0, 0, 0, 1]])
    reward = mdp._reward_at_pose(s, action, s, c, (tcp, tcp_R), mdp._geometry(s), mdp._placed(s, c))
    d_z, d_angle = torch.autograd.grad(reward.sum(), (z, angle))
    print(f"dx={dx} dz={dz} angle_deg={angle_deg} dR_dz={d_z.item():.12g} "
          f"dR_dangle={d_angle.item():.12g}")
    if z_sign:
        assert z_sign * d_z > 0
    else:
        # The full rotational action is 0.1 rad. Compare with the shared
        # action and action-rate gradients for half a unit of correction from zero.
        assert -0.1 * d_angle > 2 * 0.5 * POLICY_DT * (1e-4 + 1e-3)


@pytest.mark.parametrize("pinch", ["box_in_bin"], indirect=True)
def test_box_reward_guides_placement_and_release(pinch):
    mdp, s, c = pinch
    s, c = s.double(), c.double()
    obj = mdp.state.get(s, "object_position")
    mdp.context.get(c, "fixture_position").copy_(obj - s.new_tensor((0, 0, 0.075)))
    post = s.repeat(3, 1)
    mdp.state.get(post, "object_position")[:, 2] += s.new_tensor((0.002, -0.002, -0.002))
    mdp.state.get(post, "gripper_q")[2].zero_()
    post.requires_grad_()
    assert mdp._placed(post, c).tolist() == [0, 1, 1]
    held, opening = mdp._grasp(post)
    assert held.tolist() == [1, 1, 0]
    assert mdp._release_progress(opening).tolist() == [0, 0, 1]

    # Use a common open pre-state above the bin so the open command is unpenalized.
    pre = post[:1].detach().repeat(3, 1)
    mdp.state.get(pre, "gripper_q").zero_()
    reward = mdp._task_reward(pre, s.new_zeros(3, 7), post, c)
    hover, placed, released = reward.unbind()
    (grad,) = torch.autograd.grad(reward.sum(), post)
    vertical = mdp.state.get(grad, "object_position")[:2, 2]
    gain = (released - hover).item()
    print(f"box placement rewards={reward.tolist()} dR_dz={vertical.tolist()} release_gain={gain:.16g}")
    assert placed >= hover
    assert vertical.lt(0).all()
    assert gain >= 0.008


@pytest.mark.parametrize("pinch", ["box_in_bin"], indirect=True)
def test_box_grasp_distinguishes_an_edge_pinch_from_a_top_touch(pinch):
    mdp, state, _ = pinch
    centred, high, top, empty, open_hand = state.repeat(5, 1).split(1)
    mdp.state.get(high, "object_position")[:, 2] -= 0.038
    mdp.state.get(empty, "object_position")[:, 0] += 0.2
    mdp.state.get(open_hand, "gripper_q").zero_()

    # The distal pads enter the top by 0.25 mm without pinching the sides.
    pads, rotation, half = mdp._pads(mdp._geometry(top))
    distal_low = pads[:, ::2, 2] - (rotation[:, ::2, 2].abs() * half[::2]).sum(-1)
    box_height = mdp.state.get(top, "object_position")[:, 2]
    box_height.copy_(distal_low.amax(-1) - 0.0505 + 0.00025)

    batch = torch.cat((centred, high, top, empty, open_hand)).requires_grad_()
    held, opening = mdp._grasp(batch)
    assert held.tolist() == [1, 1, 0, 0, 0]
    assert (opening[:4] > 0.043).all() and (opening[:4] < 0.047).all()
    assert opening[-1] > 0.047
    (grad,) = torch.autograd.grad(held[1], batch)
    assert torch.isfinite(grad).all()
    assert mdp.state.get(grad, "object_position")[1, 2].abs() > 0


@pytest.mark.parametrize("task", ["banana", "shelf_place", "knob_turn", "door_open"])
def test_wp4_approach_angle_and_height(task, gripper):
    binding = TASK_BINDINGS[task]
    mdp = binding.mdp(gripper, Fields(binding.context_fields))
    angle_fn = mdp.wrist_angle if isinstance(mdp, ArticulatedMDP) else imagined_grasp_angle

    @torch.compile(backend="aot_eager", fullgraph=True)
    def reach(position, yaw):
        goal = torch.zeros_like(position)
        rotation = torch.eye(3, dtype=position.dtype).expand(len(position), -1, -1)
        open_hand = torch.ones_like(yaw)
        empty = torch.zeros_like(yaw)
        return mdp._approach_reaching(
            position, rotation_z(yaw), goal, rotation, open_hand, empty, empty, angle_fn=angle_fn
        )

    position = torch.tensor(
        [[0.15, 0, 0], [0, 0, 0.08], [0.20, 0, 0], [0, 0, 0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    yaw = torch.tensor([0., 0., 50., 180.], dtype=position.dtype).deg2rad().requires_grad_()
    reward = reach(position, yaw)
    d_position, d_yaw = torch.autograd.grad(reward.sum(), (position, yaw))
    assert torch.isfinite(d_position).all() and torch.isfinite(d_yaw).all()
    assert d_position[0, 2] > 0
    assert d_position[1, 2] < 0
    assert d_yaw[2] < 0
    if task == "knob_turn":
        assert reward[3] < 0.5
    else:
        assert reward[3].item() == pytest.approx(1.0)


@pytest.mark.parametrize("pinch", ["banana", "shelf_place"], indirect=True)
def test_free_object_placement_gate_is_hard_with_vertical_gradient(pinch):
    mdp, s, c = pinch
    s, c = s.double(), c.double()
    pose = mdp._pose(s, c)
    goal, _ = mdp._goal(pose)
    z = s.new_tensor([-0.001, 0.010], requires_grad=True)
    pos = goal + torch.stack((torch.zeros_like(z), torch.zeros_like(z), z), -1)
    poses = (pos, *(field.expand(2, -1) for field in pose[1:]))
    placed = mdp._landing(poses, goal.expand_as(pos))
    assert placed.tolist() == [1.0, 0.0]
    (dz,) = torch.autograd.grad(placed.sum(), z)
    assert (dz < 0).all()


@pytest.mark.parametrize("task", ["square", "mug_hang", "drawer"])
def test_wp5_approach_gradients(task, gripper, monkeypatch):
    from clab.rl.tasks.drawer.geometry import drawer_grasp_pose
    from clab.rl.tasks.square.geometry import square_success_margins

    binding = TASK_BINDINGS[task]
    mdp = binding.mdp(gripper, Fields(binding.context_fields))
    s = torch.zeros(4, mdp.state_dim, dtype=torch.float64)
    c = torch.zeros(4, mdp.context_dim, dtype=s.dtype)
    g, h = mdp.state.get, mdp.context.get
    g(s, "arm_q").copy_(s.new_tensor(HOME_POSE_DEG).deg2rad())
    g(s, "q_des").copy_(g(s, "arm_q"))
    g(s, "gripper_q").copy_(s.new_tensor((0.8, 0, 0.8, -0.81) * 2))
    g(s, "object_position").copy_(s.new_tensor((0.5, 0, 0.05)))
    h(c, "fixture_position").copy_(s.new_tensor((0.5, 0.3, 0)))
    for field in (g(s, "object_rotation"), h(c, "fixture_rotation")):
        field.copy_(matrix_to_six(torch.eye(3, dtype=s.dtype)))
    frames = IiwaKinematics.frames(g(s, "arm_q"))
    hand = gripper(g(s, "arm_q"), g(s, "gripper_q"))
    if task == "drawer":
        end = mdp._endpoint(s, c, frames)
        grasp, grasp_R = drawer_grasp_pose(end.pod, end.fixture_rotation)
    else:
        pose = mdp._pose(s, c)
        grasp, grasp_R = mdp._grasp_target(pose)

    offset = s.new_tensor([[0.15, 0, 0], [0, 0, 0.08], [0.2, 0, 0], [0, 0, 0]])
    offset.requires_grad_()
    angle = s.new_tensor([0., 0., 50., 180.]).deg2rad().requires_grad_()
    tcp = grasp + offset, rotation_z(angle) @ grasp_R
    action = s.new_zeros(4, 7)
    action[:, 6] = -0.5
    action.requires_grad_()
    if task == "square":
        reward = mdp._reward_at_pose(s, action, c, pose, tcp, hand, square_success_margins(*pose))
    elif task == "mug_hang":
        # The command cost still sees a real FK state before the action.
        before = mdp._tcp_and_hand
        pre = s.clone()
        monkeypatch.setattr(mdp, "_tcp_and_hand", lambda state: before(state) if state is pre else (tcp, hand))
        reward = mdp._task_reward(pre, action, s, c)
    else:
        reward = mdp._shaping(s, action, s, tcp, end)
    d_tcp, d_angle, d_action = torch.autograd.grad(reward.sum(), (offset, angle, action))
    assert all(t.isfinite().all() for t in (d_tcp, d_angle, d_action))
    assert d_tcp[0, 2] > 0 and d_tcp[1, 2] < 0 and d_angle[2] < 0
    torch.testing.assert_close(d_action[:, 6], s.new_full((4,), 0.005))
    print(
        f"{task} closed approach dR/dz_lift={d_tcp[0, 2].item():.12g} "
        f"dR/dz_descend={d_tcp[1, 2].item():.12g} dR/dangle={d_angle[2].item():.12g} "
        f"dR/da6={d_action[0, 6].item():.12g}"
    )
