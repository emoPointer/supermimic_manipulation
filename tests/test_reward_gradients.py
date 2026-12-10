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
    assert 0 < reward[0] / (1 - SuperMimicConfig().gamma) < 10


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
