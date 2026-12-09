"""Check banana and shelf imagination rewards at controlled grasps and releases.

Run from proto/ with CLab-kuka's interpreter: `python -m pytest --rootdir=. -q
test_free_object_rewards.py`. CPU-only with the installed cell assets. Test poses
are in iiwa_link_0, distances in metres and angles in radians. Pytest and MuJoCo
may write their ordinary cache and solver log in the working directory.
"""

import pytest
import torch
from banana_mdp import BananaMDP
from clab.cell import names
from clab.cell.robot import robot_spec
from clab.tasks.banana import task as banana
from clab.tasks.shelf_place import task as shelf
from kinematics import GripperKinematics
from kuka_mdp import Fields, matrix_to_six
from mjlab.utils.lab_api.math import matrix_from_quat
from shelf_place_mdp import ShelfPlaceMDP
from task_geometry import _minimum_piece_gap, pad_gaps_at_pose, part_boxes_on


@pytest.fixture(scope="module")
def gripper():
    return GripperKinematics(robot_spec(actuation="torque").compile(), prefix="")


@pytest.fixture(params=(BananaMDP, ShelfPlaceMDP))
def held_scene(request, gripper):
    m = request.param(gripper, Fields((("fixture_position", 3), ("fixture_rotation", 6))))
    s = torch.zeros(4, m.state_dim)
    g = m.state.get
    g(s, "arm_q").copy_(s.new_tensor(names.HOME_POSE_DEG).deg2rad())
    if m.task == "banana":
        hinges, pinch = (0.402, 0, 0.399, -0.395), banana.GRASP_POINT
    else:
        hinges = (0.7315, 0.0005, 0.7285, -0.712)
        pinch = (0, shelf.RIM_R - shelf.WALL / 2, shelf.BOWL_H - shelf.GRASP_DEPTH)
    g(s, "gripper_q").copy_(s.new_tensor(hinges * 2))
    identity = matrix_to_six(torch.eye(3)).expand(len(s), -1)
    g(s, "object_rotation").copy_(identity)
    mid = m._pads(m._hand(s))[0].mean(dim=1)
    g(s, "object_position").copy_(mid - s.new_tensor(pinch))
    c = torch.cat((mid + s.new_tensor((0.25, 0, -0.1)), identity), -1)
    return m, s, c


def test_holding_and_early_open_command(held_scene):
    m, s, c = held_scene
    assert m._grasp(s, m._pose(s, c))[0].eq(1).all()
    opened = s.clone()
    m.state.get(opened, "gripper_q").zero_()
    a = s.new_zeros(len(s), 7)
    a[:, -1] = a.new_tensor((-2, -0.5, 0, 3))
    a.requires_grad_()
    # POST already open. PRE still carries the direct decision penalty.
    r = m._task_reward(s, a, opened, c)
    torch.testing.assert_close(r[:2] - r[2:], s.new_full((2,), 2))
    torch.testing.assert_close(
        torch.autograd.grad(r.sum(), a)[0][:, -1], s.new_tensor((0, -1, -1, -1))
    )

    empty = s.clone()
    m.state.get(empty, "object_position")[:, 0] += 0.08
    assert m._grasp(empty, m._pose(empty, c))[0].eq(0).all()
    assert m._task_reward(empty, a, empty, c).eq(0).all()
    m.state.get(empty, "gripper_q").zero_()
    assert m._task_reward(empty, a, empty, c).gt(0).all()


def test_opening_region_and_success_are_distinct(held_scene):
    m, s, c = held_scene
    obj = m.state.get(s, "object_position")
    # Put the fixture under the held object at the expert's release height.
    goal, _ = m._goal(m._pose(s, c))
    m.context.get(c, "fixture_position").add_(obj - goal)
    opened = s.clone()
    m.state.get(opened, "gripper_q").zero_()
    pose = m._pose(s, c)
    goal, _ = m._goal(pose)
    assert m._landing(pose, goal).eq(1).all()
    assert m._candidate(s, c).eq(0).all()
    action = s.new_zeros(len(s), 7)
    held, released = (m._task_reward(s, action, endpoint, c) for endpoint in (s, opened))
    torch.testing.assert_close(released - held, s.new_full((len(s),), 0.2))

    m.state.get(s, "object_position")[:, 2] += 0.04
    high = m._pose(s, c)
    assert m._landing(high, m._goal(high)[0]).eq(0).all()
    if m.task == "banana":
        margins = m.candidate_margins(s, c)
        assert margins["above"].gt(0).all() and margins["below"].gt(0).all()
    m.state.get(s, "object_velocity")[:, 0] = 0.02
    m.state.get(s, "object_velocity")[:, 3] = 0.3
    margins = m.candidate_margins(s, c)
    torch.testing.assert_close(margins["linear_slow"], s.new_full((len(s),), 0.01))
    torch.testing.assert_close(margins["angular_slow"], s.new_full((len(s),), 0.2))


def test_shelf_travel_height_and_tilted_release(gripper):
    m = ShelfPlaceMDP(gripper, Fields((("fixture_position", 3), ("fixture_rotation", 6))))
    fixture = torch.tensor([[0.6, -0.07, -0.01]]).repeat(4, 1)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1)
    angle = torch.deg2rad(torch.tensor(12.0))
    tilt = torch.tensor([[(angle / 2).cos(), (angle / 2).sin(), 0, 0]]).expand_as(quat)
    goal, _ = m._goal((fixture, tilt, fixture, quat))
    center = goal.clone()
    center[:2, 0] += 0.2  # approach on the table side of the shelf
    center[1::2, 2] = shelf.CARRY_Z - 0.045
    tcp = center + torch.tensor((0.0, 0.0, 0.045))
    pose = (center, tilt, fixture, quat)
    distance = m._transport_distance(pose, goal, tcp)
    assert distance[1] < distance[0]  # away from board, lifting to carry height helps
    assert distance[2] < distance[3]  # over board, lowering to foot-corrected goal helps
    assert m._landing(pose, goal).tolist() == [0, 0, 1, 0]
    assert m._native_margins(pose, torch.zeros(4, 6))["upright"].lt(0).all()


def test_held_hand_receives_release_gradient(held_scene):
    m, s, c = held_scene
    post = s.clone().requires_grad_()
    action = s.new_zeros(len(s), 7)
    pose = m._pose(s, c)
    goal, _ = m._goal(pose)
    held, opening = m._grasp(post, pose)
    low, high = m.held_band
    assert held.eq(1).all() and ((opening > low) & (opening < high)).all()

    away = m._landing(pose, goal)
    assert away.eq(0).all()
    outside = m._release_progress(opening, away)
    assert torch.autograd.grad(outside.sum(), opening)[0].eq(0).all()
    m.context.get(c, "fixture_position").add_(pose[0] - goal)
    landing_pose = m._pose(s, c)
    assert m._landing(landing_pose, m._goal(landing_pose)[0]).eq(1).all()

    # A change of the eight hinge coordinates along grad(opening) opens the
    # measured jaws. Divide by its effect on opening to get reward per metre.
    selection = m.state.slices["gripper_q"]
    direction = torch.autograd.grad(opening.sum(), post)[0][:, selection]
    assert direction.norm(dim=-1).gt(0).all()
    reward = m._task_reward(s, action, post, c)
    gradient = torch.autograd.grad(reward.sum(), post)[0][:, selection]
    per_metre = (gradient * direction).sum(-1) / direction.square().sum(-1)
    torch.testing.assert_close(per_metre, s.new_full((len(s),), 0.2 / (high + 0.002 - low)))
    print(
        f"{m.task}: held opening {float(opening[0].detach()) * 1000:.3f} mm, "
        f"release gradient {float(per_metre[0]):.6f} reward/m"
    )

    samples = s.new_tensor((low, high, high + 0.001, high + 0.002, high + 0.005)).requires_grad_()
    progress = m._release_progress(samples, torch.ones_like(samples))
    torch.testing.assert_close(progress, ((samples - high) / 0.002).clamp(0, 1), atol=0, rtol=0)
    assert torch.autograd.grad(progress.sum(), samples)[0][-2:].eq(0).all()


def test_closest_pair_preserves_gap_and_gradient():
    torch.manual_seed(94)
    dtype = torch.float64
    p = (0.03 * torch.randn((9, 4, 3), dtype=dtype)).requires_grad_()
    q = torch.nn.functional.normalize(torch.randn(9, 4, 4, dtype=dtype), dim=-1)
    probes = p, matrix_from_quat(q), torch.rand(4, 3, dtype=dtype) * 0.02
    obj = torch.randn(9, 3, dtype=dtype) * 0.025
    rotation = matrix_from_quat(
        torch.nn.functional.normalize(torch.randn(9, 4, dtype=dtype), dim=-1)
    )
    bounds = part_boxes_on("shelf_place", "bowl", p)
    full = pad_gaps_at_pose(probes, (obj, rotation), bounds).amin(-1)
    small = _minimum_piece_gap(probes, (obj, rotation), bounds)
    torch.testing.assert_close(full, small)
    full_grad = torch.autograd.grad(full.sum(), p)[0]
    small_grad = torch.autograd.grad(small.sum(), p)[0]
    torch.testing.assert_close(small_grad, full_grad)
