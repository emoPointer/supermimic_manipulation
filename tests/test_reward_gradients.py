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
from clab.rl import task_geometry as geometry
from clab.rl.articulated_mdp import ArticulatedMDP
from clab.rl.kinematics import GripperKinematics, IiwaKinematics
from clab.rl.kuka_mdp import Fields, matrix_to_six
from clab.rl.task_geometry import imagined_grasp_angle
from clab.rl.tasks import TASK_BINDINGS
from clab.rl.tasks.banana.geometry import banana_success_margins, banana_surface_gap
from clab.rl.tasks.box_in_bin import geometry as box_geometry
from clab.rl.tasks.box_in_bin import mdp as box_mdp
from clab.rl.tasks.box_in_bin.mdp import _BOX_WIDTH, BoxInBinMDP
from clab.rl.tasks.knob_turn.geometry import knob_goal
from clab.tasks.banana import task as banana
from clab.tasks.door_open.task import SUCCESS_ANGLE
from clab.tasks.knob_turn.task import TOLERANCE
from clab.tasks.shelf_place import task as shelf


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
    return make_pinch(request.param, gripper)


def make_pinch(task, gripper):
    binding = TASK_BINDINGS[task]
    mdp = binding.mdp(gripper, Fields(binding.context_fields))
    s, c = torch.zeros(1, mdp.state_dim), torch.zeros(1, mdp.context_dim)
    g, h = mdp.state.get, mdp.context.get
    g(s, "arm_q").copy_(s.new_tensor(HOME_POSE_DEG).deg2rad())
    g(s, "q_des").copy_(g(s, "arm_q"))
    driver = 0.52 if task == "square" else _PINCH[task]
    g(s, "gripper_q").copy_(driver * s.new_tensor((1, 0, 1, -1) * 2))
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


def _dense_pad_gaps(pads, pose, boxes, mesh_face_gaps=None, *, aligned=False):
    """Pre-chunking reference, with every probe/piece pair on the backward tape."""
    pos, rotation, extents = pads
    obj, rot = pose
    centre, half, local = boxes
    centres = obj[:, None] + centre @ rot.mT
    axes = rot[:, None] if aligned else rot[:, None] @ local
    inv = rotation.mT[:, :, None]
    delta = (inv @ (centres[:, None] - pos[:, :, None]).unsqueeze(-1)).squeeze(-1)
    gap = geometry._obb_pair_gap(delta, inv @ axes[:, None], extents[:, None], half)
    if mesh_face_gaps is not None:
        gap = torch.maximum(gap, mesh_face_gaps)
    return gap.amin(-1)


def _check_pad_results(label, actual, expected, atol):
    errors = []
    for value, reference in zip(actual, expected, strict=True):
        assert value.isfinite().all()
        torch.testing.assert_close(value, reference, rtol=0, atol=atol)
        errors.append((value - reference).abs().max().item())
    print(label, "max absolute errors", errors)


def test_pad_sat_tape(monkeypatch):
    """Only the winning piece should enter the backward pass above 32 pairs."""
    calls = []
    sat = geometry._obb_pair_gap

    def record(delta, *args):
        calls.append((torch.is_grad_enabled(), tuple(delta.shape)))
        return sat(delta, *args)

    monkeypatch.setattr(geometry, "_obb_pair_gap", record)
    pads = torch.zeros(2, 4, 3), torch.eye(3).expand(2, 4, 3, 3), torch.ones(4, 3) * 0.01
    pose = torch.zeros(2, 3, requires_grad=True), torch.eye(3).expand(2, 3, 3)
    geometry.pad_gaps_at_pose(pads, pose, geometry.part_boxes("banana", "banana"))
    assert calls == [(True, (2, 4, 8, 3))]
    calls.clear()
    geometry.pad_gaps_at_pose(pads, pose, geometry.part_boxes("shelf_place", "bowl"))
    assert calls == [(False, (2, 4, n, 3)) for n in (8, 8, 8, 8, 5)] + [(True, (2, 4, 3))]


@pytest.mark.parametrize("scene", ["bowl", "rotated", "aligned"])
@pytest.mark.parametrize("mesh", [False, True])
def test_pad_piece_gradients(scene, mesh):
    rng = torch.Generator().manual_seed(148)

    def random(*shape):
        return torch.randn(*shape, generator=rng)

    aligned = scene == "aligned"
    if scene == "bowl":
        boxes = geometry.part_boxes("shelf_place", "bowl")
        assert len(boxes[0]) == 37
    else:
        axes = torch.eye(3).expand(11, 3, 3) if aligned else geometry.quat_matrix(random(11, 4))
        boxes = 0.04 * random(11, 3), 0.01 * random(11, 3).abs(), axes
    obj = 0.02 * random(5, 3)
    rot = geometry.quat_matrix(random(5, 4))
    pos = 0.05 * random(5, 4, 3)
    rotation = geometry.quat_matrix(random(5, 4, 4))
    pads = pos, rotation, 0.01 * random(4, 3).abs()
    faces = 0.05 * random(5, 4, len(boxes[0])) if mesh else None
    inputs = (obj, rot, pos, rotation) + ((faces,) if mesh else ())
    for t in inputs:
        t.requires_grad_()

    def evaluate(fn):
        gap = fn(pads, (obj, rot), boxes, faces, aligned=aligned)
        return gap.detach(), *torch.autograd.grad(gap.sum(), inputs)

    reference = evaluate(_dense_pad_gaps)
    compiled = torch.compile(
        geometry.pad_gaps_at_pose, backend="aot_eager", fullgraph=True, dynamic=False
    )
    _check_pad_results(f"{scene} {mesh=} eager", evaluate(geometry.pad_gaps_at_pose), reference, 1e-6)
    _check_pad_results(f"{scene} {mesh=} compiled", evaluate(compiled), reference, 1e-6)


@pytest.mark.parametrize("task", ["shelf_place", "box_in_bin", "banana"])
def test_pad_imagination_gradients(task, gripper, monkeypatch):
    mdp, initial, context = make_pinch(task, gripper)
    tcp, rot = IiwaKinematics.tcp_pose(mdp.state.get(initial, "arm_q"))
    mdp.state.get(initial, "setpoint_position").copy_(tcp)
    mdp.state.get(initial, "setpoint_rotation").copy_(matrix_to_six(rot))
    rng = torch.Generator().manual_seed(4096)
    weight = 0.0001 * torch.randn(mdp.input_dim, mdp.delta_dim, generator=rng)
    steps = 16 if task == "shelf_place" else 1
    actions = torch.randn(steps, 2, 7, generator=rng, requires_grad=True)
    initial = initial.repeat(2, 1).requires_grad_()
    context = context.repeat(2, 1)

    def rollout():
        s = initial
        obs = mdp.observe(s, context).repeat(1, 5)
        rewards = []
        for action in actions:
            features, command, tendon = mdp.command_inputs(s, action, context)
            s, reward, done, obs = mdp.imagine_endpoint(
                s, action, context, obs, features @ weight, command, tendon
            )
            assert not done.any()
            rewards.append(reward)
        assert obs.isfinite().all() and s.isfinite().all()
        rewards = torch.stack(rewards)
        return rewards.detach(), *torch.autograd.grad(rewards.sum(), (initial, actions))

    actual = rollout()
    for module in (geometry, box_geometry, box_mdp):
        monkeypatch.setattr(module, "pad_gaps_at_pose", _dense_pad_gaps)
    _check_pad_results(task, actual, rollout(), 1e-6 if task == "shelf_place" else 0)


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
    assert mdp.early_release_penalty == (2.0 if mdp.task == "box_in_bin" else 0.5)
    step_cost = POLICY_DT * mdp.early_release_penalty
    assert slope.tolist() == pytest.approx([-step_cost / 2] * 2)
    assert (reward[0] - reward[1]).item() == pytest.approx(step_cost)
    if mdp.task == "banana":
        assert reward[1] < 0
    v_hover = reward[0].item() / (1 - SuperMimicConfig().gamma)
    print(f"{mdp.task} stationary pinch V_hover={v_hover:.12g}")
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
    reward, slope = command_slopes(mdp, s, post, c, (-1.2, -0.5, 0.5, 1.0, 1.2))
    assert mdp.hold_cost == (2.0 if mdp.task == "box_in_bin" else 0.2)
    step_cost = POLICY_DT * mdp.hold_cost
    assert slope.tolist() == pytest.approx([step_cost / 2] * 3 + [0.0] * 2, abs=1e-8)
    assert (reward[2] - reward[1]).item() == pytest.approx(step_cost)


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
    offsets = [-0.001, 0.012] if mdp.task == "banana" else [0.008, 0.014]
    z = s.new_tensor(offsets, requires_grad=True)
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


@pytest.mark.parametrize(("task", "low_opening"), [
    ("banana", 0.0308),
    ("shelf_place", 0.004),
    ("square", 0.012),
    ("mug_hang", 0.002),
    ("knob_turn", 0.015),
    ("door_open", 0.004),
])
def test_grasp_floor_has_no_tail(task, low_opening, gripper, monkeypatch):
    mdp, s, c = make_pinch(task, gripper)
    s, c = s.repeat(4, 1), c.repeat(4, 1)
    if isinstance(mdp, ArticulatedMDP):
        high = mdp.grip_width + mdp.grip_tolerance
        grasp_input = mdp._fixture
    else:
        high = mdp.held_band[1]
        grasp_input = mdp._pose
    grasped_body_position(mdp, s, c)[3, 2] += 0.25

    # Freeze the pads to isolate the width gate from spatial contact derivatives.
    opening = s.new_tensor([low_opening, 0, high + 0.001, low_opening], requires_grad=True)
    hand = mdp._hand(s)
    monkeypatch.setattr(gripper, "opening", lambda geometry: opening)
    held, _, _ = mdp._grasp_from_hand(grasp_input(s, c), hand)
    assert held.tolist() == [1, 0, 0, 0]
    (slope,) = torch.autograd.grad(held.sum(), opening)
    upper = torch.sigmoid((high - opening.detach()) / 0.002)
    # Below the loaded width, the only remaining width derivative comes from release.
    torch.testing.assert_close(slope[0], -upper[0] * (1 - upper[0]) / 0.002, atol=1e-5, rtol=1e-4)
    assert slope[1] > 0 and slope[2] < 0
    print(f"{task}: opening={low_opening * 1000:g} mm, held={held[0].item():g}, dheld/dopening={slope[0].item():g}")


@pytest.mark.parametrize("pinch", ["banana", "box_in_bin"], indirect=True)
@pytest.mark.parametrize("near", [True, False], ids=["pre-grasp", "far-closed"])
def test_reaching_readiness(pinch, near, monkeypatch):
    mdp, s, c = pinch
    s, c = s.repeat(2, 1), c.repeat(2, 1)
    distance = 0.002 if near else 0.250
    grasped_body_position(mdp, s, c)[:, 2] += distance
    high = _BOX_WIDTH + mdp.grip_tolerance if isinstance(mdp, BoxInBinMDP) else mdp.held_band[1]
    openings = [high + 0.001, high - 0.003] if near else [0, 0]
    opening = s.new_tensor(openings, requires_grad=True)
    monkeypatch.setattr(mdp.gripper, "opening", lambda hand: opening)
    original = mdp._approach_reaching

    shift = s.new_tensor(0, requires_grad=True)

    def check_reach(tcp, rotation, target, target_rotation, opened, held, placed, *, closing):
        torch.testing.assert_close((tcp - target).norm(dim=-1), torch.full_like(held, distance))
        assert closing.tolist() == [near, near]
        tcp = tcp + shift * s.new_tensor((0, 0, 1))
        reach = original(tcp, rotation, target, target_rotation, opened, held, placed, closing=closing)
        arm_only = original(
            tcp, rotation, target, target_rotation, torch.ones_like(opened), torch.zeros_like(held), placed
        )
        weight = 1.0 if near else 0.25
        torch.testing.assert_close(reach, held + (1 - held) * weight * arm_only)
        width_slope, arm_slope = torch.autograd.grad(
            reach.sum(), (opening, shift), allow_unused=True, materialize_grads=True, retain_graph=True
        )
        assert (width_slope == 0).all()
        if not near:
            assert arm_slope > 0
        return reach

    monkeypatch.setattr(mdp, "_approach_reaching", check_reach)
    mdp._task_reward(s, s.new_zeros(2, 7), s, c)


@pytest.mark.parametrize("task", [*_PINCH, "square"])
def test_held_reach_is_constant(task, gripper, monkeypatch):
    mdp, s, c = make_pinch(task, gripper)
    original = mdp._approach_reaching
    z = s.new_tensor(0.004, requires_grad=True)
    tilt = s.new_tensor([0.04], requires_grad=True)
    axes = s.new_tensor([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])

    def perturbed_reach(tcp, rotation, target, target_rotation, opened, held, placed, **kwargs):
        assert (held == 1).all() and (placed == 0).all()
        offset = torch.stack((z.new_tensor(0.003), z.new_zeros(()), z))
        value = original(
            tcp + offset, axes @ rotation_z(tilt) @ axes.mT @ rotation,
            target, target_rotation, opened, held, placed, **kwargs,
        )
        assert (value == 1).all()
        dz, dtilt = torch.autograd.grad(value.sum(), (z, tilt), retain_graph=True)
        assert dz.item() == dtilt.item() == 0
        return value

    monkeypatch.setattr(mdp, "_approach_reaching", perturbed_reach)
    _, slopes = command_slopes(mdp, s, s, c, (-0.5, 0.5))
    penalty = mdp.shaping.early_release_penalty if task == "square" else mdp.early_release_penalty
    assert slopes[0] == pytest.approx(-POLICY_DT * penalty / 2)
    action = s.new_zeros(1, 7)
    action[:, 6] = -0.5
    reward, _ = mdp.reward(s, action, s, c)
    value = reward.item() / (1 - SuperMimicConfig().gamma)
    assert 0 < value < 10
    print(f"{task}: held reach=1, d(reach)/dz=0, d(reach)/dtilt=0, V_hover={value:.9g}")


@pytest.mark.parametrize("pinch", ["banana", "shelf_place", "knob_turn", "door_open"], indirect=True)
def test_landing_and_release_are_monotonic(pinch):
    mdp, held, c = pinch
    g, h = mdp.state.get, mdp.context.get
    pre, placed = held.clone(), held.clone()
    pre_c = c.clone()
    if isinstance(mdp, ArticulatedMDP):
        if mdp.task == "knob_turn":
            goal, _ = knob_goal(*mdp._fixture(held, c))
            boundary, delta = goal.item() + TOLERANCE, 0.001
        else:
            boundary, delta = SUCCESS_ANGLE, -0.001
        g(pre, "hinge_q").fill_(boundary + delta)
        g(placed, "hinge_q").fill_(boundary - delta)
        if mdp.task == "door_open":
            # Rotate the fixture and compensate its translation to keep the pull in the pinch.
            tcp, _ = IiwaKinematics.tcp_pose(g(held, "arm_q"))
            for state, context in ((pre, pre_c), (placed, c)):
                rotation = rotation_z(g(state, "hinge_q")[:, 0])
                h(context, "fixture_rotation").copy_(matrix_to_six(rotation))
                h(context, "fixture_position").add_(tcp - grasp_position(mdp, state, context))
        for state, context, landed in ((pre, pre_c, False), (placed, c, True)):
            margin = mdp.hinge_margins(mdp._fixture(state, context), state.new_zeros(1))[mdp.angle_condition]
            assert (margin >= 0).item() == landed
            assert mdp._grasp(state, context)[0].item() == 1
    else:
        pose = mdp._pose(placed, c)
        h(c, "fixture_position").add_(pose[0] - mdp._goal(pose)[0])
        pre_c.copy_(c)
        # Lower the support in the hover sample, holding the same object and pad pose.
        dz = 0.012
        h(pre_c, "fixture_position")[:, 2] -= dz
        for state, context, landed in ((pre, pre_c, 0), (placed, c, 1)):
            pose = mdp._pose(state, context)
            assert mdp._landing(pose, mdp._goal(pose)[0]).item() == landed
            assert mdp._grasp(state, pose)[0].item() == 1

    opened = placed.clone()
    g(opened, "gripper_q").zero_()
    if isinstance(mdp, ArticulatedMDP):
        # Move the fixture down to test full withdrawal with the same arm costs.
        withdrawn = c.clone()
        h(withdrawn, "fixture_position")[:, 2] -= 0.20
        assert mdp.release_margin(mdp._fixture(opened, withdrawn), mdp._hand(opened)) > 0.02
        check_placement_rewards(mdp, pre, placed, opened, pre_c, c, withdrawn)
    action = held.new_zeros(1, 7)
    action[:, 6] = -0.5
    hover = mdp._task_reward(pre, action, pre, pre_c)
    # Use the pre-landing close command to measure the entry before the next tick's hold cost.
    if not isinstance(mdp, ArticulatedMDP):
        g(pre, "object_position")[:, 2] += dz
    else:
        assert (mdp.hinge_margins(mdp._fixture(pre, c), pre.new_zeros(1))[mdp.angle_condition] < 0).all()
    entry = mdp._task_reward(pre, action, placed, c)
    release = mdp._task_reward(placed, -action, opened, c)
    assert hover <= entry <= release + 1e-8
    print(f"{mdp.task}: hover/entry/release={hover.item():.9g}/{entry.item():.9g}/{release.item():.9g}")


def check_placement_rewards(mdp, hover, closed, opened, hover_c, placed_c, released_c):
    """Stationary states include the closed-command cost even on the placed side."""
    post = torch.cat((hover, closed, closed, opened))
    c = torch.cat((hover_c, placed_c, placed_c, released_c))
    action = post.new_zeros(4, 7)
    action[:, 6] = post.new_tensor((-1.5, -1.5, 1.0, 1.0))
    pre = post.clone()
    mdp.state.get(pre, "previous_action").copy_(action)
    reward, done = mdp.reward(pre, action.requires_grad_(), post.requires_grad_(), c)
    assert not done.any()
    state_grad, action_grad = torch.autograd.grad(reward.sum(), (post, action))
    hover, closed, cmd_open, released = reward.tolist()
    v_hover, v_released = (r / (1 - SuperMimicConfig().gamma) for r in (hover, released))
    d_a6 = action_grad[:, 6]
    print(f"{mdp.task} placement rewards={reward.tolist()} V={v_hover:.9g}/{v_released:.9g} "
          f"dR_da6={d_a6.tolist()}")
    assert hover < closed < cmd_open < released
    assert 0 < v_hover < v_released < 10
    if mdp.task == "square":
        assert v_hover < 3.0 < v_released
    # The command hinge contributes 0.005 and action L2 contributes 0.000015.
    assert d_a6[1].item() == pytest.approx(0.005015)
    return state_grad


@pytest.mark.parametrize("pinch", ["banana", "shelf_place"], indirect=True)
def test_closed_hand_reward_increases_across_placement(pinch):
    mdp, s, c = pinch
    s, c = s.double(), c.double()
    g, h = mdp.state.get, mdp.context.get
    pose = mdp._pose(s, c)
    goal, _ = mdp._goal(pose)
    # Centre the support under the pinch and set the reference gap to 15 mm.
    offset = 0.010 if mdp.task == "banana" else 0.011
    h(c, "fixture_position").add_(pose[0] - goal - s.new_tensor((0, 0, offset)))
    post = s.repeat(3, 1)
    g(post, "object_position")[:, 2] += s.new_tensor((0.003, -0.003, -0.003))
    g(post, "gripper_q")[2].zero_()
    contexts = c.expand(len(post), -1)
    pose = mdp._pose(post, contexts)
    gaps = s.new_tensor((0.018, 0.012, 0.012))
    if mdp.task == "banana":
        torch.testing.assert_close(banana_surface_gap(*pose), gaps, atol=1e-10, rtol=0)
    else:
        torch.testing.assert_close(pose[0][:, 2] - pose[2][:, 2] - shelf.TOP_Z, gaps)
    assert mdp._landing(pose, mdp._goal(pose)[0]).tolist() == [0, 1, 1]
    holding, _ = mdp._grasp(post, pose)
    assert holding.tolist() == [1, 1, 0]
    margins = mdp.candidate_margins(post, contexts)
    supported = margins["supported"]
    if mdp.task == "banana":
        torch.testing.assert_close(supported, 0.001 - gaps, atol=1e-10, rtol=0)
    else:
        # The bowl uses collider gaps, independent of the foot height gate.
        assert (supported < 0).all()
        assert (margins["height"] < 0).all()

    state_grad = check_placement_rewards(mdp, *post.split(1), c, c, c)
    assert g(state_grad, "object_position")[1, 2] < 0


@pytest.mark.parametrize("pinch", ["banana"], indirect=True)
def test_banana_landing_uses_fixture_xy(pinch):
    mdp, s, c = pinch
    pose = mdp._pose(s, c)
    goal, _ = mdp._goal(pose)
    fixture = pose[2]
    offset = goal[:, :2] - fixture[:, :2]
    direction = offset / offset.norm(dim=-1, keepdim=True)
    radius = banana.XY_TOLERANCE
    xy = torch.cat((fixture[:, :2] - radius * direction, goal[:, :2] + radius * direction))
    xy = xy + torch.cat((0.25 * offset, -0.25 * offset))
    distance_goal = (xy - goal[:, :2]).norm(dim=-1)
    assert (distance_goal < radius).tolist() == [False, True]
    # Use the lower part of the native height band so the plate gap passes in both rows.
    z = fixture[:, 2:] + banana.HEIGHT_RANGE[0] + 0.001
    obj = torch.cat((xy, z.expand(2, -1)), dim=-1)
    margins = banana_success_margins(obj, fixture, torch.zeros_like(obj), torch.zeros_like(obj))
    assert (margins["xy"] > 0).tolist() == [True, False]
    placed = mdp._landing((obj, *pose[1:]), goal)
    assert placed.bool().tolist() == (margins["xy"] > 0).tolist()
