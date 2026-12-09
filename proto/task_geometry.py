"""Batched KUKA grasp and placement geometry for imagination, independent of simulator state.

Poses use iiwa_link_0, metres and wxyz quaternions; rotations returned by goals are matrices.
For example, box_grasp_pose(box_pos, box_quat) returns the same TCP target as the expert's
grasp callback. Inputs have one leading world dimension. Camera, dynamics and native sensor
reads belong to the environment. Build part_boxes once from the installed KUKA assets;
all per-state geometry and signed margins operate on torch tensors.
"""

import math
from functools import cache
from importlib.resources import files

import mujoco
import numpy as np
import torch
import trimesh
from clab.env.parts import COLLISION_GROUP, add_part, load_parts
from clab.env.task import REST_ANGULAR, REST_LINEAR, rotation_z
from clab.expert import fold_yaw, top_down
from clab.tasks.banana import task as banana
from clab.tasks.door_open import task as door_task
from clab.tasks.knob_turn import task as knob_task
from clab.tasks.shelf_place import task as shelf_task
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.tasks.box_in_bin import task as box


def quat_matrix(q):
    """The expert's normalized rotation; choose identity for a vanishing rotation parameter."""
    identity = q.new_tensor((1.0, 0.0, 0.0, 0.0))
    return matrix_from_quat(torch.where(q.square().sum(-1, keepdim=True) > 1e-16, q, identity))


def safe_atan2(y, x):
    """Use zero azimuth and zero derivative for a vanishing planar direction."""
    defined = x.square() + y.square() > 1e-16
    return torch.atan2(torch.where(defined, y, 0.0), torch.where(defined, x, 1.0))


def yaw_of(rotation):
    return safe_atan2(rotation[..., 1, 0], rotation[..., 0, 0])


def grasp_symmetries(reference):
    """Local TCP rotations (2,3,3) that preserve the opposed-jaw pinch at the same point.

    These rotations exchange the jaws about TCP z *at the chosen pinch point*.
    A round knob additionally admits any twist about the axis; see grasp_angle(axial=True).
    """
    return torch.stack(
        (
            torch.eye(3, device=reference.device, dtype=reference.dtype),
            reference.new_tensor(((-1, 0, 0), (0, -1, 0), (0, 0, 1))),
        )
    )


def knob_grasp_symmetries(twist):
    """All rotations about the round knob's approach axis, parameterized by twist in radians."""
    return rotation_z(twist)


def grasp_angle(tcp_rot, grasp_rot, *, axial=False):
    """Minimum angle to the two jaw frames, or any twist about TCP z when axial is True."""
    if axial:
        a, b = tcp_rot[..., 2], grasp_rot[..., 2]
        return safe_atan2(torch.linalg.cross(a, b).norm(dim=-1), (a * b).sum(-1))
    variants = grasp_rot.unsqueeze(-3) @ grasp_symmetries(grasp_rot)
    delta = tcp_rot.transpose(-1, -2).unsqueeze(-3) @ variants
    sine_vector = torch.stack(
        (
            delta[..., 2, 1] - delta[..., 1, 2],
            delta[..., 0, 2] - delta[..., 2, 0],
            delta[..., 1, 0] - delta[..., 0, 1],
        ),
        -1,
    )
    sine = sine_vector.norm(dim=-1)
    cosine = delta.diagonal(dim1=-2, dim2=-1).sum(-1) - 1
    return safe_atan2(sine, cosine).amin(-1)


def straight_through_gate(condition, margin, width):
    """Preserve the exact bool forward as 0/1; width has the physical unit of the margin."""
    soft = torch.sigmoid(margin / width)
    return condition.to(soft.dtype) + (soft - soft.detach())


@cache
@torch.inference_mode(False)
def part_boxes(task, name):
    """Asset setup: CPU centres, half extents and orientations in the part's root frame.

    MuJoCo compiles the same colliders as the task. Boxes are exact. Each convex mesh
    gets its own enclosing box in MuJoCo's compiled mesh frame, including mesh recentering.
    """
    part = load_parts(files(f"clab.tasks.{task}") / "assets")[name]
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name=name)
    add_part(spec, body, part, name=name)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    ids = np.flatnonzero(model.geom_group == COLLISION_GROUP)
    rotation = data.geom_xmat[ids].reshape(-1, 3, 3)
    bounds = model.geom_aabb[ids]
    centre = data.geom_xpos[ids] + (rotation @ bounds[:, :3, None]).squeeze(-1)
    return tuple(
        torch.as_tensor(v, dtype=torch.float32, device="cpu")
        for v in (centre, bounds[:, 3:], rotation)
    )


@cache
@torch.compiler.assume_constant_result
@torch.inference_mode(False)
def _boxes_on(task, name, device, dtype):
    return tuple(t.to(device=device, dtype=dtype) for t in part_boxes(task, name))


def part_boxes_on(task, name, like):
    """Materialize constant collider bounds once per device and dtype. May be warmed up before capture."""
    return _boxes_on(task, name, like.device, like.dtype)


def pad_gaps(pads, obj_pos, obj_quat, boxes):
    return pad_gaps_at_pose(pads, (obj_pos, quat_matrix(obj_quat)), boxes)


def pad_gaps_at_pose(pads, pose, boxes, mesh_face_gaps=None):
    """Smallest signed separating-axis gap per probe box against a union of part boxes, metres.

    Probe boxes have world centres (N,P,3), rotations (N,P,3,3), half extents (P,3).
    Pass the part bounds from part_boxes_on on the same device as the probe.
    Positive values certify separation. A positive gap lower-bounds Euclidean clearance.
    For penetration the least-negative translation along a separating axis is retained.
    """
    pad_pos, pad_rot, pad_half = pads
    obj_pos, rot = pose
    centre, half, local_rot = boxes
    centres = obj_pos[:, None] + centre @ rot.transpose(-1, -2)
    part_rot = rot[:, None] @ local_rot
    # Work in each probe frame: its three face normals are the coordinate axes.
    inverse = pad_rot.transpose(-1, -2)[:, :, None]
    delta = (inverse @ (centres[:, None] - pad_pos[:, :, None]).unsqueeze(-1)).squeeze(-1)
    relative = inverse @ part_rot[:, None]
    ha, hb = pad_half.unsqueeze(-2), half
    gap = _obb_pair_gap(delta, relative, ha, hb)
    if mesh_face_gaps is not None:
        # Each projection refines its own obstacle before taking the union.
        gap = torch.maximum(gap, mesh_face_gaps)
    return gap.amin(-1)


def _obb_pair_gap(delta, relative, ha, hb):
    """Signed SAT distance for paired OBBs with the displacement expressed in the first OBB."""
    a_faces = delta.abs() - ha - (relative.abs() @ hb.unsqueeze(-1)).squeeze(-1)
    b_faces = (
        (relative.transpose(-1, -2) @ delta.unsqueeze(-1)).squeeze(-1).abs()
        - hb
        - (relative.abs().transpose(-1, -2) @ ha.unsqueeze(-1)).squeeze(-1)
    )
    # Nine edge cross products. Parallel edges yield no axis and must not masquerade
    # as a zero gap when boxes overlap.
    basis = torch.eye(3, dtype=delta.dtype, device=delta.device)[:, None, :]
    cross = torch.linalg.cross(
        basis.expand(*relative.shape[:-2], 3, 3, 3),
        relative.transpose(-1, -2).unsqueeze(-3).expand(*relative.shape[:-2], 3, 3, 3),
    )
    cross = cross.flatten(-3, -2)
    length = cross.norm(dim=-1)
    axes = cross / length.clamp_min(1e-7).unsqueeze(-1)
    projection = (axes @ delta.unsqueeze(-1)).squeeze(-1).abs()
    radii_a = (axes.abs() @ ha.unsqueeze(-1)).squeeze(-1)
    radii_b = ((axes @ relative).abs() @ hb.unsqueeze(-1)).squeeze(-1)
    edge_gaps = (projection - radii_a - radii_b).masked_fill(length <= 1e-7, -torch.inf)
    gap = torch.maximum(a_faces.amax(-1), b_faces.amax(-1))
    return torch.maximum(gap, edge_gaps.amax(-1))


def _minimum_piece_gap(probes, pose, boxes):
    """Select the closest pair in small blocks; differentiate only its signed distance."""
    p, R, half = probes
    obj, rot = pose
    c_local, h, r_local = boxes
    c = obj[:, None] + c_local @ rot.mT
    B = rot[:, None] @ r_local
    # The shelf has 37 bowl colliders. A 16-step tape of every cross-axis
    # test at 4,096 worlds would dwarf the learned transition network.
    with torch.no_grad():
        distances = []
        for k in range(0, h.shape[0], 8):
            chunk = slice(k, k + 8)
            inv = R.mT[:, :, None]
            t = (inv @ (c[:, None, chunk] - p[:, :, None]).unsqueeze(-1)).squeeze(-1)
            distances.append(_obb_pair_gap(t, inv @ B[:, None, chunk], half[:, None], h[chunk]))
        pair = torch.cat(distances, dim=-1).flatten(1).argmin(-1)
    probe, piece = pair // h.shape[0], pair % h.shape[0]
    row = torch.arange(obj.shape[0], device=obj.device)
    inv = R[row, probe].mT
    t = (inv @ (c[row, piece] - p[row, probe]).unsqueeze(-1)).squeeze(-1)
    return _obb_pair_gap(t, inv @ B[row, piece], half[probe], h[piece])


def box_grasp_pose(obj_pos, obj_quat):
    yaw = fold_yaw(yaw_of(quat_matrix(obj_quat)), math.pi)
    return obj_pos + obj_pos.new_tensor((0, 0, box.GRASP_HEIGHT)), top_down(yaw)


def box_goal(fixture_pos):
    return fixture_pos + fixture_pos.new_tensor(
        (0, 0, box.FLOOR + box.BOX_HALF_HEIGHT + 0.004)
    ), None


def _rest_margins(linear_vel, angular_vel):
    return {
        "linear_slow": REST_LINEAR - linear_vel.norm(dim=-1),
        "angular_slow": REST_ANGULAR - angular_vel.norm(dim=-1),
    }


def box_success_margins(obj_pos, fixture_pos, fixture_quat, linear_vel, angular_vel):
    offset = obj_pos - fixture_pos
    w, i, j, k = fixture_quat.unbind(-1)
    yaw = safe_atan2(2 * (w * k + i * j), 1 - 2 * (j.square() + k.square()))
    x = yaw.cos() * offset[:, 0] + yaw.sin() * offset[:, 1]
    y = -yaw.sin() * offset[:, 0] + yaw.cos() * offset[:, 1]
    return dict(
        x=box.INNER[0] - x.abs(),
        y=box.INNER[1] - y.abs(),
        height=0.015 - (offset[:, 2] - box.FLOOR - box.BOX_HALF_HEIGHT).abs(),
        **_rest_margins(linear_vel, angular_vel),
    )


def _simple_geometry(margins):
    return {
        key: margin >= 0 if key.endswith("_slow") else margin > 0 for key, margin in margins.items()
    }


def box_success_geometry(obj_pos, fixture_pos, fixture_quat, linear_vel, angular_vel):
    return _simple_geometry(
        box_success_margins(obj_pos, fixture_pos, fixture_quat, linear_vel, angular_vel)
    )


def box_contact_margins(obj_pos, obj_quat, fixture_pos, fixture_quat, pads):
    return box_contact_margins_at_pose(
        (obj_pos, quat_matrix(obj_quat)), (fixture_pos, quat_matrix(fixture_quat)), pads
    )


def box_contact_margins_at_pose(box_pose, bin_pose, hand_boxes, mesh_face_gaps=None):
    """Contact margins, optionally refining hand bounds with real convex mesh support projections."""
    obj_pos, rot = box_pose
    boxes = part_boxes_on("box_in_bin", "box", obj_pos)
    centre, half, orient = boxes
    solid = (obj_pos[:, None] + centre @ rot.mT, rot[:, None] @ orient, half)
    support_gap = pad_gaps_at_pose(
        solid, bin_pose, part_boxes_on("box_in_bin", "bin", obj_pos)
    ).amin(-1)
    hand_gaps = pad_gaps_at_pose(hand_boxes, box_pose, boxes)
    if mesh_face_gaps is not None:
        hand_gaps = torch.maximum(hand_gaps, mesh_face_gaps)
    release_gap = hand_gaps.amin(-1)
    return dict(supported=0.001 - support_gap, released=release_gap - 0.001)


def banana_grasp_pose(obj_pos, obj_quat):
    rot = quat_matrix(obj_quat)
    p = obj_pos + rot @ obj_pos.new_tensor(banana.GRASP_POINT)
    yaw = fold_yaw(yaw_of(rot) - torch.pi / 2, torch.pi)
    return p + p.new_tensor((0, 0, banana.GRASP_RISE)), top_down(yaw)


@cache
@torch.compiler.assume_constant_result
def _banana_geometry(device, dtype):
    """Cache the scan landmarks together so repeated AOT calls own distinct output slots."""
    with torch.inference_mode(False):
        return (
            torch.tensor(banana.HULL_POINTS, dtype=dtype, device=device),
            torch.tensor(banana.FOOTPRINT_CENTRE, dtype=dtype, device=device),
        )


def _banana_surface(radius):
    slope = (banana.PLATE_H - banana.FLOOR_Z) / (banana.INNER_RIM_R - banana.FLOOR_R)
    return (banana.FLOOR_Z + (radius - banana.FLOOR_R).clamp_min(0) * slope).clamp_max(
        banana.PLATE_H
    )


def banana_goal(obj_quat, fixture_pos):
    """Centre the rotated footprint and solve for the root height clearing every hull vertex."""
    rot = quat_matrix(obj_quat)
    hull, footprint = _banana_geometry(obj_quat.device, obj_quat.dtype)
    centre = rot @ footprint
    xy = fixture_pos[:, :2] - centre[:, :2]
    with torch.no_grad():
        points = hull @ rot.mT
        radius = (points[..., :2] + xy[:, None] - fixture_pos[:, None, :2]).norm(dim=-1)
        lowest = (_banana_surface(radius) - points[..., 2]).argmax(-1)
    point = (rot @ hull[lowest].unsqueeze(-1)).squeeze(-1)
    radius = (point[..., :2] + xy - fixture_pos[:, :2]).norm(dim=-1)
    z = fixture_pos[:, 2] + (_banana_surface(radius) - point[..., 2] + banana.PLACE_GAP)
    return torch.cat((xy, z[:, None]), -1), None


def banana_success_margins(obj_pos, fixture_pos, linear_vel, angular_vel):
    offset = obj_pos - fixture_pos
    return dict(
        xy=banana.XY_TOLERANCE - offset[:, :2].norm(dim=-1),
        above=offset[:, 2] - banana.HEIGHT_RANGE[0],
        below=banana.HEIGHT_RANGE[1] - offset[:, 2],
        **_rest_margins(linear_vel, angular_vel),
    )


def banana_success_geometry(obj_pos, fixture_pos, linear_vel, angular_vel):
    return _simple_geometry(banana_success_margins(obj_pos, fixture_pos, linear_vel, angular_vel))


def banana_surface_gap(obj_pos, obj_quat, fixture_pos, fixture_quat):
    """Minimum hull-sample discrepancy from the finite plate surface, in metres."""
    rot = quat_matrix(obj_quat)
    hull, _ = _banana_geometry(obj_quat.device, obj_quat.dtype)
    fixture_rot = quat_matrix(fixture_quat)
    delta = obj_pos - fixture_pos

    def surface_distance(points):
        r = points[..., :2].norm(dim=-1)
        return torch.maximum((points[..., 2] - _banana_surface(r)).abs(), r - banana.RIM_R)

    with torch.no_grad():
        points = (delta[:, None] + hull @ rot.mT) @ fixture_rot
        nearest = surface_distance(points).argmin(-1)
    point = delta + (rot @ hull[nearest].unsqueeze(-1)).squeeze(-1)
    return surface_distance((fixture_rot.mT @ point.unsqueeze(-1)).squeeze(-1))


def banana_contact_margins(obj_pos, obj_quat, fixture_pos, fixture_quat, pads):
    """Vertex proximity to the finite plate floor/rim profile; collision history is unobserved."""
    gap = banana_surface_gap(obj_pos, obj_quat, fixture_pos, fixture_quat)
    released = (
        _minimum_piece_gap(
            pads, (obj_pos, quat_matrix(obj_quat)), part_boxes_on("banana", "banana", obj_pos)
        )
        - 0.001
    )
    return dict(supported=0.001 - gap, released=released)


def contact_flags(margins):
    """Hard support and release from their signed margins for the three free-object tasks."""
    return {"released": margins["released"] > 0, "supported": margins["supported"] >= 0}


def hinge_transport(angle_error):
    """Ungated transport kernel, with angular distance and both scales in radians."""
    d = angle_error.abs()
    return 0.5 * ((1 - (d / 0.5).tanh()) + (1 - (d / 0.05).tanh()))


def shelf_grasp_pose(obj_pos, fixture_pos):
    """Select the rim pinch perpendicular to the base–bowl line and farther from the shelf."""
    radial = safe_atan2(obj_pos[:, 1], obj_pos[:, 0]) + torch.pi / 2
    toward_shelf = (fixture_pos[:, :2] - obj_pos[:, :2]) * torch.stack(
        (radial.cos(), radial.sin()), -1
    )
    radial = torch.where(toward_shelf.sum(-1) > 0, radial + torch.pi, radial)
    rim_dist = shelf_task.RIM_R - shelf_task.WALL / 2
    xy = obj_pos[:, :2] + rim_dist * torch.stack((radial.cos(), radial.sin()), -1)
    z = obj_pos[:, 2:] + shelf_task.BOWL_H - shelf_task.GRASP_DEPTH
    return torch.cat((xy, z), -1), top_down(fold_yaw(radial - torch.pi / 2, torch.pi))


def shelf_goal(obj_quat, fixture_pos, fixture_quat):
    """Centre the tilted bowl's lowest foot-ring sample 4 mm above the top board."""
    top = fixture_pos.new_tensor((shelf_task.TOP_X, 0.0, shelf_task.TOP_Z))
    landing = fixture_pos + quat_matrix(fixture_quat) @ top
    # Keep the expert's 24 finite samples, including their dependence on current bowl yaw.
    angles = torch.linspace(0, 2 * torch.pi, 25, dtype=obj_quat.dtype, device=obj_quat.device)[:-1]
    foot = (
        torch.stack((angles.cos(), angles.sin(), torch.zeros_like(angles)), -1) * shelf_task.FOOT_R
    )
    lowest = (foot @ quat_matrix(obj_quat).transpose(-1, -2))[..., 2].amin(-1)
    z = landing[:, 2] + (shelf_task.PLACE_GAP - lowest)
    return torch.cat((landing[:, :2], z[:, None]), -1), None


def shelf_success_margins(obj_pos, obj_quat, fixture_pos, fixture_quat, linear_vel, angular_vel):
    """Native shelf-frame footprint, height, world-upright and speed margins."""
    w, x, y, z = fixture_quat.unbind(-1)
    yaw = safe_atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    delta = obj_pos - fixture_pos
    local_x = yaw.cos() * delta[:, 0] + yaw.sin() * delta[:, 1]
    local_y = -yaw.sin() * delta[:, 0] + yaw.cos() * delta[:, 1]
    upright = 1 - 2 * (obj_quat[:, 1].square() + obj_quat[:, 2].square())
    return dict(
        x=shelf_task.TOP_SIZE[0] / 2 - (local_x - shelf_task.TOP_X).abs(),
        y=shelf_task.TOP_SIZE[1] / 2 - local_y.abs(),
        height=shelf_task.HEIGHT_TOL - (delta[:, 2] - shelf_task.TOP_Z).abs(),
        upright=upright - shelf_task.TILT_COS,
        **_rest_margins(linear_vel, angular_vel),
    )


def shelf_success_geometry(obj_pos, obj_quat, fixture_pos, fixture_quat, linear_vel, angular_vel):
    margins = shelf_success_margins(
        obj_pos, obj_quat, fixture_pos, fixture_quat, linear_vel, angular_vel
    )
    return {key: m > 0 if key in ("x", "y") else m >= 0 for key, m in margins.items()}


def shelf_contact_margins(obj_pos, obj_quat, fixture_pos, fixture_quat, pads):
    """Proximity of the whole bowl to the whole shelf, and clearance from the two pad pairs."""
    bowl = part_boxes_on("shelf_place", "bowl", obj_pos)
    shelf = part_boxes_on("shelf_place", "shelf", fixture_pos)
    centre, half, local_rot = shelf
    fixture_rot = quat_matrix(fixture_quat)
    solid = (
        fixture_pos[:, None] + centre @ fixture_rot.transpose(-1, -2),
        fixture_rot[:, None] @ local_rot,
        half,
    )
    pose = obj_pos, quat_matrix(obj_quat)
    shelf_gap = _minimum_piece_gap(solid, pose, bowl)
    pad_gap = _minimum_piece_gap(pads, pose, bowl)
    return dict(supported=0.001 - shelf_gap, released=pad_gap - 0.001)


def knob_key_frame(fixture_pos, fixture_quat, hinge_q):
    """Knob (hinge child) frame in the base frame; positive travel rotates about fixture +z."""
    base = quat_matrix(fixture_quat)
    position = fixture_pos + base @ fixture_pos.new_tensor((0, 0, knob_task.HINGE_Z))
    return position, base @ rotation_z(hinge_q)


def knob_stripe_pose(fixture_pos, fixture_quat, hinge_q):
    """Pose of the stripe's collision box, whose local +x points from the axis toward the rim."""
    position, rotation = knob_key_frame(fixture_pos, fixture_quat, hinge_q)
    centre, _, local_rot = part_boxes_on("knob_turn", "stripe", fixture_pos)
    return position + rotation @ centre[0], rotation @ local_rot[0]


def _knob_wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def knob_goal_angle(fixture_pos):
    """World goal angle from the knob's axis to the robot base axis (in the horizontal plane)."""
    return safe_atan2(-fixture_pos[..., 1], -fixture_pos[..., 0])


def knob_angle_error(fixture_pos, fixture_quat, hinge_q):
    """Shortest signed turn to the goal; randomized fixture quaternions represent pure yaw."""
    base_yaw = 2 * safe_atan2(fixture_quat[..., 3], fixture_quat[..., 0])
    stripe_yaw = _knob_wrap(base_yaw + _knob_wrap(hinge_q))
    return _knob_wrap(knob_goal_angle(fixture_pos) - stripe_yaw)


def knob_goal(fixture_pos, fixture_quat, hinge_q):
    """Nearest unwrapped target hinge angle [rad] and the unit stripe direction [base axes]."""
    angle = knob_goal_angle(fixture_pos)
    direction = torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)), -1)
    return hinge_q + knob_angle_error(fixture_pos, fixture_quat, hinge_q), direction


def knob_grasp_pose(fixture_pos, fixture_quat, hinge_q):
    """Expert pinch at the axis; the TCP yaw is pre-wound by half of the live signed turn."""
    axis, _ = knob_key_frame(fixture_pos, fixture_quat, hinge_q)
    height = knob_task.KNOB_HEIGHT - knob_task.GRASP_DEPTH
    return axis + axis.new_tensor((0, 0, height)), top_down(
        -knob_angle_error(fixture_pos, fixture_quat, hinge_q) / 2
    )


def knob_planned_turn(latched_grasp_rot, angle_error):
    """Amount the expert latches on entering turn, preserving its pre-wound direction near ±pi."""
    planned = -2 * _knob_wrap(yaw_of(latched_grasp_rot) - math.pi)
    return planned + _knob_wrap(angle_error - planned)


def knob_transport(fixture_pos, fixture_quat, hinge_q):
    return hinge_transport(knob_angle_error(fixture_pos, fixture_quat, hinge_q))


def knob_success_margins(fixture_pos, fixture_quat, hinge_q, hinge_dq):
    return dict(
        on_mark=knob_task.TOLERANCE - knob_angle_error(fixture_pos, fixture_quat, hinge_q).abs(),
        still=knob_task.STILL - hinge_dq.abs(),
    )


def knob_success_geometry(fixture_pos, fixture_quat, hinge_q, hinge_dq):
    return {
        name: margin >= 0
        for name, margin in knob_success_margins(
            fixture_pos, fixture_quat, hinge_q, hinge_dq
        ).items()
    }


@cache
@torch.compiler.assume_constant_result
@torch.inference_mode(False)
def _knob_profile(device, dtype):
    """Outer radial profile of the task's collision mesh; each slice is a coaxial circle."""
    part = knob_task.PARTS["knob"]
    path = part["folder"] / part["colliders"][0]["file"]
    vertices = np.asarray(trimesh.load_mesh(path, process=False).vertices) * 0.001
    z = np.unique(vertices[:, 2])
    radii = [np.linalg.norm(vertices[vertices[:, 2] == height, :2], axis=-1).max() for height in z]
    return torch.as_tensor(z, device=device, dtype=dtype), torch.as_tensor(
        radii, device=device, dtype=dtype
    )


def _radial_face_gaps(pads, key_frame, profile):
    """Project a solid of revolution onto each pad normal using its radius at each axial slice."""
    pad_pos, pad_rot, pad_half = pads
    obj_pos, obj_rot = key_frame
    z, radius = profile
    probe = pad_rot.transpose(-1, -2)
    axes = probe @ obj_rot[:, None]  # pad face normals expressed in the profile frame
    centre = (probe @ (pad_pos - obj_pos[:, None]).unsqueeze(-1)).squeeze(-1)
    axial = axes[..., 2:3] * z
    radial = axes[..., :2].norm(dim=-1, keepdim=True) * radius
    upper = (axial + radial).amax(-1)
    lower = (axial - radial).amin(-1)
    return torch.maximum(centre - pad_half - upper, lower - centre - pad_half).amax(-1)


def _cylinder_gaps(pads, pose, boxes):
    """Refine a single cylinder's enclosing-box gap using its actual radius on the pad face axes."""
    pos, rot = pose
    centre, half, local_rot = boxes
    cylinder = pos + rot @ centre[0], rot @ local_rot[0]
    z = torch.stack((-half[0, 2], half[0, 2]))
    radial = _radial_face_gaps(pads, cylinder, (z, half[0, 0].expand(2)))
    return torch.maximum(pad_gaps_at_pose(pads, pose, boxes), radial)


def knob_grip_gaps(knob, probes):
    """Per-probe gap to the moving grip, including the skirt, in metres."""
    position, _ = knob
    grip_boxes = part_boxes_on("knob_turn", "knob", position)
    profile = _knob_profile(position.device, position.dtype)
    return torch.maximum(
        pad_gaps_at_pose(probes, knob, grip_boxes), _radial_face_gaps(probes, knob, profile)
    )


def knob_release_margin(fixture_pos, fixture_quat, hinge_q, pads, grip_mesh_gaps=None):
    """Signed 1 mm clearance of all supplied probes from the fixed and turning fixture parts."""
    base = (fixture_pos, quat_matrix(fixture_quat))
    knob = knob_key_frame(fixture_pos, fixture_quat, hinge_q)
    base_boxes = part_boxes_on("knob_turn", "base", fixture_pos)
    block_boxes = tuple(t[:1] for t in base_boxes)
    collar_boxes = tuple(t[1:] for t in base_boxes)
    block = pad_gaps_at_pose(pads, base, block_boxes)
    collar = _cylinder_gaps(pads, base, collar_boxes)
    grip = knob_grip_gaps(knob, pads)
    if grip_mesh_gaps is not None:
        grip = torch.maximum(grip, grip_mesh_gaps)
    stripe = pad_gaps_at_pose(pads, knob, part_boxes_on("knob_turn", "stripe", fixture_pos))
    return torch.stack((block, collar, grip, stripe)).amin(dim=(0, -1)) - 0.001


def door_body_pose(fixture_pos, fixture_quat, hinge_q):
    """Door body frame. Its origin is the hinge and a positive joint angle rotates about cabinet -z."""
    cabinet = quat_matrix(fixture_quat)
    hinge = fixture_pos + cabinet @ fixture_pos.new_tensor(door_task.HINGE)
    return hinge, cabinet @ rotation_z(-hinge_q)


def door_key_frame(fixture_pos, fixture_quat, hinge_q):
    """Centre and orientation of the vertical part of the pull; the other handle colliders are its returns."""
    position, rotation = door_body_pose(fixture_pos, fixture_quat, hinge_q)
    bar = door_task.PARTS["handle"]["colliders"][0]
    return (
        position + rotation @ position.new_tensor(bar["pos"]),
        rotation @ quat_matrix(position.new_tensor(bar["quat"])),
    )


def door_grasp_pose(fixture_pos, fixture_quat, hinge_q):
    """Expert's TCP, outward from the pull bar and below its upper return, with jaw yaw nearest home."""
    hinge, rotation = door_body_pose(fixture_pos, fixture_quat, hinge_q)
    offset = hinge.new_tensor((*door_task.GRASP_BAR, door_task.GRASP_Z))
    return hinge + rotation @ offset, top_down(fold_yaw(yaw_of(rotation), math.pi))


def door_swing_angle(hinge_q):
    """Remaining signed rotation about world +z in the upright native scene, latched at swing entry."""
    return -(door_task.EXPERT_ANGLE - hinge_q)


def door_goal_q(hinge_q):
    """Target hinge coordinate in radians, one value per world."""
    return torch.full_like(hinge_q, door_task.EXPERT_ANGLE)


def door_goal(fixture_pos, fixture_quat, hinge_q):
    """Pull-bar pose for the expert's 45-degree hinge target, independent of the current swing angle."""
    return door_key_frame(fixture_pos, fixture_quat, door_goal_q(hinge_q))


def door_transport(hinge_q):
    """Hinge progress reward from the angular distance to the expert's endpoint."""
    return hinge_transport(door_swing_angle(hinge_q))


def door_success_margins(hinge_q, hinge_dq):
    """Positive on the native open and still side of each threshold, in rad and rad/s."""
    return {"open": hinge_q - door_task.SUCCESS_ANGLE, "still": 0.1 - hinge_dq.abs()}


def door_success_geometry(hinge_q, hinge_dq):
    return {name: value >= 0 for name, value in door_success_margins(hinge_q, hinge_dq).items()}


@cache
@torch.compiler.assume_constant_result
@torch.inference_mode(False)
def _door_boxes(parts, device, dtype):
    boxes = [_boxes_on("door_open", name, device, dtype) for name in parts]
    return tuple(torch.cat(items) for items in zip(*boxes, strict=True))


def door_contact_margins(fixture_pos, fixture_quat, hinge_q, pads, mesh_bounds=None):
    """Minimum probe clearance against fixed cabinet parts and the hinged door frame and handle."""
    body = door_body_pose(fixture_pos, fixture_quat, hinge_q)
    cabinet = fixture_pos, quat_matrix(fixture_quat)
    fixed = pad_gaps_at_pose(
        pads, cabinet, _door_boxes(("carcass", "display"), fixture_pos.device, fixture_pos.dtype)
    )
    dial = _cylinder_gaps(pads, cabinet, part_boxes_on("door_open", "dial", fixture_pos))
    moving = _door_boxes(("door", "handle"), fixture_pos.device, fixture_pos.dtype)
    hull_gaps = None
    if mesh_bounds is not None:
        # All seven moving boxes are aligned with the door. Project the mesh
        # only once; each box still has its own centre, extents and clearance.
        lower, upper = mesh_bounds
        centre, half, _ = moving
        hull_gaps = (
            torch.maximum(lower.unsqueeze(-2) - centre, centre - upper.unsqueeze(-2)) - half
        ).amax(-1)
    swung = pad_gaps_at_pose(pads, body, moving, hull_gaps)
    return {"released": torch.stack((fixed, dial, swung)).amin(dim=(0, -1)) - 0.001}


def door_contact_surrogates(fixture_pos, fixture_quat, hinge_q, pads):
    return {
        "released": door_contact_margins(fixture_pos, fixture_quat, hinge_q, pads)["released"] > 0
    }
