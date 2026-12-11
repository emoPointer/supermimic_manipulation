"""Shared gripper geometry, separation and reward gates for KUKA imagination.

Use part_boxes(task, part) once to read the compiled colliders. Tensor calculations
use iiwa_link_0, metres, radians and wxyz. Native task predicates live in clab.tasks.
"""

from functools import cache
from importlib.resources import files

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.env.parts import COLLISION_GROUP, add_part, load_parts
from clab.env.task import REST_ANGULAR, REST_LINEAR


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


def imagined_grasp_angle(tcp_rot, grasp_rot):
    """Angle to the nearest of the two equivalent jaw orientations."""
    delta = tcp_rot.mT @ grasp_rot
    # The larger trace yields the shorter rotation. Select the jaw orientation
    # before atan2 so compiled backward never traverses the unused half-turn.
    xy_trace = delta[:, 0, 0] + delta[:, 1, 1]
    flip = torch.where(xy_trace < 0, -1.0, 1.0)
    skew = torch.stack((
        flip * delta[:, 2, 1] - delta[:, 1, 2],
        delta[:, 0, 2] - flip * delta[:, 2, 0],
        flip * (delta[:, 1, 0] - delta[:, 0, 1]),
    ), -1)
    return safe_atan2(skew.norm(dim=-1), xy_trace.abs() + delta[:, 2, 2] - 1)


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


def pad_pinch_segment(pads):
    """Span between the proximal and distal ends of the opposing pad midline."""
    centres, rotations, half_sizes = pads
    offsets = rotations[..., 2] * half_sizes[:, 2, None]
    proximal = (centres[:, 1::2] - offsets[:, 1::2]).mean(1)
    distal = (centres[:, ::2] + offsets[:, ::2]).mean(1)
    return proximal, distal


def pad_segment_overlap(start, end, pose, boxes):
    """Longest overlap in metres between a pinch segment and any solid piece."""
    obj, rotation = pose
    centres, half, axes = boxes
    inverse = (rotation[:, None] @ axes).mT
    relative = start[:, None] - (obj[:, None] + centres @ rotation.mT)
    local = (inverse @ relative.unsqueeze(-1)).squeeze(-1)
    span = (inverse @ (end - start)[:, None, :, None]).squeeze(-1)
    parallel = span.abs() < 1e-8
    divisor = torch.where(parallel, 1.0, span)
    lo, hi = (-half - local) / divisor, (half - local) / divisor
    entry = torch.where(parallel, -torch.inf, torch.minimum(lo, hi)).amax(-1).clamp(0, 1)
    exit = torch.where(parallel, torch.inf, torch.maximum(lo, hi)).amin(-1).clamp(0, 1)
    outside = (parallel & (local.abs() > half)).any(-1)
    overlap = (exit - entry) * (end - start).norm(dim=-1, keepdim=True)
    return torch.where(outside, -overlap.abs(), overlap).amax(-1)


def pad_gaps(pads, obj_pos, obj_quat, boxes):
    return pad_gaps_at_pose(pads, (obj_pos, quat_matrix(obj_quat)), boxes)


def pad_gaps_at_pose(pads, pose, boxes, mesh_face_gaps=None, *, aligned=False):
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
    if pad_pos.shape[1] * half.shape[0] > 32:
        # Keep the 15-axis SAT tape for just one piece per probe across the rollout.
        with torch.no_grad():
            distances = []
            inv = pad_rot.mT[:, :, None]
            for k in range(0, half.shape[0], 8):
                chunk = slice(k, k + 8)
                axes = rot[:, None] if aligned else rot[:, None] @ local_rot[chunk]
                offset = centres[:, None, chunk] - pad_pos[:, :, None]
                delta = (inv @ offset.unsqueeze(-1)).squeeze(-1)
                gap = _obb_pair_gap(delta, inv @ axes[:, None], pad_half[:, None], half[chunk])
                if mesh_face_gaps is not None:
                    gap = torch.maximum(gap, mesh_face_gaps[..., chunk])
                distances.append(gap)
            piece = torch.cat(distances, dim=-1).argmin(-1)

        row = torch.arange(obj_pos.shape[0], device=obj_pos.device)[:, None]
        selected = centres[row, piece]
        axes = rot[:, None] if aligned else rot[:, None] @ local_rot[piece]
        delta = (pad_rot.mT @ (selected - pad_pos).unsqueeze(-1)).squeeze(-1)
        gap = _obb_pair_gap(delta, pad_rot.mT @ axes, pad_half, half[piece])
        if mesh_face_gaps is not None:
            gap = torch.maximum(gap, mesh_face_gaps.gather(-1, piece[..., None]).squeeze(-1))
        return gap

    # With identity local rotations, all pieces share the same 15 SAT axes.
    part_rot = rot[:, None] if aligned else rot[:, None] @ local_rot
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


def _rest_margins(linear_vel, angular_vel):
    return {
        "linear_slow": REST_LINEAR - linear_vel.norm(dim=-1),
        "angular_slow": REST_ANGULAR - angular_vel.norm(dim=-1),
    }


def _simple_geometry(margins):
    return {
        key: margin >= 0 if key.endswith("_slow") else margin > 0 for key, margin in margins.items()
    }


def contact_flags(margins):
    """Hard support and release from their signed margins for the three free-object tasks."""
    return {"released": margins["released"] > 0, "supported": margins["supported"] >= 0}


def distance_reward(distance):
    """Two-scale reach or transport reward for a nonnegative distance in metres."""
    return 1 - 0.5 * (torch.tanh(distance / 0.5) + torch.tanh(distance / 0.05))


def hinge_transport(angle_error):
    """Ungated transport kernel, with angular distance and both scales in radians."""
    d = angle_error.abs()
    return 0.5 * ((1 - (d / 0.5).tanh()) + (1 - (d / 0.05).tanh()))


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
