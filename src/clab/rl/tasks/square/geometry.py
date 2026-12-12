"""Square expert targets, assembly margins and contact proxies for imagination.

Use `square_grasp_pose(nut_p, nut_q, peg_p, peg_q)` for the live handle pinch.
Poses use iiwa_link_0, metres, wxyz quaternions and local-to-base rotations.
The simulator owns contact forces and the native success event.
"""

import math

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from clab.cell.workspace import TABLE_Z
from clab.expert import fold_yaw, top_down
from clab.rl.task_geometry import (
    pad_gaps_at_pose,
    pad_pinch_segment,
    pad_segment_overlap,
    part_boxes_on,
    quat_matrix,
    straight_through_gate,
    yaw_of,
)
from clab.tasks.square import geometry as nut
from clab.tasks.square import task


def square_grasp_pose(nut_p, nut_q, peg_p, peg_q):
    """Top-down handle pinch, pre-wound for the nearest reachable quarter-turn alignment.

    The two jaw-exchange frames from `clab.rl.task_geometry.grasp_symmetries` pinch
    the same exposed handle. A quarter turn about the nut centre moves that handle.
    The expert latches its selected turn on settle entry; dense reaching uses the live poses.
    """
    rotation = quat_matrix(nut_q)
    yaw = yaw_of(rotation)
    turns = yaw_of(quat_matrix(peg_q))[:, None] - yaw[:, None]
    turns = fold_yaw(turns + nut_p.new_tensor((0, 1, 2, 3)) * torch.pi / 2, 2 * torch.pi)
    final_yaw = yaw[:, None] + turns
    xy = peg_p[:, None, :2] + task.HANDLE_X * torch.stack((final_yaw.cos(), final_yaw.sin()), -1)
    reach = xy.norm(dim=-1)
    out = (reach > task.MAX_PLACE_R) | (reach < task.MIN_PLACE_R) | (xy[..., 0] < task.MIN_PLACE_X)
    turn = turns.gather(1, (turns.abs() + 10.0 * out).argmin(-1, keepdim=True)).squeeze(-1)
    point = torch.cat(
        (nut_p[:, :2] + rotation[:, :2, 0] * task.HANDLE_X, nut_p[:, 2:] + task.GRASP_HEIGHT), -1
    )
    return point, top_down(fold_yaw(yaw + turn / 2, torch.pi) - turn / 2)


def square_goal(peg_p):
    """Expert release target for the nut root, 3 mm above the seat along base z."""
    return peg_p + peg_p.new_tensor((0, 0, nut.NUT_SEATED_OFFSET + task.SEAT_DROP)), None


def square_success_margins(
    nut_p, nut_q, peg_p, peg_q, *,
    lower_axial_tolerance=None, height_tolerance=None, max_tilt_degrees=None,
):
    """Threading, seated-height and two-sided tilt margins with native defaults.

    Intersect each rod edge with both slab faces in the nut frame. The end tolerance
    applies along the rod only. The opening excludes its boundary; the endpoints,
    seated-height tolerance and tilt limit include theirs. Tilt is a cosine margin,
    all other margins are metres.
    """
    if lower_axial_tolerance is None:
        lower_axial_tolerance = task.CRITERIA.max_penetration
    if height_tolerance is None:
        height_tolerance = task.CRITERIA.seated_height_tolerance
    if max_tilt_degrees is None:
        max_tilt_degrees = task.CRITERIA.max_tilt_degrees
    corners = nut_p.new_tensor(((-1, -1), (-1, 1), (1, -1), (1, 1))) * nut.PEG_HALF_WIDTH
    z = corners.new_full((4, 1), nut.PEG_HALF_HEIGHT)
    ends = torch.stack((torch.cat((corners, -z), -1), torch.cat((corners, z), -1)), 1)
    ends = ends.expand(nut_p.shape[0], -1, -1, -1)
    peg_rot = peg_q[:, None, None].expand(-1, 4, 2, -1)
    nut_rot = nut_q[:, None, None].expand_as(peg_rot)
    world = peg_p[:, None, None] + quat_apply(peg_rot, ends)
    lower, upper = quat_apply_inverse(nut_rot, world - nut_p[:, None, None]).unbind(2)
    edge = upper - lower
    dz = edge[..., 2]
    # Same parallel-edge threshold and safe denominator as the native predicate.
    denominator = torch.where(dz.abs() > 1e-8, dz, 1.0)
    faces = nut_p.new_tensor((-nut.NUT_HALF_HEIGHT, nut.NUT_HALF_HEIGHT))
    fractions = (faces - lower[..., 2:3]) / denominator[..., None]
    # Fraction zero is the peg base even when the nut is upside down.
    span = denominator.abs()[..., None]
    lower_tol_f = lower_axial_tolerance / span
    upper_tol_f = task.CRITERIA.max_penetration / span
    axial = torch.minimum(fractions + lower_tol_f, (1 + upper_tol_f) - fractions)
    xy = lower[:, :, None, :2] + fractions[..., None] * edge[:, :, None, :2]
    relative = quat_apply_inverse(peg_q, nut_p - peg_p)
    normal = nut_p.new_tensor((0, 0, 1)).expand_as(nut_p)
    level = quat_apply_inverse(peg_q, quat_apply(nut_q, normal))[:, 2].abs()
    return {
        "thread_axis": dz.abs().amin(-1) - 1e-8,
        "thread_axial": (axial * span).amin(dim=(1, 2)),
        "thread_hole": nut.HOLE_HALF_WIDTH - xy.abs().amax(dim=(1, 2, 3)),
        "height": height_tolerance - (relative[:, 2] - nut.NUT_SEATED_OFFSET).abs(),
        "tilt": level - math.cos(math.radians(max_tilt_degrees)),
    }


def square_threaded(margins):
    """Apply the native strict hole and parallel boundaries and inclusive axial endpoints."""
    return (
        (margins["thread_axis"] > 0) & (margins["thread_axial"] >= 0) & (margins["thread_hole"] > 0)
    )


def square_success_geometry(nut_p, nut_q, peg_p, peg_q):
    margins = square_success_margins(nut_p, nut_q, peg_p, peg_q)
    return {
        "threaded": square_threaded(margins),
        "height": margins["height"] >= 0,
        "tilt": margins["tilt"] >= 0,
    }


def square_pad_grasp(pads, nut_p, nut_q):
    """Require the nut material to extend into the pinch and reach both pads."""
    pose = nut_p, quat_matrix(nut_q)
    boxes = part_boxes_on("square", "nut", nut_p)
    depth = pad_segment_overlap(*pad_pinch_segment(pads), pose, boxes)
    gaps = pad_gaps_at_pose(pads, pose, boxes)
    gap = gaps.reshape(-1, 2, 2).amin(-1).amax(-1)
    return (
        straight_through_gate(depth > 0.001, depth - 0.001, 0.002)
        * straight_through_gate(gap <= 0.002, 0.002 - gap, 0.002)
    )


def square_contact_margins(nut_p, nut_q, peg_p, peg_q, hand, *, max_penetration=None):
    """Proxy margins for base support, peg/table penetration and moving-finger release.

    Within the table workspace, the nut's lowest collision vertex determines its
    table gap. A base gap within 1 mm approximates the native force-bearing contact.
    The mesh hulls tighten the eight finger OBBs on the shared nut-face axes;
    each of the four pad boxes and each of the five nut pieces is tested separately.
    """
    if max_penetration is None:
        max_penetration = task.CRITERIA.max_penetration
    nut_r, peg_r = quat_matrix(nut_q), quat_matrix(peg_q)
    boxes = part_boxes_on("square", "nut", nut_p)
    centre, half, _ = boxes
    pc, ph, pr = part_boxes_on("square", "peg", peg_p)
    peg_boxes = peg_p[:, None] + pc @ peg_r.mT, peg_r[:, None] @ pr, ph
    peg_gap = pad_gaps_at_pose(peg_boxes, (nut_p, nut_r), boxes, aligned=True)
    z = nut_r[:, None, 2, :]
    table_gap = (nut_p[:, 2:3] + (z * centre - z.abs() * half).sum(-1)).amin(-1) - TABLE_Z
    lower, upper = hand.mesh_bounds_on_axes(nut_p, nut_r)
    hull_gaps = (
        torch.maximum(lower.unsqueeze(-2) - centre, centre - upper.unsqueeze(-2)) - half
    ).amax(-1)
    hand_gap = pad_gaps_at_pose(
        hand.collision_boxes(), (nut_p, nut_r), boxes, hull_gaps, aligned=True
    ).amin(-1)
    return {
        "supported": 0.001 - peg_gap[:, 0],
        "no_penetration": max_penetration + torch.minimum(peg_gap.amin(-1), table_gap),
        "released": hand_gap - 0.001,
    }
