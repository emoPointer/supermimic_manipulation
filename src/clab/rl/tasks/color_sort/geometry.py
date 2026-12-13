"""Color-matched poses, pinches and tray contacts in iiwa_link_0 (SI, wxyz).

Use grasp_pose(cube, rotation) with matrix axes. The expert owns the grasp
height and tray dimensions. Only imagination infers contact from geometry.
"""

import torch

from clab.expert import fold_yaw, top_down
from clab.rl.kuka_mdp import _pose_in
from clab.rl.task_geometry import (
    imagined_grasp_angle,
    pad_gaps_at_pose,
    pad_pinch_segment,
    pad_segment_overlap,
    part_boxes_on,
    straight_through_gate,
    yaw_of,
)
from clab.tasks.color_sort import task

HEIGHT = task.TRAY_FLOOR + task.CUBE_HALF


def pair_frame(pair, tcp):
    cube, rotation, tray, basis = pair
    return torch.cat(
        (
            _pose_in(cube, rotation, tray, basis),
            _pose_in(cube, rotation, *tcp),
            _pose_in(tray, basis, *tcp),
        ),
        -1,
    )


def grasp_pose(cube, rotation):
    yaw = fold_yaw(yaw_of(rotation), torch.pi / 2)
    return cube + cube.new_tensor((0, 0, task.GRASP_HEIGHT)), top_down(yaw)


def offset(pair):
    cube, _, tray, basis = pair
    local = ((cube - tray).unsqueeze(-1) * basis).sum(1)
    return local - cube.new_tensor((0, 0, HEIGHT))


def placed(error):
    margin = error.new_tensor((task.INNER_HALF, task.INNER_HALF, 0.01)) - error.abs()
    return straight_through_gate(margin > 0, margin, 0.005).prod(-1)


def active(pairs, tcp, held, landed):
    """Match the expert's planar nearest choice, locking a pinch until landing."""
    xy = torch.stack([pair[0][:, :2] for pair in pairs], 1)
    distance = (xy - tcp[:, None, :2]).norm(dim=-1)
    score = torch.where(held.detach().bool(), -1.0, distance.detach())
    available = ~landed.detach().bool()
    choice = torch.where(available, score, torch.inf).argmin(1)
    return available & (choice[:, None] == torch.arange(len(pairs), device=tcp.device))


def pinch(pads, pose):
    # All three prints share one centred 45 mm box.
    boxes = part_boxes_on("color_sort", "cube_red", pose[0])
    overlap = pad_segment_overlap(*pad_pinch_segment(pads), pose, boxes)
    between = straight_through_gate(overlap > 0.001, overlap - 0.001, 0.002)
    gap = pad_gaps_at_pose(pads, pose, boxes).reshape(-1, 2, 2).amin(-1).amax(-1)
    return between * straight_through_gate(gap <= 0.002, 0.002 - gap, 0.002), between


def contact_margins(hand, pair):
    cube, rotation, tray, basis = pair
    boxes = part_boxes_on("color_sort", "cube_red", cube)
    trays = part_boxes_on("color_sort", "tray_red", cube)
    solid = cube[:, None], rotation[:, None], boxes[1]
    support = pad_gaps_at_pose(solid, (tray, basis), trays, aligned=True).amin(-1)
    hull = hand.mesh_gaps_on_box_axes(cube, rotation, boxes[1][0])
    gaps = pad_gaps_at_pose(
        hand.collision_boxes(), (cube, rotation), boxes, hull[..., None], aligned=True
    )
    return 0.001 - support, gaps.amin(-1) - 0.001


def approach(tcp, wrist, grasp, target):
    """TCP error to a safe waypoint, remaining descent, and wrist error."""
    angle = imagined_grasp_angle(wrist, target)
    delta = tcp - grasp
    lateral = delta[:, :2].norm(dim=-1)
    lift = 0.08 * (1 - torch.exp(-((lateral / 0.04).square() + (angle / 0.35).square())))
    return _above(delta, lift), lift, angle


def carry(error):
    """Descend inside the tray's inscribed clearance, whatever the cube yaw."""
    clearance = task.INNER_HALF - 2**0.5 * task.CUBE_HALF
    lift = 0.08 * ((error[:, :2].norm(dim=-1) - clearance) / 0.04).clamp(0, 1)
    return _above(error, lift), lift


def _above(error, lift):
    return torch.cat((error[:, :2], error[:, 2:] - lift[:, None]), 1)
