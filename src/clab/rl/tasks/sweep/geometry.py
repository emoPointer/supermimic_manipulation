"""Sweep geometry for actor frames and imagined grasp, placement and clearance.

Call placement(cubes, rotations, square, axes) in iiwa_link_0, metres and
rotation matrices. The native task owns contact sensing and success.
"""

import torch
from torch.nn.functional import normalize

from clab.cell.workspace import TABLE_Z
from clab.expert import fold_yaw, top_down
from clab.rl.kuka_mdp import _pose_in, rotation_vector
from clab.rl.task_geometry import (
    distance_reward,
    imagined_grasp_angle,
    pad_gaps_at_pose,
    pad_pinch_segment,
    pad_segment_overlap,
    part_boxes_on,
    straight_through_gate,
    yaw_of,
)
from clab.tasks.sweep import task


def cube_frame(cubes, rotations, broom, broom_R, square, square_R):
    relative = [
        _pose_in(cubes, rotations, p[:, None], R[:, None])
        for p, R in ((square, square_R), (broom, broom_R))
    ]
    return torch.cat(relative, -1).flatten(1)


def grasp_pose(broom, rotation):
    grasp = broom + (task.HANDLE_TOP - task.GRASP_BELOW_TOP) * rotation[:, :, 2]
    return grasp, top_down(fold_yaw(yaw_of(rotation) - torch.pi / 2, torch.pi))


def handle_grasp(pads, broom, rotation):
    handle = tuple(v[2:] for v in part_boxes_on("sweep", "broom", broom))
    pose = broom, rotation
    depth = pad_segment_overlap(*pad_pinch_segment(pads), pose, handle)
    between = straight_through_gate(depth > 0.001, depth - 0.001, 0.002)
    gaps = pad_gaps_at_pose(pads, pose, handle, aligned=True)
    gap = gaps.reshape(-1, 2, 2).amin(-1).amax(-1)
    return between * straight_through_gate(gap <= 0.002, 0.002 - gap, 0.002), between


def placement(cubes, rotations, square, axes):
    """Exact extrema of the eight corners via support along the two tape axes."""
    centre = (cubes - square[:, None]) @ axes[:, :, :2]
    radius = task.CUBE_HALF * (rotations.mT @ axes[:, None, :, :2]).abs().sum(-2)
    inside = task.SQUARE_INNER - (centre.abs() + radius).amax(-1)
    table = 0.010 - (cubes[..., 2] - TABLE_Z - task.CUBE_HALF).abs()
    return inside, table


def clearance(hand, broom, rotation, cubes, rotations):
    cube = part_boxes_on("sweep", "cube", broom)
    probes = cubes, rotations, cube[1].expand(len(task.CUBES), 3)
    tool = part_boxes_on("sweep", "broom", broom)
    broom_gap = pad_gaps_at_pose(probes, (broom, rotation), tool, aligned=True)
    fingers = hand.collision_boxes()
    hand_gap = []
    for p, R in zip(cubes.unbind(1), rotations.unbind(1), strict=True):
        hull = hand.mesh_gaps_on_box_axes(p, R, cube[1][0])
        gap = pad_gaps_at_pose(fingers, (p, R), cube, aligned=True)
        hand_gap.append(torch.maximum(gap, hull).amin(-1))
    return broom_gap.amin(-1), torch.stack(hand_gap, -1).amin(-1)


def progress(cubes, square):
    return distance_reward((cubes[..., :2] - square[:, None, :2]).norm(dim=-1)).mean(-1)


def approach(tcp, wrist, grasp, target):
    """Count the descent too, so drifting sideways cannot shorten the reach."""
    angle = imagined_grasp_angle(wrist, target)
    delta = grasp - tcp
    lateral = delta[:, :2].norm(dim=-1)
    lift = 0.06 * (1 - torch.exp(-((lateral / 0.04).square() + (angle / 0.35).square())))
    offset = torch.cat((delta[:, :2], delta[:, 2:] + lift[:, None]), 1)
    reach = 0.5 * (distance_reward(offset.norm(dim=1) + lift) + distance_reward(0.15 * angle))
    return reach, offset, angle


def grasp_turn(wrist, target):
    """Choose the same jaw symmetry as imagined_grasp_angle."""
    xy = target[:, :, :2]
    opposite = (xy * wrist[:, :, :2]).sum((1, 2)) < 0
    nearest = torch.where(opposite[:, None, None], -xy, xy)
    return rotation_vector(torch.cat((nearest, target[:, :, 2:]), 2) @ wrist.mT)


def entry(inside):
    """Fraction of the band from 5 mm outside to the expert's 5 mm inset."""
    return (0.5 + 0.5 * inside / task.INSIDE_MARGIN).clamp(0, 1)


def stroke(broom, rotation, cubes, square, inside):
    """Bristle displacement (m), world turn (rad), push mask and path score."""
    height = broom[:, 2] - TABLE_Z
    # Keep a cube already in front of the teeth as it overtakes the next
    # farthest cube. Moving the cube itself must not improve the aiming score.
    with torch.no_grad():
        delta = cubes[..., :2] - square[:, None, :2]
        outward = normalize(delta, dim=-1)
        relative = broom[:, None, :2] - cubes[..., :2]
        along = (relative * outward).sum(-1)
        lateral = (relative - along[..., None] * outward).norm(dim=-1)
        face = (rotation[:, None, :2, 1] * outward).sum(-1)
        # Leave room to lower. Once down, the model can lag the real cube
        # by a full half-width. Keep pushing only while still on the outer side.
        low = height[:, None] < 0.010
        clearance = torch.where(low, 0.0, task.COMB_HALF)
        behind = (along > clearance) & (along < 0.060) & (lateral < task.CUBE_HALF)
        lined_up = behind & (face.abs() > 0.98)
        # Finish a push a few mm inside the tape, but never return for a
        # marginally seated cube once the head has moved away.
        engaged = lined_up & low
        remaining = (inside < 0) | (engaged & (inside < task.INSIDE_MARGIN))
        priority = delta.norm(dim=-1) + lined_up
        index = priority.masked_fill(~remaining, -1).argmax(1)
        row = torch.arange(len(broom), device=broom.device), index
        active = remaining.any(1)
        order = priority.argsort(dim=1, descending=True)
        offset = task.CUBE_RADIUS + task.COMB_HALF + task.STANDOFF[0]
        start = cubes[..., :2] + offset * outward
        end = square[:, None, :2] + (task.GOAL_R + task.CUBE_HALF + task.COMB_HALF) * outward
        # Either long face can push. Keep the bristles level with the table.
        normal = torch.where((face < 0)[..., None], -outward, outward)
        zero = torch.zeros_like(face)
        x, y = normal.unbind(-1)
        target = torch.stack((y, x, zero, -x, y, zero, zero, zero, zero + 1), -1)

    turn = rotation_vector(target.unflatten(-1, (3, 3)) @ rotation[:, None].mT)
    xy = torch.where(engaged[..., None], end, start) - broom[:, None, :2]
    dz = torch.where(lined_up, task.SWEEP_GAP, task.CARRY) - height[:, None]
    # Include the unfinished descent and stroke before the waypoint switches.
    # Once down, the target stays at the end of the stroke, never behind the head.
    travel = xy.norm(dim=-1) + task.HEAD_HALF[0] * turn.norm(dim=-1)
    travel = travel + (~engaged) * (end - start).norm(dim=-1)
    path = dz.abs() + travel + (~lined_up) * (task.CARRY - task.SWEEP_GAP)
    # Fade from this stroke to the next across the tape, without a score
    # jump at either edge. Only the command needs one discrete target.
    lift = task.CARRY - height
    guide = distance_reward(lift.abs())
    scores = distance_reward(path).gather(1, order)
    swept = entry(inside).gather(1, order)
    for i in reversed(range(len(task.CUBES))):
        guide = torch.lerp(scores[:, i], guide, swept[:, i])
    move_z = torch.where(active, dz[row], lift)
    move = torch.cat((xy[row] * active[:, None], move_z[:, None]), 1)
    return move, turn[row] * active[:, None], engaged[row] & active, guide
