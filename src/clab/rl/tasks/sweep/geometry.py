"""Sweep geometry for actor frames and imagined grasp, placement and clearance.

Call placement(cubes, rotations, square, axes) in iiwa_link_0, metres and
rotation matrices. The native task owns contact sensing and success.
"""

import torch
from torch.nn.functional import normalize

from clab.cell.workspace import TABLE_Z
from clab.expert import fold_yaw, top_down
from clab.rl.kuka_mdp import _pose_in
from clab.rl.task_geometry import (
    distance_reward,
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


def guidance(broom, cubes, square, inside):
    """Guide the head behind the farthest unswept cube, then lift above the cubes."""
    # Moving a cube away from the tape must never improve the guidance gradient.
    with torch.no_grad():
        delta = cubes[..., :2] - square[:, None, :2]
        distances = delta.norm(dim=-1).masked_fill(inside >= 0, -1)
        far = distances.argmax(-1)
        outward = delta.gather(1, far[:, None, None].expand(-1, 1, 2)).squeeze(1)
        offset = task.CUBE_RADIUS + task.COMB_HALF + task.STANDOFF[0]
        start = square[:, :2] + outward + offset * normalize(outward, dim=-1)
    height = broom[:, 2] - TABLE_Z
    error = torch.cat((broom[:, :2] - start, (height - task.SWEEP_GAP)[:, None]), -1)
    return distance_reward(
        torch.where((inside >= 0).all(-1), (height - task.CARRY).abs(), error.norm(dim=-1))
    )
