"""T-block expert targets and pinch geometry for tee_place imagination.

Use tee_grasp_pose(tee_p, tee_q, target_p, target_q) in iiwa_link_0, metres,
radians and wxyz. Native success and contact sensing belong to the task.
"""

import torch

from clab.expert import fold_yaw, top_down
from clab.rl.task_geometry import (
    pad_gaps_at_pose,
    pad_pinch_segment,
    pad_segment_overlap,
    part_boxes_on,
    quat_matrix,
    safe_atan2,
    straight_through_gate,
    yaw_of,
)
from clab.tasks.tee_place import task


def tee_grasp_pose(tee_p, tee_q, target_p, target_q):
    """Pre-wind the wrist for the full turn. Only the jaw frame has half-turn symmetry."""
    rotation = quat_matrix(tee_q)
    yaw = yaw_of(rotation)
    turn = fold_yaw(yaw_of(quat_matrix(target_q)) - yaw, 2 * torch.pi)
    wrist = fold_yaw(yaw - torch.pi / 2 + turn / 2, torch.pi) - turn / 2
    xy = tee_p[:, :2] + rotation[:, :2, 1] * task.GRASP_Y
    return torch.cat((xy, tee_p[:, 2:] + task.GRASP_HEIGHT), -1), top_down(wrist)


def tee_goal(target_p):
    return target_p + target_p.new_tensor((0, 0, task.PLACE_DROP)), None


def pose_errors(tee_p, tee_q, target_p, target_q):
    """Unsigned xy, full-circle yaw, upright tilt and table height errors."""
    delta = tee_p - target_p
    rotation = quat_matrix(tee_q)
    yaw = fold_yaw(yaw_of(rotation) - yaw_of(quat_matrix(target_q)), 2 * torch.pi)
    tilt = safe_atan2(rotation[:, :2, 2].norm(dim=-1), rotation[:, 2, 2])
    return delta[:, :2].norm(dim=-1), yaw.abs(), tilt, delta[:, 2]


def tee_pad_grasp(pads, tee_p, tee_q):
    """Only the stem (second box) can validate the expert pinch."""
    pose = tee_p, quat_matrix(tee_q)
    stem = tuple(v[1:] for v in part_boxes_on("tee_place", "tee", tee_p))
    depth = pad_segment_overlap(*pad_pinch_segment(pads), pose, stem)
    gaps = pad_gaps_at_pose(pads, pose, stem, aligned=True)
    gap = gaps.reshape(-1, 2, 2).amin(-1).amax(-1)
    return straight_through_gate(depth > 0.001, depth - 0.001, 0.002) * straight_through_gate(
        gap <= 0.002, 0.002 - gap, 0.002
    )
