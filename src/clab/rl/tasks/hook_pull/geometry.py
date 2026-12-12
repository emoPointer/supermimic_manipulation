"""Hook and cube geometry for observation and imagined tool motion.

Use tool_progress(poses, rotation, local, pulled) with positions in
iiwa_link_0 (metres), rotation matrices and arch-local cube xy. The expert
owns the path dimensions. These continuous scores do not drive real success.
"""

import torch

from clab.env.task import rotation_z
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
from clab.tasks.hook_pull import task


def cube_frame(frame, poses, tcp, cube, rotation):
    return torch.cat(
        (
            frame,
            _pose_in(cube, rotation, *poses[2:]),
            _pose_in(cube, rotation, *tcp),
            _pose_in(cube, rotation, *poses[:2]),
        ),
        -1,
    )


def shaft(rotation):
    return rotation @ rotation_z(torch.full_like(rotation[:, 0, 0], task.HOOK_PRINT_YAW))


def grasp_pose(hook, rotation):
    return hook + hook.new_tensor((0, 0, task.GRASP_Z)), top_down(yaw_of(shaft(rotation)))


def grip_contact(pads, hook, rotation):
    # Only the raised 60 x 25 x 25 mm grip, rotated 45 degrees in the print frame.
    grip = tuple(t[2:] for t in part_boxes_on("hook_pull", "hook", hook))
    pose = hook, rotation
    depth = pad_segment_overlap(*pad_pinch_segment(pads), pose, grip)
    between = straight_through_gate(depth > 0.001, depth - 0.001, 0.002)
    gaps = pad_gaps_at_pose(pads, pose, grip)
    gap = gaps.reshape(-1, 2, 2).amin(-1).amax(-1)
    return between * straight_through_gate(gap <= 0.002, 0.002 - gap, 0.002), between


def cube_clearance(hand, cube, rotation):
    boxes = part_boxes_on("hook_pull", "cube", cube)
    lower, upper = hand.mesh_bounds_on_axes(cube, rotation)
    hull = torch.maximum(lower, -upper).amax(-1, keepdim=True) - task.CUBE_HALF
    gaps = pad_gaps_at_pose(hand.collision_boxes(), (cube, rotation), boxes, hull, aligned=True)
    return gaps.amin(-1) - 0.001


def arch_xy(point, arch, basis):
    return ((point - arch).unsqueeze(-1) * basis[:, :, :2]).sum(1)


def placement(cube, local, tolerance=0.010):
    outside = (local.abs() - local.new_tensor(task.ARCH_HALF)).amax(-1)
    target = task.GOAL_X - cube[:, 0]
    table = tolerance - (cube[:, 2] - task.TABLE_Z - task.CUBE_HALF).abs()
    return torch.stack((outside, target, table), -1)


def cube_progress(cube, local):
    remaining = (cube[:, 0] - task.PULL_TO_X).relu() + (local[:, 0] + task.ARCH_HALF[0]).relu()
    return distance_reward(remaining)


def _smoothstep(x):
    u = x.clamp(0, 1)
    return u.square() * (3 - 2 * u)


def tool_progress(poses, rotation, local, pulled):
    """Remaining travel along the entry lane, across the back and out of the arch."""
    hook, hook_r, arch, basis = poses
    tool = shaft(hook_r)
    head = hook + task.GRIP_TO_HEAD * tool[:, :, 0]
    x, y = arch_xy(head, arch, basis).unbind(-1)
    z = head[:, 2] - task.TABLE_Z - task.DRAG_Z
    yaw = yaw_of(basis)
    turn = yaw_of(rotation) - yaw
    half = task.CUBE_HALF * (turn.cos().abs() + turn.sin().abs())
    entry = -task.ARCH_HALF[0] - task.HALF_SECTION - task.ENTRY_GAP
    behind = local[:, 0] + half + task.HALF_SECTION + task.BEHIND_GAP
    lane = local[:, 1] - half - task.BESIDE_GAP - task.HEAD_REACH
    engaged = local[:, 1] - half - task.SIDE_GAP - task.HALF_SECTION
    # Straighten along the insertion line. Keep the entry waypoint outside
    # the roof while high, and reward forward travel only at tunnel height.
    depth = ((x - entry) / (behind - entry).clamp_min(0.01)).clamp(0, 1)
    low = 1 - _smoothstep((z.abs() - 0.015) / 0.025)
    back = _smoothstep(1 + (x - behind + task.BEHIND_GAP) / 0.012) * low
    across = _smoothstep((y - lane) / (engaged - lane))
    angle = fold_yaw(yaw_of(tool) - yaw - task.ENTRY_YAW * (1 - depth * low), 2 * torch.pi)
    outside = (entry - x).relu() + (1 - low) * (x - entry).relu()
    side = (1 - back) * (y - lane).abs() + back * (y - engaged).abs()
    mismatch = (outside / 0.012).square() + (side / 0.035).square() + (angle / 0.35).square()
    clearance = 0.09 * (1 - torch.exp(-mismatch)) * (1 - low * _smoothstep(2 * depth))
    height = (z - clearance).abs() + clearance
    # Charge the remaining lateral slide before reaching the back. This
    # cancels the change of waypoint cost when the lane switches sides.
    slide = side + (1 - back) * (engaged - lane)
    insert = (behind - entry) * (1 - depth * low) + (x - behind).relu()
    # Pull along the tunnel until the cube reaches the expert's base-x goal.
    final = (task.PULL_TO_X - arch[:, 0] + local[:, 1] * yaw.sin()) / yaw.cos()
    goal_x = final + half + task.HALF_SECTION
    drag = back * across
    travel = (1 - drag) * (insert + (behind - goal_x).relu()) + drag * (x - goal_x).abs()
    path = outside + height + 0.05 * angle.abs() + slide + travel
    # After success becomes possible, back off 12 mm before lifting clear.
    retreat = (x - (behind - task.BEHIND_GAP + 0.012)).abs()
    lift = 0.04 * torch.exp(-(retreat / 0.008).square())
    free = retreat + (y - engaged).abs() + (z - lift).abs() + (0.04 - lift)
    return distance_reward(torch.where(pulled, free, path))
