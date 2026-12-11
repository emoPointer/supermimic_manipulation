"""Differentiable box_in_bin geometry and contact proxies for imagination.

Use box_grasp_pose for the scripted expert target in iiwa_link_0.
Positions are in metres, angles in radians, quaternions in wxyz order.
"""

import math

import torch

from clab.expert import fold_yaw, top_down
from clab.rl.task_geometry import (
    _rest_margins,
    _simple_geometry,
    pad_gaps_at_pose,
    part_boxes_on,
    quat_matrix,
    safe_atan2,
    yaw_of,
)
from clab.tasks.box_in_bin import task as box


def box_grasp_pose(obj_pos, obj_quat):
    yaw = fold_yaw(yaw_of(quat_matrix(obj_quat)), math.pi)
    return obj_pos + obj_pos.new_tensor((0, 0, box.GRASP_HEIGHT)), top_down(yaw)


def box_imagined_grasp_angle(tcp_rot, grasp_rot):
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


def box_goal(fixture_pos):
    return fixture_pos + fixture_pos.new_tensor(
        (0, 0, box.FLOOR + box.BOX_HALF_HEIGHT + 0.004)
    ), None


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
