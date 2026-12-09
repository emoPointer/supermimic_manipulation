"""Differentiable banana geometry and contact proxies for imagination.

Use banana_grasp_pose for the scripted expert target in iiwa_link_0.
Positions are in metres, angles in radians, quaternions in wxyz order.
"""

from functools import cache

import torch

from clab.expert import fold_yaw, top_down
from clab.rl.task_geometry import (
    _rest_margins,
    _simple_geometry,
    pad_gaps,
    part_boxes_on,
    quat_matrix,
    yaw_of,
)
from clab.tasks.banana import task as banana


def banana_grasp_pose(obj_pos, obj_quat):
    rot = quat_matrix(obj_quat)
    p = obj_pos + rot @ obj_pos.new_tensor(banana.GRASP_POINT)
    yaw = fold_yaw(yaw_of(rot) - torch.pi / 2, torch.pi)
    return p + p.new_tensor((0, 0, banana.GRASP_RISE)), top_down(yaw)


@cache
@torch.inference_mode(False)
def _banana_hull(device, dtype):
    return torch.tensor(banana.HULL_POINTS, dtype=dtype, device=device)


def _banana_surface(radius):
    slope = (banana.PLATE_H - banana.FLOOR_Z) / (banana.INNER_RIM_R - banana.FLOOR_R)
    return (banana.FLOOR_Z + (radius - banana.FLOOR_R).clamp_min(0) * slope).clamp_max(
        banana.PLATE_H
    )


def banana_goal(obj_quat, fixture_pos):
    """Centre the rotated footprint and solve for the root height clearing every hull vertex."""
    rot = quat_matrix(obj_quat)
    points = _banana_hull(obj_quat.device, obj_quat.dtype) @ rot.transpose(-1, -2)
    centre = rot @ fixture_pos.new_tensor(banana.FOOTPRINT_CENTRE)
    xy = fixture_pos[:, :2] - centre[:, :2]
    radius = (points[..., :2] + xy[:, None] - fixture_pos[:, None, :2]).norm(dim=-1)
    z = fixture_pos[:, 2] + ((_banana_surface(radius) - points[..., 2]).amax(-1) + banana.PLACE_GAP)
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


def banana_contact_margins(obj_pos, obj_quat, fixture_pos, fixture_quat, pads):
    """Vertex proximity to the finite plate floor/rim profile; collision history is unobserved."""
    rot = quat_matrix(obj_quat)
    points = (obj_pos - fixture_pos)[:, None] + _banana_hull(
        obj_quat.device, obj_quat.dtype
    ) @ rot.transpose(-1, -2)
    points = points @ quat_matrix(fixture_quat)
    r = points[..., :2].norm(dim=-1)
    gap = torch.maximum((points[..., 2] - _banana_surface(r)).abs(), r - banana.RIM_R).amin(-1)
    released = (
        pad_gaps(pads, obj_pos, obj_quat, part_boxes_on("banana", "banana", obj_pos)).amin(-1)
        - 0.001
    )
    return dict(supported=0.001 - gap, released=released)
