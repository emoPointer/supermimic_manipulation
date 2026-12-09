"""Differentiable banana geometry and contact proxies for imagination.

Use banana_grasp_pose for the scripted expert target in iiwa_link_0.
Positions are in metres, angles in radians, quaternions in wxyz order.
"""

from functools import cache

import torch

from clab.expert import fold_yaw, top_down
from clab.rl.task_geometry import (
    _minimum_piece_gap,
    _rest_margins,
    _simple_geometry,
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
