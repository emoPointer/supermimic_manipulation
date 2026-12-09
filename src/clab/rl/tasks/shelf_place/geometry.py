"""Differentiable shelf_place geometry and contact proxies for imagination.

Use shelf_grasp_pose for the scripted expert target in iiwa_link_0.
Positions are in metres, angles in radians, quaternions in wxyz order.
"""

import torch

from clab.expert import fold_yaw, top_down
from clab.rl.task_geometry import (
    _rest_margins,
    pad_gaps_at_pose,
    part_boxes_on,
    quat_matrix,
    safe_atan2,
)
from clab.tasks.shelf_place import task as shelf_task


def shelf_grasp_pose(obj_pos, fixture_pos):
    """Select the rim pinch perpendicular to the base–bowl line and farther from the shelf."""
    radial = safe_atan2(obj_pos[:, 1], obj_pos[:, 0]) + torch.pi / 2
    toward_shelf = (fixture_pos[:, :2] - obj_pos[:, :2]) * torch.stack(
        (radial.cos(), radial.sin()), -1
    )
    radial = torch.where(toward_shelf.sum(-1) > 0, radial + torch.pi, radial)
    rim_dist = shelf_task.RIM_R - shelf_task.WALL / 2
    xy = obj_pos[:, :2] + rim_dist * torch.stack((radial.cos(), radial.sin()), -1)
    z = obj_pos[:, 2:] + shelf_task.BOWL_H - shelf_task.GRASP_DEPTH
    return torch.cat((xy, z), -1), top_down(fold_yaw(radial - torch.pi / 2, torch.pi))


def shelf_goal(obj_quat, fixture_pos, fixture_quat):
    """Centre the tilted bowl's lowest foot-ring sample 4 mm above the top board."""
    top = fixture_pos.new_tensor((shelf_task.TOP_X, 0.0, shelf_task.TOP_Z))
    landing = fixture_pos + quat_matrix(fixture_quat) @ top
    # Keep the expert's 24 finite samples, including their dependence on current bowl yaw.
    angles = torch.linspace(0, 2 * torch.pi, 25, dtype=obj_quat.dtype, device=obj_quat.device)[:-1]
    foot = (
        torch.stack((angles.cos(), angles.sin(), torch.zeros_like(angles)), -1) * shelf_task.FOOT_R
    )
    lowest = (foot @ quat_matrix(obj_quat).transpose(-1, -2))[..., 2].amin(-1)
    z = landing[:, 2] + (shelf_task.PLACE_GAP - lowest)
    return torch.cat((landing[:, :2], z[:, None]), -1), None


def shelf_success_margins(obj_pos, obj_quat, fixture_pos, fixture_quat, linear_vel, angular_vel):
    """Native shelf-frame footprint, height, world-upright and speed margins."""
    w, x, y, z = fixture_quat.unbind(-1)
    yaw = safe_atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    delta = obj_pos - fixture_pos
    local_x = yaw.cos() * delta[:, 0] + yaw.sin() * delta[:, 1]
    local_y = -yaw.sin() * delta[:, 0] + yaw.cos() * delta[:, 1]
    upright = 1 - 2 * (obj_quat[:, 1].square() + obj_quat[:, 2].square())
    return dict(
        x=shelf_task.TOP_SIZE[0] / 2 - (local_x - shelf_task.TOP_X).abs(),
        y=shelf_task.TOP_SIZE[1] / 2 - local_y.abs(),
        height=shelf_task.HEIGHT_TOL - (delta[:, 2] - shelf_task.TOP_Z).abs(),
        upright=upright - shelf_task.TILT_COS,
        **_rest_margins(linear_vel, angular_vel),
    )


def shelf_success_geometry(obj_pos, obj_quat, fixture_pos, fixture_quat, linear_vel, angular_vel):
    margins = shelf_success_margins(
        obj_pos, obj_quat, fixture_pos, fixture_quat, linear_vel, angular_vel
    )
    return {key: m > 0 if key in ("x", "y") else m >= 0 for key, m in margins.items()}


def shelf_contact_margins(obj_pos, obj_quat, fixture_pos, fixture_quat, pads):
    """Proximity of the whole bowl to the whole shelf, and clearance from the two pad pairs."""
    bowl = part_boxes_on("shelf_place", "bowl", obj_pos)
    shelf = part_boxes_on("shelf_place", "shelf", fixture_pos)
    centre, half, local_rot = shelf
    fixture_rot = quat_matrix(fixture_quat)
    solid = (
        fixture_pos[:, None] + centre @ fixture_rot.transpose(-1, -2),
        fixture_rot[:, None] @ local_rot,
        half,
    )
    pose = obj_pos, quat_matrix(obj_quat)
    shelf_gap = pad_gaps_at_pose(solid, pose, bowl).amin(-1)
    pad_gap = pad_gaps_at_pose(pads, pose, bowl).amin(-1)
    return dict(supported=0.001 - shelf_gap, released=pad_gap - 0.001)
