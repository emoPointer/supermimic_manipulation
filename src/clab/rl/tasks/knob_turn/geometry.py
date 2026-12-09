"""Differentiable knob_turn geometry and contact proxies for imagination.

Use knob_grasp_pose for the scripted expert target in iiwa_link_0.
Positions are in metres, angles in radians, quaternions in wxyz order.
"""

import math
from functools import cache

import numpy as np
import torch
import trimesh

from clab.env.task import rotation_z
from clab.expert import top_down
from clab.rl.task_geometry import (
    _cylinder_gaps,
    _radial_face_gaps,
    hinge_transport,
    pad_gaps_at_pose,
    part_boxes_on,
    quat_matrix,
    safe_atan2,
    yaw_of,
)
from clab.tasks.knob_turn import task as knob_task


def knob_grasp_symmetries(twist):
    """All rotations about the round knob's approach axis, parameterized by twist in radians."""
    return rotation_z(twist)


def knob_key_frame(fixture_pos, fixture_quat, hinge_q):
    """Knob (hinge child) frame in the base frame; positive travel rotates about fixture +z."""
    base = quat_matrix(fixture_quat)
    position = fixture_pos + base @ fixture_pos.new_tensor((0, 0, knob_task.HINGE_Z))
    return position, base @ rotation_z(hinge_q)


def knob_stripe_pose(fixture_pos, fixture_quat, hinge_q):
    """Pose of the stripe's collision box, whose local +x points from the axis toward the rim."""
    position, rotation = knob_key_frame(fixture_pos, fixture_quat, hinge_q)
    centre, _, local_rot = part_boxes_on("knob_turn", "stripe", fixture_pos)
    return position + rotation @ centre[0], rotation @ local_rot[0]


def _knob_wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def knob_goal_angle(fixture_pos):
    """World goal angle from the knob's axis to the robot base axis (in the horizontal plane)."""
    return safe_atan2(-fixture_pos[..., 1], -fixture_pos[..., 0])


def knob_angle_error(fixture_pos, fixture_quat, hinge_q):
    """Shortest signed turn to the goal; randomized fixture quaternions represent pure yaw."""
    base_yaw = 2 * safe_atan2(fixture_quat[..., 3], fixture_quat[..., 0])
    stripe_yaw = _knob_wrap(base_yaw + _knob_wrap(hinge_q))
    return _knob_wrap(knob_goal_angle(fixture_pos) - stripe_yaw)


def knob_goal(fixture_pos, fixture_quat, hinge_q):
    """Nearest unwrapped target hinge angle [rad] and the unit stripe direction [base axes]."""
    angle = knob_goal_angle(fixture_pos)
    direction = torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)), -1)
    return hinge_q + knob_angle_error(fixture_pos, fixture_quat, hinge_q), direction


def knob_grasp_pose(fixture_pos, fixture_quat, hinge_q):
    """Expert pinch at the axis; the TCP yaw is pre-wound by half of the live signed turn."""
    axis, _ = knob_key_frame(fixture_pos, fixture_quat, hinge_q)
    height = knob_task.KNOB_HEIGHT - knob_task.GRASP_DEPTH
    return axis + axis.new_tensor((0, 0, height)), top_down(
        -knob_angle_error(fixture_pos, fixture_quat, hinge_q) / 2
    )


def knob_planned_turn(latched_grasp_rot, angle_error):
    """Amount the expert latches on entering turn, preserving its pre-wound direction near ±pi."""
    planned = -2 * _knob_wrap(yaw_of(latched_grasp_rot) - math.pi)
    return planned + _knob_wrap(angle_error - planned)


def knob_transport(fixture_pos, fixture_quat, hinge_q):
    return hinge_transport(knob_angle_error(fixture_pos, fixture_quat, hinge_q))


def knob_success_margins(fixture_pos, fixture_quat, hinge_q, hinge_dq):
    return dict(
        on_mark=knob_task.TOLERANCE - knob_angle_error(fixture_pos, fixture_quat, hinge_q).abs(),
        still=knob_task.STILL - hinge_dq.abs(),
    )


def knob_success_geometry(fixture_pos, fixture_quat, hinge_q, hinge_dq):
    return {
        name: margin >= 0
        for name, margin in knob_success_margins(
            fixture_pos, fixture_quat, hinge_q, hinge_dq
        ).items()
    }


@cache
@torch.compiler.assume_constant_result
@torch.inference_mode(False)
def _knob_profile(device, dtype):
    """Outer radial profile of the task's collision mesh; each slice is a coaxial circle."""
    part = knob_task.PARTS["knob"]
    path = part["folder"] / part["colliders"][0]["file"]
    vertices = np.asarray(trimesh.load_mesh(path, process=False).vertices) * 0.001
    z = np.unique(vertices[:, 2])
    radii = [np.linalg.norm(vertices[vertices[:, 2] == height, :2], axis=-1).max() for height in z]
    return torch.as_tensor(z, device=device, dtype=dtype), torch.as_tensor(
        radii, device=device, dtype=dtype
    )


def knob_grip_gaps(knob, probes):
    """Per-probe gap to the moving grip, including the skirt, in metres."""
    position, _ = knob
    grip_boxes = part_boxes_on("knob_turn", "knob", position)
    profile = _knob_profile(position.device, position.dtype)
    return torch.maximum(
        pad_gaps_at_pose(probes, knob, grip_boxes), _radial_face_gaps(probes, knob, profile)
    )


def knob_release_margin(fixture_pos, fixture_quat, hinge_q, pads, grip_mesh_gaps=None):
    """Signed 1 mm clearance of all supplied probes from the fixed and turning fixture parts."""
    base = (fixture_pos, quat_matrix(fixture_quat))
    knob = knob_key_frame(fixture_pos, fixture_quat, hinge_q)
    base_boxes = part_boxes_on("knob_turn", "base", fixture_pos)
    block_boxes = tuple(t[:1] for t in base_boxes)
    collar_boxes = tuple(t[1:] for t in base_boxes)
    block = pad_gaps_at_pose(pads, base, block_boxes)
    collar = _cylinder_gaps(pads, base, collar_boxes)
    grip = knob_grip_gaps(knob, pads)
    if grip_mesh_gaps is not None:
        grip = torch.maximum(grip, grip_mesh_gaps)
    stripe = pad_gaps_at_pose(pads, knob, part_boxes_on("knob_turn", "stripe", fixture_pos))
    return torch.stack((block, collar, grip, stripe)).amin(dim=(0, -1)) - 0.001
