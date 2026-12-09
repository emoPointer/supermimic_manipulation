"""Differentiable door_open geometry and contact proxies for imagination.

Use door_grasp_pose for the scripted expert target in iiwa_link_0.
Positions are in metres, angles in radians, quaternions in wxyz order.
"""

import math
from functools import cache

import torch

from clab.env.task import rotation_z
from clab.expert import fold_yaw, top_down
from clab.rl.kinematics import _mm3
from clab.rl.task_geometry import (
    _boxes_on,
    _cylinder_gaps,
    hinge_transport,
    pad_gaps_at_pose,
    part_boxes_on,
    quat_matrix,
    yaw_of,
)
from clab.tasks.door_open import task as door_task


def door_body_pose(fixture_pos, fixture_quat, hinge_q):
    """Door body frame. Its origin is the hinge and a positive joint angle rotates about cabinet -z."""
    cabinet = quat_matrix(fixture_quat)
    hinge = fixture_pos + cabinet @ fixture_pos.new_tensor(door_task.HINGE)
    return hinge, cabinet @ rotation_z(-hinge_q)


def door_key_frame(fixture_pos, fixture_quat, hinge_q):
    """Centre and orientation of the vertical part of the pull; the other handle colliders are its returns."""
    position, rotation = door_body_pose(fixture_pos, fixture_quat, hinge_q)
    bar = door_task.PARTS["handle"]["colliders"][0]
    return (
        position + rotation @ position.new_tensor(bar["pos"]),
        # A single local bar matrix broadcasts across worlds. cuBLAS otherwise
        # rounds this pose to TF32 at training width when TF32 is enabled for the MLP.
        _mm3(rotation, quat_matrix(position.new_tensor(bar["quat"]))),
    )


def door_grasp_pose(fixture_pos, fixture_quat, hinge_q):
    """Expert's TCP, outward from the pull bar and below its upper return, with jaw yaw nearest home."""
    hinge, rotation = door_body_pose(fixture_pos, fixture_quat, hinge_q)
    offset = hinge.new_tensor((*door_task.GRASP_BAR, door_task.GRASP_Z))
    return hinge + rotation @ offset, top_down(fold_yaw(yaw_of(rotation), math.pi))


def door_swing_angle(hinge_q):
    """Remaining signed rotation about world +z in the upright native scene, latched at swing entry."""
    return -(door_task.EXPERT_ANGLE - hinge_q)


def door_goal_q(hinge_q):
    """Target hinge coordinate in radians, one value per world."""
    return torch.full_like(hinge_q, door_task.EXPERT_ANGLE)


def door_goal(fixture_pos, fixture_quat, hinge_q):
    """Pull-bar pose for the expert's 45-degree hinge target, independent of the current swing angle."""
    return door_key_frame(fixture_pos, fixture_quat, door_goal_q(hinge_q))


def door_transport(hinge_q):
    """Hinge progress reward from the angular distance to the expert's endpoint."""
    return hinge_transport(door_swing_angle(hinge_q))


def door_success_margins(hinge_q, hinge_dq):
    """Positive on the native open and still side of each threshold, in rad and rad/s."""
    return {"open": hinge_q - door_task.SUCCESS_ANGLE, "still": 0.1 - hinge_dq.abs()}


def door_success_geometry(hinge_q, hinge_dq):
    return {name: value >= 0 for name, value in door_success_margins(hinge_q, hinge_dq).items()}


@cache
@torch.compiler.assume_constant_result
@torch.inference_mode(False)
def _door_boxes(parts, device, dtype):
    boxes = [_boxes_on("door_open", name, device, dtype) for name in parts]
    return tuple(torch.cat(items) for items in zip(*boxes, strict=True))


def door_contact_margins(fixture_pos, fixture_quat, hinge_q, pads, mesh_bounds=None):
    """Minimum probe clearance against fixed cabinet parts and the hinged door frame and handle."""
    body = door_body_pose(fixture_pos, fixture_quat, hinge_q)
    cabinet = fixture_pos, quat_matrix(fixture_quat)
    fixed = pad_gaps_at_pose(
        pads, cabinet, _door_boxes(("carcass", "display"), fixture_pos.device, fixture_pos.dtype),
        aligned=True,
    )
    dial = _cylinder_gaps(pads, cabinet, part_boxes_on("door_open", "dial", fixture_pos))
    moving = _door_boxes(("door", "handle"), fixture_pos.device, fixture_pos.dtype)
    hull_gaps = None
    if mesh_bounds is not None:
        # All seven moving boxes are aligned with the door. Project the mesh
        # only once; each box still has its own centre, extents and clearance.
        lower, upper = mesh_bounds
        centre, half, _ = moving
        hull_gaps = (
            torch.maximum(lower.unsqueeze(-2) - centre, centre - upper.unsqueeze(-2)) - half
        ).amax(-1)
    swung = pad_gaps_at_pose(pads, body, moving, hull_gaps, aligned=True)
    return {"released": torch.stack((fixed, dial, swung)).amin(dim=(0, -1)) - 0.001}


def door_contact_surrogates(fixture_pos, fixture_quat, hinge_q, pads):
    return {
        "released": door_contact_margins(fixture_pos, fixture_quat, hinge_q, pads)["released"] > 0
    }
