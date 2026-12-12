"""Gear assembly geometry for measurements, bank holds and imagination.

Call assembly_errors(gear, gear_R, base, base_R, q) in iiwa_link_0, metres
and radians. Rotations map local axes to base axes. Contacts here are proxies.
"""

import torch

from clab.env.task import rotation_z
from clab.expert import fold_yaw, top_down
from clab.rl.task_geometry import (
    pad_gaps_at_pose,
    pad_pinch_segment,
    pad_segment_overlap,
    part_boxes_on,
    straight_through_gate,
    yaw_of,
)
from clab.tasks.gear_mesh import task

PITCH = 2 * torch.pi / task.TEETH


def hinge_features(q, dq):
    return torch.cat((q.cos(), q.sin(), dq), -1)


def grasp_pose(gear, base_R):
    yaw = fold_yaw(yaw_of(base_R), torch.pi)
    return gear + gear.new_tensor((0, 0, task.GRASP_Z)), top_down(yaw)


def fixed_rotation(base_R, q):
    return base_R @ rotation_z(q)


def assembly_errors(gear, gear_R, base, base_R, q):
    """Return offset from the seat, worst pin-axis miss and signed nearest tooth error."""
    seat = task._seat(base, base_R)
    offset = gear - seat
    heights = gear.new_tensor((0.003, task.PIN_TOP - task.SEAT_Z - 0.003))
    # Project both ends of the steel pin onto the loose gear's two transverse axes.
    origin = offset[:, None] @ gear_R[:, :, :2]
    local = heights[:, None] * gear_R[:, None, 2, :2] - origin
    miss = local.norm(dim=-1).amax(-1)
    target = task.mesh_yaw(base_R, fixed_rotation(base_R, q))
    return offset, miss, fold_yaw(yaw_of(gear_R) - target, PITCH)


def native_placement(offset, miss, phase):
    return (
        (offset[:, 2].abs() <= task.SEATED_TOL)
        & (miss <= task.BORE_TOL)
        & (phase.abs() <= task.MESH_TOL)
    )


def guidance(offset, gear_R, phase):
    """A single target descends from pin clearance to the seat as the teeth line up."""
    xy = offset[:, :2].norm(dim=-1)
    tilt = torch.atan2(gear_R[:, :2, 2].norm(dim=-1), gear_R[:, 2, 2])
    phase_err = (task.TEETH / 2 * phase).sin().square()
    alignment = torch.exp(-(xy / 0.025).square() - (tilt / 0.25).square() - phase_err / 0.25)
    height = task.HOVER * (1 - alignment)
    distance = torch.stack((xy, offset[:, 2] - height), -1).norm(dim=-1)
    return distance, alignment


def boss_grasp(pads, gear, gear_R):
    """Test pinch depth across the hollow centre and bilateral gaps on the actual boss pieces."""
    pose = gear, gear_R
    # The midline of a centred grasp passes through air in the bore. Fill it only
    # for the depth test. Hulls 30..41 span z=12..42 mm at radius 15 mm.
    envelope = (
        gear.new_tensor([[0, 0, 0.027]]),
        gear.new_tensor([[0.015, 0.015, 0.015]]),
        torch.eye(3, device=gear.device, dtype=gear.dtype)[None],
    )
    depth = pad_segment_overlap(*pad_pinch_segment(pads), pose, envelope)
    between = straight_through_gate(depth > 0.001, depth - 0.001, 0.002)
    boss = tuple(x[30:] for x in part_boxes_on("gear_mesh", "gear", gear))
    gaps = pad_gaps_at_pose(pads, pose, boss)
    gap = gaps.reshape(-1, 2, 2).amin(-1).amax(-1)
    return between * straight_through_gate(gap <= 0.002, 0.002 - gap, 0.002), between


def release_gap(hand, gear, gear_R, pad_index):
    """Signed clearance of all moving fingers from both the teeth and the boss."""
    boxes = part_boxes_on("gear_mesh", "gear", gear)
    fingers = hand.collision_boxes()
    teeth = pad_gaps_at_pose(fingers, (gear, gear_R), tuple(x[:30] for x in boxes))
    boss = pad_gaps_at_pose(fingers, (gear, gear_R), tuple(x[30:] for x in boxes))
    # The finger linkage's enclosing box cuts into the boss during opening.
    # Project its actual hull onto a box enclosing the circular boss, rotated
    # around the gear axis to follow the jaws. Pad boxes retain their exact gaps.
    angle = yaw_of(gear_R.mT @ hand.geom_rotation[:, pad_index])
    centre = gear + 0.027 * gear_R[:, :, 2]
    hull = hand.mesh_gaps_on_box_axes(
        centre, gear_R @ rotation_z(angle), gear.new_full((3,), 0.015)
    )
    return torch.minimum(teeth, torch.maximum(boss, hull)).amin(-1)
