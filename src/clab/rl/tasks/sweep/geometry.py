"""Sweep geometry for actor frames and imagined grasp, placement and clearance.

Call placement(cubes, rotations, square, axes) in iiwa_link_0, metres and
rotation matrices. The native task owns contact sensing and success.
"""

import math

import torch
from torch.nn.functional import normalize

from clab.cell.control import PHYSICS_DT, POLICY_DT
from clab.cell.workspace import TABLE_Z
from clab.expert import fold_yaw, top_down
from clab.rl.kuka_mdp import _pose_in, rotation_vector
from clab.rl.task_geometry import (
    distance_reward,
    imagined_grasp_angle,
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


def _handle_fit(pads, broom, rotation):
    handle = tuple(v[2:] for v in part_boxes_on("sweep", "broom", broom))
    pose = broom, rotation
    depth = pad_segment_overlap(*pad_pinch_segment(pads), pose, handle)
    gaps = pad_gaps_at_pose(pads, pose, handle, aligned=True)
    return depth, gaps.reshape(-1, 2, 2).amin(-1)


def handle_grasp(pads, broom, rotation):
    depth, gaps = _handle_fit(pads, broom, rotation)
    between = straight_through_gate(depth > 0.001, depth - 0.001, 0.002)
    gap = gaps.amax(-1)
    # A pinch on the edge of both pads need not cross their centre line.
    # The segment guides closure. Only bilateral surface contact certifies it.
    contact = straight_through_gate(gap <= 0, -gap, 0.002)
    return contact, between


def seat_handle(pads, broom, rotation):
    """Resolve one-sided penetration during closure along the jaw axis (m)."""
    depth, gaps = _handle_fit(pads, broom, rotation)
    right, left = gaps.unbind(1)
    # Let an eccentric handle slide until both pads share the compression.
    # If there is room, stop at the first nonpenetrating position.
    shift = (-right).relu() - (-left).relu()
    limit = 0.5 * (right - left).abs()
    centres = pads[0].reshape(-1, 2, 2, 3).mean(2)
    axis = normalize(centres[:, 1] - centres[:, 0], dim=1)
    return broom + axis * ((depth > 0.001) * shift.clamp(-limit, limit))[:, None]


def placement(cubes, rotations, square, axes):
    """Exact extrema of the eight corners via support along the two tape axes."""
    centre = (cubes - square[:, None]) @ axes[:, :, :2]
    radius = task.CUBE_HALF * (rotations.mT @ axes[:, None, :, :2]).abs().sum(-2)
    inside = task.SQUARE_INNER - (centre.abs() + radius).amax(-1)
    table = 0.010 - (cubes[..., 2] - TABLE_Z - task.CUBE_HALF).abs()
    return inside, table


def push_cubes(broom, post, rotation, cubes, predicted, rotations, velocity, head_velocity):
    """Resolve horizontal tuft penetration on the side occupied before the step.

    This is a quasi-static contact approximation. The normal impulse cannot
    carry a cube farther than the advancing face. Leave friction, rotation,
    free flight and cube-cube collisions to the learned model.
    """
    axis = normalize(rotation[:, None, :2, 1], dim=-1)
    side = ((cubes[..., :2] - broom[:, None, :2]) * axis).sum(-1).sign()
    normal = side[..., None] * axis
    radius = task.CUBE_HALF * (rotations[..., :2, :] * normal[..., None]).sum(-2).abs().sum(-1)
    offset = predicted[..., :2] - post[:, None, :2]
    overlap = task.COMB_HALF + radius - (offset * normal).sum(-1)
    advance = ((post - broom)[:, None, :2] * normal).sum(-1)
    travel = ((predicted - cubes)[..., :2] * normal).sum(-1)
    along = (offset * rotation[:, None, :2, 0]).sum(-1).abs()
    height = post[:, 2] - TABLE_Z
    low = (height >= 0) & (height < task.CUBE_HALF) & (rotation[:, 2, 2] > 0.98)
    on_table = (predicted[..., 2] - TABLE_Z - task.CUBE_HALF).abs() < 0.005
    driving = low[:, None] & on_table & (along < task.HEAD_HALF[0]) & (advance > 0)
    # Rigid projection onto the 2D footprint can leave microns of false
    # clearance at a tilted face. Allow one physics tick of tooth deflection.
    pressing = (head_velocity[:, None, :2] * normal).sum(-1).relu()
    shift = torch.minimum(overlap - PHYSICS_DT * pressing, advance - travel).relu() * driving
    xy = predicted[..., :2] + shift[..., None] * normal
    # A moved cube can otherwise retain its pre-contact resting velocity.
    # Add only the missing normal speed, up to the corrected mean speed.
    speed = (velocity[..., :2] * normal).sum(-1)
    change = torch.minimum(shift / POLICY_DT, ((travel + shift) / POLICY_DT - speed).relu())
    planar = velocity[..., :2] + change[..., None] * normal
    return xy, torch.cat((planar, velocity[..., 2:]), dim=-1)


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
    return broom_gap, torch.stack(hand_gap, -1).amin(-1)


def progress(cubes, square):
    return distance_reward((cubes[..., :2] - square[:, None, :2]).norm(dim=-1)).mean(-1)


def approach(tcp, wrist, grasp, target):
    """Count the descent too, so drifting sideways cannot shorten the reach."""
    angle = imagined_grasp_angle(wrist, target)
    delta = grasp - tcp
    lateral = delta[:, :2].norm(dim=-1)
    lift = 0.06 * (1 - torch.exp(-((lateral / 0.04).square() + (angle / 0.35).square())))
    offset = torch.cat((delta[:, :2], delta[:, 2:] + lift[:, None]), 1)
    reach = 0.5 * (distance_reward(offset.norm(dim=1) + lift) + distance_reward(0.15 * angle))
    return reach, offset, angle


def grasp_turn(wrist, target):
    """Choose the same jaw symmetry as imagined_grasp_angle."""
    xy = target[:, :, :2]
    opposite = (xy * wrist[:, :, :2]).sum((1, 2)) < 0
    nearest = torch.where(opposite[:, None, None], -xy, xy)
    return rotation_vector(torch.cat((nearest, target[:, :, 2:]), 2) @ wrist.mT)


def entry(inside):
    """Fraction of the band from 5 mm outside to the expert's 5 mm inset."""
    return (0.5 + 0.5 * inside / task.INSIDE_MARGIN).clamp(0, 1)


def stroke(broom, rotation, cubes, square, inside, *, wrist=None):
    """Bristle displacement (m), world turn (rad), push mask and path score."""
    height = broom[:, 2] - TABLE_Z
    # Keep a cube already in front of the teeth as it overtakes the next
    # farthest cube. Moving the cube itself must not improve the aiming score.
    with torch.no_grad():
        delta = cubes[..., :2] - square[:, None, :2]
        outward = normalize(delta, dim=-1)
        relative = broom[:, None, :2] - cubes[..., :2]
        along = (relative * outward).sum(-1)
        lateral = (relative - along[..., None] * outward).norm(dim=-1)
        face = (rotation[:, None, :2, 1] * outward).sum(-1)
        # Leave room to lower. Once down, the model can lag the real cube
        # by a full half-width. Keep pushing only while still on the outer side.
        low = height[:, None] < 0.010
        clearance = torch.where(low, 0.0, task.COMB_HALF + task.CUBE_RADIUS)
        behind = (along > clearance) & (along < 0.060) & (lateral < task.CUBE_HALF)
        lined_up = behind & (face.abs() > 0.98)
        # Once the bristles meet the cube, a small yaw or sideways slip
        # does not break contact. Check the footprint in the brush frame,
        # retaining only an inward face within the expert's steering range.
        offset = relative @ rotation[:, :2, :2]
        loaded_face = offset[..., 1] * face.sign()
        driving = (
            (inside < 0)
            & (height[:, None] < task.CUBE_HALF)
            & (face.abs() >= math.cos(max(task.TURNS)))
            & (loaded_face >= task.COMB_HALF)
            & (loaded_face <= task.COMB_HALF + task.CUBE_RADIUS)
            & (offset[..., 0].abs() <= task.HEAD_HALF[0] - task.CUBE_HALF)
            & (along > 0)
        )
        # Crossing and unloading must agree. Continuing to target a shallow
        # entry after backing off sends the head straight back into the cube.
        engaged = (lined_up & low) | driving
        recover = driving & ~(lined_up & low)
        lined_up = lined_up | driving
        remaining = inside < 0
        priority = delta.norm(dim=-1) + lined_up
        index = priority.masked_fill(~remaining, -1).argmax(1)
        row = torch.arange(len(broom), device=broom.device), index
        active = remaining.any(1)
        direction = torch.where(
            ((broom - square) * rotation[:, :, 1]).sum(1) < 0, -1.0, 1.0
        )
        # Unload the face on *every* transfer. Project in brush axes: a
        # neighbour off the centre line can share the same loaded face.
        front = offset[..., 1] * direction[:, None]
        seated = (
            (inside >= 0)
            & (height[:, None] < task.CUBE_HALF)
            & (offset[..., 0].abs() < task.HEAD_HALF[0])
            & (front > task.COMB_HALF)
            & (front <= task.COMB_HALF + task.CUBE_RADIUS)
        )
        free = task.COMB_HALF + task.CUBE_HALF + task.FREE - front
        back = (free * seated).amax(1)
        # Never back up through an unfinished push or into another cube.
        reverse = task.COMB_HALF + task.CUBE_RADIUS + task.FREE
        blocked = (front < 0) & (front > -reverse) & (offset[..., 0].abs() < task.HEAD_HALF[0])
        unload = (back > 0) & ~(engaged & (inside < 0)).any(1) & ~blocked.any(1)
        active = active & ~unload
        order = priority.argsort(dim=1, descending=True)
        offset = task.CUBE_RADIUS + task.COMB_HALF + task.STANDOFF[0]
        start = cubes[..., :2] + offset * outward
        end = square[:, None, :2] + (task.GOAL_R + task.CUBE_HALF + task.COMB_HALF) * outward
        # Keep the engaged face on the table. In flight, choose the face
        # that brings the wrist nearer home, as in the native stroke plan.
        flip = face < 0
        if wrist is not None:
            hand_x = (rotation.mT @ wrist)[:, :2, 0]
            desired_x = outward[..., 1] * hand_x[:, :1] + outward[..., 0] * hand_x[:, 1:]
            flip = torch.where(height[:, None] >= 0.035, desired_x > 0, flip)
        normal = torch.where(flip[..., None], -outward, outward)
        zero = torch.zeros_like(face)
        x, y = normal.unbind(-1)
        target = torch.stack((y, x, zero, -x, y, zero, zero, zero, zero + 1), -1)

    turn = rotation_vector(target.unflatten(-1, (3, 3)) @ rotation[:, None].mT)
    xy = torch.where(engaged[..., None], end, start) - broom[:, None, :2]
    dz = torch.where(lined_up, task.SWEEP_GAP, task.CARRY) - height[:, None]
    # Include the unfinished descent and stroke before the waypoint switches.
    # Once down, the target stays at the end of the stroke, never behind the head.
    travel = xy.norm(dim=-1) + task.HEAD_HALF[0] * turn.norm(dim=-1)
    travel = travel + (~engaged) * (end - start).norm(dim=-1)
    path = dz.abs() + travel + (~lined_up) * (task.CARRY - task.SWEEP_GAP)
    # Fade from this stroke to the next across the tape, without a score
    # jump at either edge. Only the command needs one discrete target.
    lift = task.CARRY - height
    guide = distance_reward(lift.abs())
    scores = distance_reward(path).gather(1, order)
    swept = entry(inside).gather(1, order)
    for i in reversed(range(len(task.CUBES))):
        guide = torch.lerp(scores[:, i], guide, swept[:, i])
    release = (back * direction * unload)[:, None] * rotation[:, :2, 1]
    move_z = torch.where(active, dz[row], torch.where(unload, 0.0, lift))
    # Reorientation already recentres the face. Do not command the arm
    # to chase the cube sideways while it is pressed against the bristles.
    advance = torch.where(recover[row][:, None], -task.CUBE_HALF * outward[row], xy[row])
    move = torch.cat((advance * active[:, None] + release, move_z[:, None]), 1)
    return move, turn[row] * active[:, None], engaged[row] & active, guide
