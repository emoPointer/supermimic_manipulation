"""Shared sorter frames and symmetry-aware targets for the four free blocks.

Use errors(*poses) with blocks in SHAPES order and the base pose. Positions
are in iiwa_link_0 (SI), rotations are matrices from wxyz. Only imagination
uses the seat proxy and command targets. Native success lives in task.
"""

import math

import torch

from clab.control.arm import rotation_vector
from clab.env.task import rotation_z
from clab.expert import fold_yaw, top_down
from clab.rl.kuka_mdp import _pose_in, pack_pose
from clab.rl.task_geometry import part_boxes_on, safe_atan2, yaw_of
from clab.tasks.shape_sorter import task

SEAT = task.HOLE_FLOOR + task.HALF_HEIGHT
_HOLES = tuple((*task.HOLES[name]["centre"], task.BASE_TOP) for name in task.SHAPES)
_GRASPS = tuple(
    (*task.PARTS[name]["grasp_xy"], task.HALF_HEIGHT - task.GRASP_BELOW_TOP) for name in task.SHAPES
)
_PERIODS = tuple(task.HOLES[name]["symmetry"] for name in task.SHAPES)
_PICK_PERIODS = (0, math.pi / 2, math.pi, math.pi / 2)


def holes(base, basis):
    return base[:, None] + base.new_tensor(_HOLES) @ basis.mT


def frame(positions, rotations, base, basis, action, q, driver, tcp, wrist):
    """One 105-value frame, with a matching hole and TCP pose for every block."""
    relative = _pose_in(positions, rotations, holes(base, basis), basis[:, None])
    in_hand = _pose_in(positions, rotations, tcp[:, None], wrist[:, None])
    return torch.cat(
        (
            action,
            q,
            driver,
            pack_pose(tcp, wrist),
            _pose_in(base, basis, tcp, wrist),
            torch.cat((relative, in_hand), -1).flatten(1),
        ),
        -1,
    )


def grasps(positions, rotations, wrist):
    """Use the nearest equivalent grasp yaw, including arbitrary twist on the circle."""
    points = positions + (rotations @ positions.new_tensor(_GRASPS)[..., None]).squeeze(-1)
    yaw = yaw_of(rotations)
    current = yaw_of(wrist)[:, None]
    period = yaw.new_tensor(_PICK_PERIODS)
    turn = fold_yaw(yaw - current, period.clamp_min(1e-6))
    target = current + torch.where(period > 0, turn, 0.0)
    return points, top_down(target.flatten()).reshape(*yaw.shape, 3, 3)


def errors(positions, rotations, base, basis):
    """Block centre minus seated centre, tilt and signed yaw miss in matching hole axes."""
    offset = (positions - base[:, None]) @ basis - positions.new_tensor(_HOLES)
    offset = offset + offset.new_tensor((0, 0, task.BASE_TOP - SEAT))
    relative = basis[:, None].mT @ rotations
    tilt = safe_atan2(relative[..., :2, 2].norm(dim=-1), relative[..., 2, 2])
    period = tilt.new_tensor(_PERIODS)
    yaw = fold_yaw(yaw_of(relative), period.clamp_min(1e-6))
    return offset, tilt, torch.where(period > 0, yaw, 0.0)


def approach(tcp, wrist, point, rotation, index):
    """Keep J7 on the expert's home branch even after a large preceding turn."""
    period = tcp.new_tensor(_PICK_PERIODS)[index]
    yaw = fold_yaw(yaw_of(rotation), period.clamp_min(1e-6))
    target = top_down(torch.where(period > 0, yaw, 0.0))
    turn = rotation_vector(target @ wrist.mT)
    delta = point - tcp
    xy = delta[:, :2].norm(dim=-1)
    mismatch = (xy / 0.04).square() + (turn.norm(dim=-1) / 0.35).square()
    lift = 0.10 * (1 - torch.exp(-mismatch))
    move = torch.cat((delta[:, :2], delta[:, 2:] + lift[:, None]), 1)
    return move, turn, lift


def transport(tcp, position, rotation, basis, offset, tilt, yaw):
    """Correct the actual in-hand transform, including the triangle's eccentric grip."""
    relative = basis.mT @ rotation
    target = basis @ rotation_z(yaw_of(relative) - yaw)
    change = target @ rotation.mT
    lever = tcp - position
    shift = (change @ lever[..., None]).squeeze(-1) - lever
    xy, height = offset[:, :2], offset[:, 2]
    miss = _rim_error(xy.norm(dim=-1), tilt, yaw)
    rim = task.BASE_TOP - task.HOLE_FLOOR
    safe = rim + task.CARRY
    # Lift clear of the other blocks before crossing. At the end of carry
    # the expert can still be 8 mm off axis. Centre while approaching the
    # lip, then descend through it only within the physical clearance.
    travel = ((miss - 0.008) / 0.020).clamp(0, 1)
    hover = (miss >= task.CLEARANCE).to(height.dtype) * (rim + task.HOVER)
    goal = torch.lerp(hover, torch.full_like(height, safe), travel)
    clear = (1 + (height - safe) / 0.020).clamp(0, 1)
    cross = torch.where(miss < 0.028, 1.0, clear)
    move = torch.cat((-xy * cross[:, None], (goal - height)[:, None]), 1)
    return (basis @ move[..., None]).squeeze(-1) + shift, rotation_vector(change)


def _rim_error(lateral, tilt, yaw):
    # Approximate rim displacement using one half-height as the angular lever arm.
    return torch.stack((lateral, task.HALF_HEIGHT * tilt, task.HALF_HEIGHT * yaw), -1).norm(dim=-1)


def in_aperture(offset, tilt, yaw):
    """A centred block can finish the drop from the expert's low hover."""
    miss = _rim_error(offset[..., :2].norm(dim=-1), tilt, yaw)
    height = offset[..., 2]
    return (
        (miss < task.CLEARANCE)
        & (height >= 0)
        & (height <= task.BASE_TOP - task.HOLE_FLOOR + task.HOVER)
    )


def guidance(offset, tilt, yaw):
    """Count both the trip to the safe waypoint and the descent still to go."""
    lateral = offset[..., :2].norm(dim=-1)
    miss = _rim_error(lateral, tilt, yaw)
    # Within the physical clearance the goal stays on the floor. Outside it,
    # raising the waypoint cannot shorten the path, even above the sorter.
    lift = (task.BASE_TOP - task.HOLE_FLOOR + task.CARRY) * (
        (miss - task.CLEARANCE) / (2 * task.CLEARANCE)
    ).clamp(0, 1)
    travel = torch.stack((lateral, offset[..., 2] - lift), -1).norm(dim=-1) + lift
    return travel, (1 + (miss / 0.007).square()).rsqrt()


def bottom_gap(offset, rotations, basis):
    """Project the lowest point onto the floor normal, including tilted seats."""
    up = (basis[:, None, None, :, 2] @ rotations).squeeze(-2)
    extents = []
    for i, name in enumerate(task.SHAPES):
        u = up[:, i]
        centres, half, _ = part_boxes_on("shape_sorter", name, u)
        radius = u.abs() @ half.mT - u @ centres.mT
        if name == "circle":
            # A short square foot extends below the cylinder.
            barrel = half[0, 0] * u[:, :2].norm(dim=-1) + half[0, 2] * u[:, 2].abs()
            extent = torch.maximum(barrel - u[:, 2] * centres[0, 2], radius[:, 1])
        elif name == "triangle":
            x, y, z = (u * half[0]).unbind(-1)
            extent = torch.maximum(-y, y + x.abs()) + z.abs() - u[:, 1] * centres[0, 1]
        else:
            extent = radius.amax(1)
        extents.append(extent)
    return offset[..., 2] + task.HALF_HEIGHT - torch.stack(extents, 1)


def seat_margins(offset, tilt, yaw):
    return {
        "lateral": task.CLEARANCE + 0.002 - offset[..., :2].norm(dim=-1),
        "floor": offset[..., 2] + 0.001,
        "depth": task.DEPTH_TOL - offset[..., 2],
        "tilt": math.radians(10) - tilt,
        "yaw": math.radians(10) - yaw.abs(),
    }


def seated(offset, tilt, yaw):
    """Native centre bounds plus a keying check. Success also needs support and release."""
    margins = seat_margins(offset, tilt, yaw)
    return (
        (margins["lateral"] > 0) & (margins["floor"] > 0) & (margins["depth"] >= 0)
        & (margins["tilt"] >= 0) & (margins["yaw"] >= 0)
    )


@torch.no_grad()
def active(positions, tcp, held, landed):
    """Choose one unfinished block by planar distance, keeping a grasp until release."""
    distance = (positions[..., :2] - tcp[:, None, :2]).norm(dim=-1)
    score = torch.where(held.bool(), -1.0, distance)
    choice = torch.where(landed, torch.inf, score).argmin(1)
    current = choice[:, None] == torch.arange(len(task.SHAPES), device=tcp.device)
    return current & ~landed & ~(held.bool() & landed).any(1, keepdim=True)
