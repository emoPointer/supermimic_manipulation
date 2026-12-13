"""Shared sorter frames and symmetry-aware targets for the four free blocks.

Use errors(*poses) with blocks in SHAPES order and the base pose. Positions
are in iiwa_link_0 (SI), rotations are matrices from wxyz. Only imagination
uses the relaxed seat and moving descent target. Native success lives in task.
"""

import math

import torch

from clab.expert import fold_yaw, top_down
from clab.rl.kuka_mdp import _pose_in, pack_pose
from clab.rl.task_geometry import safe_atan2, yaw_of
from clab.tasks.shape_sorter import task

SEAT = task.HOLE_FLOOR + task.HALF_HEIGHT
_HOLES = tuple((*task.HOLES[name]["centre"], task.BASE_TOP) for name in task.SHAPES)
_GRASPS = tuple(
    (*task.PARTS[name]["grasp_xy"], task.HALF_HEIGHT - task.GRASP_BELOW_TOP) for name in task.SHAPES
)
_PERIODS = tuple(task.HOLES[name]["symmetry"] for name in task.SHAPES)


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
    period = yaw.new_tensor((0, math.pi / 2, math.pi, math.pi / 2))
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


def seat_margins(offset, tilt, yaw):
    return {
        "lateral": 0.007 - offset[..., :2].norm(dim=-1),
        "depth": 0.007 - offset[..., 2].abs(),
        "tilt": math.radians(10) - tilt,
        "yaw": math.radians(10) - yaw.abs(),
    }


def seated(offset, tilt, yaw):
    """Tolerate model drift at the floor. Success also requires support and release."""
    margins = seat_margins(offset, tilt, yaw)
    return torch.stack(tuple(margins.values()), -1).amin(-1) >= 0


@torch.no_grad()
def active(positions, tcp, held, landed):
    """Choose one unfinished block by planar distance, keeping a grasp until release."""
    distance = (positions[..., :2] - tcp[:, None, :2]).norm(dim=-1)
    score = torch.where(held.bool(), -1.0, distance)
    choice = torch.where(landed, torch.inf, score).argmin(1)
    current = choice[:, None] == torch.arange(len(task.SHAPES), device=tcp.device)
    return current & ~landed & ~(held.bool() & landed).any(1, keepdim=True)
