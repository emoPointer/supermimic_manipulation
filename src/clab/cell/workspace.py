"""The cell's motion space: the limits the real guard enforces (docs/real_robot.md), for tasks.

All in iiwa_link_0 = the scene's world frame, metres, z up, viewed from the robot along +x (left = +y).
x/y bind the TCP, the floors the whole tool and the links: `TCP_WORKSPACE` for targets, `ArmClearance`
for what a task should terminate or penalize on. Values are those of
the real client's workspace_guard.py; the hull points are its check points (make_guard_points.py):
hull vertices of links 2-7 and the media flange, and the tool's CAD envelope revolved about the
flange axis (assets/calibration/guard_points.npz).

The near arc is new here. Near x = 0.40 the box alone is J4's mechanical limit: an OSC target at the
near edge drove J4 to -116.6 deg and the arm oscillated. reach_r is the smallest r with the gripper
pointing down and J3 = J5 = 0, keeping 10 deg to J4's limit; see the table in that document.

The object region is where tasks place object centres on the table. It is narrower than the TCP limits:
a gripper pointing down has to reach it. Its corners were taught on the real arm on 2026-10-30
(the real client's poses/object_ws/), which fix the rectangle; the near arc cuts the middle of its near edge.

Owns `TABLE_Z`, `TCP_WORKSPACE`, the object region (`OBJECT_X`, `OBJECT_Y`, `OBJECT_MIN_R`, `in_object_region`),
`ArmClearance` and the freeze thresholds. It does not enforce anything at run time: the impedance term's
WorkspaceGuard (clab.control.impedance) and the OSC's workspace clamp do, from these numbers.

    from clab.cell.workspace import TABLE_Z, TCP_WORKSPACE, in_object_region
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from clab.cell.layout import LAYOUT
from clab.cell.names import FLANGE_IN_LINK_7
from clab.control.arm import ArmFrames, TcpWorkspace

GUARD_POINTS = Path(__file__).resolve().parent / "assets/calibration/guard_points.npz"

# Read the same tracked layout as scene construction; changing it moves task resets too.
# Do not import cell.scene here: robot model construction imports this module.
TABLE_Z = float(
    json.loads(
        LAYOUT.read_text()
    )["table"]["top_z"]
)
FLOOR_Z = 0.0  # tool body, camera, flange and links 2-7 stay 10 mm above the table
FINGER_FLOOR_Z = TABLE_Z  # fingertips and TCP may touch the table
FINGER_BAND = (
    0.015  # soft wall below the fingertip floor on the robot: 25 mm into the table is a freeze
)
XY_BAND = 0.030  # soft wall outside the x/y box and the far arc on the robot, then a freeze
# Freeze thresholds of the real OSC client (its osc_config.py): tasks terminate on these
JOINT_SPEED_FREEZE_DEG_S = (45.0, 45.0, 45.0, 60.0, 60.0, 75.0, 75.0)
TCP_SPEED_FREEZE = 0.24  # [m/s]
JOINT_LIMIT_FREEZE_DEG = 2.0  # closer than this to a joint limit
J4_MARGIN_REACH_R = {  # min TCP r [m] at TCP height (0.0085, 0.05, 0.10, 0.20, 0.30) m by J4 margin [deg]
    0.0: (0.399, 0.400, 0.394, 0.364, 0.298),
    5.0: (0.429, 0.430, 0.425, 0.396, 0.337),
    10.0: (0.458, 0.460, 0.455, 0.427, 0.373),
}
REACH_Z = (0.0085, 0.05, 0.10, 0.20, 0.30)

TCP_WORKSPACE = TcpWorkspace(
    x=(0.400, float("inf")),
    y=(-0.611, 0.611),
    z_min=FLOOR_Z,
    r_max=0.760,
    reach_z=REACH_Z,
    reach_r=J4_MARGIN_REACH_R[10.0],
)

OBJECT_X = (0.40, 0.69)  # far corners at r = 0.752, inside the far arc
OBJECT_Y = (-0.30, 0.30)
OBJECT_MIN_R = max(TCP_WORKSPACE.reach_r[:3])  # the near arc at grasp heights, TCP z up to 0.10 m

# control.arm frame index of each hull: iiwa_link_2..7, then the last link for flange and tool
_HULLS = {"link_2": 1, "link_3": 2, "link_4": 3, "link_5": 4, "link_6": 5, "link_7": 6}


class Clearances(NamedTuple):
    """Signed margins [m], positive inside, per world: the most violated of each group."""

    tcp: torch.Tensor  # x/y box and far arc, without the near arc
    body_floor: torch.Tensor  # links 2-7, flange, tool body, camera to FLOOR_Z
    finger_floor: torch.Tensor  # fingertip hull to FINGER_FLOOR_Z


class ArmClearance:
    """The real guard's boundaries as batched margins; `frames` are BatchedArm.frames of the arm."""

    def __init__(self, device: str):
        data = np.load(GUARD_POINTS)
        offset = torch.tensor(FLANGE_IN_LINK_7, dtype=torch.float32, device=device)

        def points(name):
            return torch.as_tensor(data[name], dtype=torch.float32, device=device)

        self.hulls = [(frame, points(name)) for name, frame in _HULLS.items()]
        self.hulls += [(6, points(name) + offset) for name in ("flange", "tool")]
        self.fingers = points("fingers") + offset

    @staticmethod
    def _lowest(frames: ArmFrames, frame: int, points: torch.Tensor) -> torch.Tensor:
        rotation = frames.rotation[:, frame, 2]  # float64 under the impedance controller
        height = (rotation @ points.T.to(rotation.dtype)).amin(-1)
        return frames.origin[:, frame, 2] + height

    def margins(self, frames: ArmFrames, tcp: torch.Tensor) -> Clearances:
        w = TCP_WORKSPACE
        x, y = tcp[..., 0], tcp[..., 1]
        box = torch.stack(
            (x - w.x[0], w.y[1] - y, y - w.y[0], w.r_max - torch.hypot(x, y)), -1
        ).amin(-1)
        body = torch.stack([self._lowest(frames, f, p) for f, p in self.hulls], -1).amin(-1)
        fingers = self._lowest(frames, 6, self.fingers)
        return Clearances(box, body - FLOOR_Z, fingers - FINGER_FLOOR_Z)


def in_object_region(xy: torch.Tensor, margin: float = 0.0) -> torch.Tensor:
    """Whether object centres xy (..., 2) lie at least `margin` inside the object region."""
    x, y = xy[..., 0], xy[..., 1]
    return (
        (x >= OBJECT_X[0] + margin)
        & (x <= OBJECT_X[1] - margin)
        & (y >= OBJECT_Y[0] + margin)
        & (y <= OBJECT_Y[1] - margin)
        & (torch.hypot(x, y) >= OBJECT_MIN_R + margin)
    )
