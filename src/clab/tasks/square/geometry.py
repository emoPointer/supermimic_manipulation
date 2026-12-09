"""Square's nut and peg geometry and the seating test that defines its success.

Owns the part constants (`NUT_BOXES`, `PEG_BOXES`, masses, half heights, the seated offset), `AssemblyCriteria`
(the thresholds) and the two batched predicates `threaded_geometry` (the peg runs through the hole) and
`seating_geometry` (threaded, at the seated height, level). task.py turns them into the task's success; cad.py
builds the parts from the same boxes.

    from clab.tasks.square.geometry import AssemblyCriteria, seating_geometry
    seated = seating_geometry(nut_pos, nut_quat, peg_pos, peg_quat, AssemblyCriteria())     # (N,) bool

World positions (N, 3) in metres, quaternions (N, 4) wxyz; box tuples are (centre, half size) in the part frame.
"""

import math
from dataclasses import dataclass, fields

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

# the nut and peg, (centre, half size) boxes in the part frame
NUT_BOXES = (
    ((-0.03325, 0.0, 0.0), (0.0105, 0.04375, 0.01)),
    ((0.0, 0.03325, 0.0), (0.03125, 0.0105, 0.01)),
    ((0.0, -0.03325, 0.0), (0.03125, 0.0105, 0.01)),
    ((0.03325, 0.0, 0.0), (0.0105, 0.04375, 0.01)),
    ((0.054, 0.0, 0.0), (0.02525, 0.015875, 0.01)),
)
PEG_BOXES = (
    ((0.0, 0.0, -0.045), (0.05, 0.05, 0.015)),
    ((0.0, 0.0, 0.0), (0.015, 0.015, 0.03)),
)
NUT_MASS = 0.01580675
HOLE_HALF_WIDTH = 0.02275
PEG_HALF_WIDTH = 0.015
PEG_HALF_HEIGHT = 0.03
NUT_HALF_HEIGHT = 0.01
NUT_SEATED_OFFSET = -0.02  # Nut bottom at the fixed peg base's top surface.

# success thresholds
STABLE_SECONDS = 0.5


@dataclass(frozen=True)
class AssemblyCriteria:
    """The seating thresholds, serialized in the success term's configuration.

    Distances are metres, speeds m/s and rad/s, forces newtons.
    """

    stable_seconds: float = STABLE_SECONDS
    seated_height_tolerance: float = 0.002
    max_tilt_degrees: float = 5.0
    linear_speed_max: float = 0.01
    angular_speed_max: float = 0.1
    support_force_min: float = 0.05
    finger_force_min: float = 0.05
    max_penetration: float = 0.001
    handle_clearance: float = 0.001
    contact_tolerance: float = 0.002

    def __post_init__(self):
        if any(
            not math.isfinite(getattr(self, f.name)) or getattr(self, f.name) <= 0
            for f in fields(self)
        ):
            raise ValueError("Square assembly tolerances must be finite and positive")
        if self.max_tilt_degrees >= 90:
            raise ValueError("Square seated tilt must be below 90 degrees")


def threaded_geometry(nut_pos, nut_quat, peg_pos, peg_quat, *, axial_tolerance=0.0):
    """Diagnostic: the rod crosses both nut slab faces inside the square opening.

    Check all four longitudinal rod edges at z=+/-nut_half_height in the nut
    frame. This permits every physically fitting yaw, including a centred 45°
    peg, and rejects merely resting on the peg tip. The explicit axial endpoint
    tolerance permits the small base-contact compression already allowed by the
    penetration gate; it never enlarges the square opening. Not a stability test.
    """
    corners = nut_pos.new_tensor([(-1, -1, -1), (-1, 1, -1), (1, -1, -1), (1, 1, -1)])
    lower = corners * nut_pos.new_tensor((PEG_HALF_WIDTH, PEG_HALF_WIDTH, PEG_HALF_HEIGHT))
    upper = lower.clone()
    upper[:, 2] = PEG_HALF_HEIGHT
    n = len(nut_pos)
    rotation = peg_quat[:, None].expand(n, 4, 4)
    inverse = nut_quat[:, None].expand(n, 4, 4)
    lower = quat_apply_inverse(
        inverse, peg_pos[:, None] + quat_apply(rotation, lower.expand(n, -1, -1)) - nut_pos[:, None]
    )
    upper = quat_apply_inverse(
        inverse, peg_pos[:, None] + quat_apply(rotation, upper.expand(n, -1, -1)) - nut_pos[:, None]
    )
    direction = upper - lower
    denominator = direction[..., 2]
    valid = (denominator.abs() > 1e-8).all(dim=-1)
    safe_denominator = torch.where(denominator.abs() > 1e-8, denominator, 1.0)
    fraction_tolerance = axial_tolerance / safe_denominator.abs()
    for height in (-NUT_HALF_HEIGHT, NUT_HALF_HEIGHT):
        fraction = (height - lower[..., 2]) / safe_denominator
        intersection = lower + fraction[..., None] * direction
        valid &= (
            (fraction >= -fraction_tolerance)
            & (fraction <= 1 + fraction_tolerance)
            & (intersection[..., :2].abs().amax(dim=-1) < HOLE_HALF_WIDTH)
        ).all(dim=-1)
    return valid


def seating_geometry(nut_pos, nut_quat, peg_pos, peg_quat, criteria):
    """Real rod-through-hole plus base-top height and a nearly horizontal slab.

    Nut faces are geometrically symmetric, so either face may point upwards;
    no arbitrary yaw or upright-face restriction is introduced.
    """
    relative = quat_apply_inverse(peg_quat, nut_pos - peg_pos)
    normal = nut_pos.new_tensor((0.0, 0.0, 1.0)).expand_as(nut_pos)
    nut_normal = quat_apply_inverse(peg_quat, quat_apply(nut_quat, normal))
    level = nut_normal[:, 2].abs() >= math.cos(math.radians(criteria.max_tilt_degrees))
    height = (relative[:, 2] - NUT_SEATED_OFFSET).abs() <= criteria.seated_height_tolerance
    return (
        threaded_geometry(
            nut_pos, nut_quat, peg_pos, peg_quat, axial_tolerance=criteria.max_penetration
        )
        & level
        & height
    )
