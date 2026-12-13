"""Cup-relative actor frames, pick targets and tapered collision envelopes.

Use clearance(hand, positions, rotations) for the imagined release test only.
SI in iiwa_link_0, rotation matrices from wxyz. Native physics uses all 84 geoms.
"""

import math

import torch

from clab.rl.kuka_mdp import _pose_in
from clab.rl.task_geometry import _radial_face_gaps, grasp_angle
from clab.tasks.cup_stack import task

# Outer radii at the rim. Allow 0.5 mm radially for the corners of
# the twenty wall boxes and 0.14 mm above the rim for the 5 degree bevel.
RADIUS = (0.0375, 0.033, 0.0285)
TAPER = math.tan(math.radians(5))
UPRIGHT = math.cos(task.MAX_TILT)
RIM = task.HEIGHT["large"] + task.RIM_CLEARANCE + task.PAD_BELOW_TCP


def small_frame(small, rotation, middle, red, large, green, tcp, wrist):
    return torch.cat(
        [_pose_in(small, rotation, p, r) for p, r in ((tcp, wrist), (middle, red), (large, green))],
        -1,
    )


def grasp(cup, height):
    return torch.cat(
        (cup[:, :2], cup[:, 2:] + height[:, None] - task.GRIP_DEPTH + task.PAD_BELOW_TCP), -1
    )


def release_z(cup, receiver, large, tcp):
    return torch.maximum(
        receiver[:, 2] + task.NEST_DEPTH, large[:, 2] + RIM - (tcp[:, 2] - cup[:, 2])
    )


def profile(index, like):
    height = task.HEIGHT[task.CUPS[index]] + 0.00014
    z = like.new_tensor((0.0, height))
    return z, RADIUS[index] + 0.0005 + (z - height) * TAPER


def clearance(hand, positions, rotations):
    """Separating planes against enclosing frusta, one cup at a time.

    Project each frustum on all three axes of each moving link box. Also
    project the true mesh hulls and pad boxes on the cup axis, important
    when the distal fingers are only millimetres above the large rim.
    """
    boxes = hand.collision_boxes()
    centre, axes, half = boxes
    gaps = []
    for i in range(len(task.CUPS)):
        p, r = positions[:, i], rotations[:, i]
        z, radius = profile(i, p)
        height = z[1]
        side = _radial_face_gaps(boxes, (p, r), (z, radius))
        axis = r[:, None, :, 2]
        along = ((centre - p[:, None]) * axis).sum(-1)
        extent = ((axes * axis.unsqueeze(-1)).sum(-2).abs() * half).sum(-1)
        cap = torch.maximum(along - height, -along) - extent
        lower, upper = hand.mesh_bounds_on_axes(p, r)
        hull = torch.maximum(lower[..., 2] - height, -upper[..., 2])
        gaps.append(torch.maximum(side, torch.maximum(cap, hull)).amin(-1))
    return torch.stack(gaps, -1)


def axial_angle(wrist, target):
    return grasp_angle(wrist, target, axial=True)
