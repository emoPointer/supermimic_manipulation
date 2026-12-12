"""Projected distances for ShapeSorter pinches and imagined release.

Use clearance(hand, positions, rotations) in SHAPES order. All poses use
iiwa_link_0, metres and rotation matrices from wxyz. Native contact sensors
own real success. Positive margins certify separation on a tested axis.
"""

import math

import torch

from clab.env.task import rotation_z
from clab.rl.task_geometry import part_boxes_on, safe_atan2
from clab.tasks.shape_sorter.task import SHAPES


def _bounds(probes, position, axes, hull):
    """Project four pads and, for release, the eight moving convex hulls."""
    centre, basis, half = probes
    offset = (centre - position[:, None]) @ axes
    radius = ((axes.mT[:, None] @ basis).abs() @ half[..., None]).squeeze(-1)
    lower, upper = offset - radius, offset + radius
    if hull:
        lower, upper = torch.maximum(lower, hull[0]), torch.minimum(upper, hull[1])
    return lower, upper


def _slanted(rotation):
    # The prism's two slanted face normals. Its back face uses the block y axis.
    a = math.sqrt(3) / 2
    return rotation @ rotation.new_tensor(((a, -a, 0), (0.5, 0.5, 0), (0, 0, 1)))


def piece_gaps(probes, name, position, rotation, hull=()):
    """Conservative signed gaps per probe, in metres, using both sets of face axes.

    Keep the two cross bars and the circle's thin box foot separate. Testing
    face projections avoids a tape of edge pairs across the imagined horizon.
    """
    centres, half, _ = part_boxes_on("shape_sorter", name, position)
    lower, upper = _bounds(probes, position, rotation, hull[:2])
    block_gap = (
        torch.maximum(lower.unsqueeze(-2) - centres, centres - upper.unsqueeze(-2)) - half
    ).amax(-1)

    p, R, h = probes
    axes = R.mT @ rotation[:, None]
    relative = (R.mT @ (p - position[:, None]).unsqueeze(-1)).squeeze(-1)
    offset = relative.unsqueeze(-2) - centres @ axes.mT
    radius = half @ axes.abs().mT
    face_gap = (offset.abs() - radius - h.unsqueeze(-2)).amax(-1)

    if name == "circle":
        # Cylinder support in the transverse plane is independent of yaw.
        radial = half[0, 0] * axes[..., :2].norm(dim=-1)
        axial = half[0, 2] * axes[..., 2].abs()
        cylinder = (offset[:, :, 0].abs() - radial - axial - h).amax(-1)
        if hull:
            lo, hi = hull[2:]
            jaw_gap = torch.maximum(lo[..., 0], -hi[..., 0]) - half[0, 0]
            cylinder = torch.maximum(cylinder, jaw_gap)
        face_gap = torch.stack((cylinder, face_gap[..., 1]), -1)
    if name == "triangle":
        # The prism's three vertices in the centred bounds are (±x,-y), (0,y).
        x, y, z = half[0].unbind()
        width = x * axes[..., 0].abs()
        apex = y * axes[..., 1]
        depth = z * axes[..., 2].abs()
        lo = torch.minimum(apex, -apex - width) - depth
        hi = torch.maximum(apex, -apex + width) + depth
        delta = offset[:, :, 0]
        face_gap = (torch.maximum(delta - hi, lo - delta) - h).amax(-1, keepdim=True)
        lo, hi = _bounds(probes, position, _slanted(rotation), hull[2:])
        inradius = half[0, 1] - centres[0, 1]
        slant = torch.maximum(lo[..., :2] - inradius, -hi[..., :2] - 2 * inradius)
        block_gap = torch.maximum(block_gap, slant.amax(-1, keepdim=True))
    return torch.maximum(block_gap, face_gap).amin(-1)


def clearance(hand, positions, rotations):
    """Per-block clearance margin over 1 mm, shape (N, 4)."""
    p, R, h = probes = hand.collision_boxes()
    row = torch.arange(len(p), device=p.device)
    gaps = []
    for i, name in enumerate(SHAPES):
        pos, rot = positions[:, i], rotations[:, i]
        hull = hand.mesh_bounds_on_axes(pos, rot)
        if name == "circle":
            # The block can have any yaw. Project along the line between
            # the two drivers so a diagonal opening clears the true cylinder.
            right, left = hand.mesh_hulls[0][0]
            direction = (rot.mT @ (p[:, right] - p[:, left]).unsqueeze(-1)).squeeze(-1)
            yaw = safe_atan2(direction[:, 1], direction[:, 0])
            jaw = rot @ rotation_z(yaw)
            hull += _bounds(probes, pos, jaw, hand.mesh_bounds_on_axes(pos, jaw))
        if name == "triangle":
            hull += hand.mesh_bounds_on_axes(pos, _slanted(rot))
        # Keep the distance tape for just the closest moving collider.
        with torch.no_grad():
            j = piece_gaps(probes, name, pos, rot, hull).argmin(-1)
        closest = p[row, j, None], R[row, j, None], h[j, None]
        bounds = tuple(t[row, j, None] for t in hull)
        gaps.append(piece_gaps(closest, name, pos, rot, bounds).squeeze(1))
    return torch.stack(gaps, 1) - 0.001
