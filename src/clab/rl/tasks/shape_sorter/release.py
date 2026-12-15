"""Projected distances for ShapeSorter pinches and imagined release.

Use clearance(hand, positions, rotations) in SHAPES order. All poses use
iiwa_link_0, metres and rotation matrices from wxyz. Native contact sensors
own real success. Positive margins certify separation on a tested axis.
"""

import math

import torch

from clab.env.task import rotation_z
from clab.rl.task_geometry import part_boxes_on, safe_atan2
from clab.tasks.shape_sorter.task import HALF_HEIGHT, SHAPES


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


def _edge_gap(name, axes, delta, half, pad):
    """Project the pad against rim edges and vertical sides in block axes."""
    # Face normals alone can still overlap as a tilted pad leaves the upper rim.
    # Work in block axes, with the origin at the collider bounds' centre.
    if name in ("square", "cross", "circle"):
        # A pad grazing a tilted corner can separate only along an edge
        # cross product. Include all nine for the boxes and cylinder foot.
        basis = torch.eye(3, device=axes.device, dtype=axes.dtype)
        directions = torch.linalg.cross(axes.unsqueeze(-2), basis[None, None, None]).flatten(2, 3)
        if name == "circle":
            # The barrel can also separate along the radius through a
            # projected pad corner. Select the axis without taping the search.
            with torch.no_grad():
                signs = axes.new_tensor([
                    (x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)
                ])
                corners = (delta[..., :1, :] + pad.unsqueeze(-2) * signs) @ axes
                xy = corners[..., :2]
                nearest = xy.square().sum(-1).argmin(-1, keepdim=True)
                radial = xy.gather(-2, nearest[..., None].expand(-1, -1, -1, 2))
                radial = torch.cat((radial, torch.zeros_like(radial[..., :1])), -1)
            directions = torch.cat((directions, radial), -2)
    else:
        width = axes[..., 0, :]
        zero = torch.zeros_like(width[..., 0])
        radial = torch.stack((width[..., 1], -width[..., 0], zero), -1)
        length = axes[..., 2, :]
        back = torch.stack((zero, length[..., 2], -length[..., 1]), -1)
        side = torch.stack((-length[..., 2], zero, length[..., 0]), -1)
        directions = torch.stack((radial, back, side), -2)
    # Parallel edges give no new axis. Reuse a face so a zero projection
    # cannot turn a compressed grasp into an apparent zero-gap touch.
    norm = directions.norm(dim=-1, keepdim=True)
    u = torch.where(norm > 1e-6, directions / norm.clamp_min(1e-6), axes.new_tensor((1, 0, 0)))
    normal = u @ axes.mT
    offset = delta @ normal.mT
    extent = (normal.abs() * pad.unsqueeze(-2)).sum(-1).unsqueeze(-2)
    radius = half @ u.abs().mT
    if name == "circle":
        cylinder = half[0, 0] * u[..., :2].norm(dim=-1) + half[0, 2] * u[..., 2].abs()
        radius = torch.stack((cylinder, radius[..., 1, :]), -2)
    if name == "triangle":
        x, y, z = (u * half[0]).unbind(-1)
        lo = torch.minimum(y, -y - x.abs()) - z.abs()
        hi = torch.maximum(y, -y + x.abs()) + z.abs()
        return (torch.maximum(offset - hi.unsqueeze(-2), lo.unsqueeze(-2) - offset) - extent).amax(-1)
    return (offset.abs() - radius - extent).amax(-1)


def _follower_gap(hand, name, position, rotation):
    """Find a separating plane between the sloping finger links and the block's top rim."""
    slots, vertices = hand.mesh_hulls[-1]
    origin = (hand.geom_position[:, slots] - position[:, None]) @ rotation
    basis = hand.geom_rotation[:, slots].mT @ rotation[:, None]
    half = part_boxes_on("shape_sorter", name, position)[1][0, 0]
    with torch.no_grad():
        points = vertices @ basis + origin.unsqueeze(-2)
        xy, top = points[..., :2], points[..., 2] - HALF_HEIGHT
        if name == "circle":
            distance = (xy.norm(dim=-1) - half).relu().square() + top.relu().square()
            index = distance.argmin(-1)[..., None, None]
            normal = torch.nn.functional.normalize(xy.gather(-2, index.expand(-1, -1, 1, 2)), dim=-1)
        else:
            axis = origin[..., :2]
            index = axis.abs().argmax(-1, keepdim=True)
            normal = torch.zeros_like(axis).scatter(-1, index, axis.gather(-1, index).sign())
            normal = normal.unsqueeze(-2)
        side = (xy * normal).sum(-1) - half
        # Every vertex must clear the same plane. Intersect the feasible
        # weights for w * side + (1 - w) * top > 0, then verify the gap.
        change = side - top
        bound = -top / torch.where(change == 0, 1, change)
        low = torch.where(change > 0, bound, 0).amax(-1).clamp(0, 1)
        high = torch.where(change < 0, bound, 1).amin(-1).clamp(0, 1)
        weight = 0.5 * (low + high)
        closest = torch.lerp(top, side, weight[..., None]).argmin(-1)
    point = origin + (vertices[closest].unsqueeze(-2) @ basis).squeeze(-2)
    side = (point[..., :2] * normal.squeeze(-2)).sum(-1) - half
    return slots, torch.lerp(point[..., 2] - HALF_HEIGHT, side, weight)


def piece_gaps(probes, name, position, rotation, hull=()):
    """Conservative signed gaps per probe, in metres, using both sets of face axes.

    Keep the two cross bars and the circle's thin box foot separate. The
    additional edge axes resolve contact as a tilted pad leaves a top rim.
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
    edge = _edge_gap(name, axes, offset, half, h)
    return torch.maximum(torch.maximum(block_gap, face_gap), edge).amin(-1)


def clearance(hand, positions, rotations, *, margin=0.001):
    """Per-block gap beyond the requested clearance (default 1 mm), shape (N, 4)."""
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
        follower = name in ("circle", "square")
        if follower:
            slots, extra = _follower_gap(hand, name, pos, rot)
        # Keep the distance tape for just the closest moving collider.
        with torch.no_grad():
            distances = piece_gaps(probes, name, pos, rot, hull)
            if follower:
                distances[:, slots] = torch.maximum(distances[:, slots], extra)
            j = distances.argmin(-1)
        closest = p[row, j, None], R[row, j, None], h[j, None]
        bounds = tuple(t[row, j, None] for t in hull)
        gap = piece_gaps(closest, name, pos, rot, bounds).squeeze(1)
        if follower:
            for side, slot in enumerate(slots):
                gap = torch.where(j == slot, torch.maximum(gap, extra[:, side]), gap)
        gaps.append(gap)
    return torch.stack(gaps, 1) - margin
