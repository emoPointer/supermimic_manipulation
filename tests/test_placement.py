"""Placement geometry: outlines, their separation, the object region and reachable TCP poses (CPU, no env).

Covers the pure parts of clab.env.placement and clab.cell.workspace that every reset layout goes through.
Positions in metres in the base frame, yaw in radians.

    pytest tests/test_placement.py
"""

from __future__ import annotations

import math

import numpy as np
import torch

from clab.cell.workspace import OBJECT_MIN_R, OBJECT_X, OBJECT_Y, TCP_WORKSPACE, in_object_region
from clab.env.placement import (
    REACH_MARGIN,
    _hull_outline,
    outline_inside,
    outline_separation,
    tcp_reachable,
)


def square(half: float):
    corners = np.array([(-half, -half), (half, -half), (half, half), (-half, half)])
    return _hull_outline(corners, top=0.02, device="cpu")


def test_outline_of_a_square():
    outline = square(0.05)
    assert outline.hull.shape == (4, 2) and outline.top == 0.02
    assert torch.allclose(outline.normals.norm(dim=-1), torch.ones(4))
    assert torch.allclose(outline.points.abs().amax(-1), torch.full((len(outline.points),), 0.05))  # on the edges


def test_separation_of_two_squares():
    a, b = square(0.05), square(0.02)
    xy_a, yaw = torch.tensor([[0.5, 0.0]]), torch.zeros(1)
    apart = outline_separation(a, xy_a, yaw, b, torch.tensor([[0.5, 0.10]]), yaw)
    assert torch.allclose(apart, torch.tensor([0.03]), atol=1e-6)  # 0.10 - 0.05 - 0.02
    overlapping = outline_separation(a, xy_a, yaw, b, torch.tensor([[0.5, 0.06]]), yaw)
    assert overlapping.item() < 0
    turned = outline_separation(a, xy_a, yaw, b, torch.tensor([[0.5, 0.10]]), torch.tensor([math.pi / 4]))
    assert torch.allclose(turned, torch.tensor([0.10 - 0.05 - 0.02 * math.sqrt(2)]), atol=1e-6)  # a corner leads


def test_object_region_and_outline_inside():
    centre = torch.tensor([[(OBJECT_X[0] + OBJECT_X[1]) / 2, 0.2]])
    assert in_object_region(centre).item()
    assert not in_object_region(torch.tensor([[OBJECT_X[1] + 0.001, 0.0]])).item()
    assert not in_object_region(torch.tensor([[OBJECT_X[0], 0.0]])).item() or OBJECT_X[0] >= OBJECT_MIN_R
    assert outline_inside(square(0.03), centre, torch.zeros(1)).item()
    edge = torch.tensor([[OBJECT_X[1] - 0.02, OBJECT_Y[1] - 0.02]])
    assert not outline_inside(square(0.03), edge, torch.zeros(1)).item()  # the centre is inside, a corner is not


def test_tcp_reachable_keeps_the_margin():
    w = TCP_WORKSPACE
    inside = torch.tensor([0.55, 0.0, 0.10])
    assert tcp_reachable(inside).item()
    assert not tcp_reachable(torch.tensor([w.x[0] + REACH_MARGIN / 2, 0.3, 0.10])).item()  # too near the x edge
    assert not tcp_reachable(torch.tensor([w.r_max, 0.0, 0.10])).item()  # on the far arc
    assert not tcp_reachable(torch.tensor([0.401, 0.0, 0.05])).item()  # inside the near arc at this height
