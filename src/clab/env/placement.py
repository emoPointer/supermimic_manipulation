"""Random prop layouts at reset: every prop wholly inside the object region, clear of the others and of the fingers.

Owns `Placement` (one prop of a layout), `sample_layout` (rejection sampling per world from a torch generator),
`apply_layout`, the convex top-view `Outline` of a prop with `outline_inside` / `outline_separation`, and
`tcp_reachable` (a task's key TCP poses checked at reset). It does not know any task: tasks pass their placements
and their own `accept` condition.

    from clab.env.placement import Placement, apply_layout, sample_layout
    LAYOUT = (Placement("bin", z=0.0), Placement("box", z=0.05))
    apply_layout(env, ids, sample_layout(env, LAYOUT, len(ids), generator))

Base frame, metres; z of a placement is its root height over the table top; yaw [rad] about +z. The draw order
(per prop: centre, then yaw; redraws only for the worlds still pending) fixes the layouts of every published seed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import Callable, NamedTuple

import mujoco
import numpy as np
import torch

from clab.cell.workspace import OBJECT_X, OBJECT_Y, TABLE_Z, TCP_WORKSPACE, in_object_region
from clab.control.actions import arm_term
from clab.env.task import write_state, yaw_quaternion

GAP = 0.03  # [m] between prop outlines at reset
HOME_CLEAR = 0.06  # [m] half side of the square under the home pose's TCP that props reaching its fingers keep out of
HOME_CLEAR_Z = 0.02  # [m] a prop reaches the home fingers when its top is less than this under them
FINGER_DROP = 0.021  # [m] closed fingertips under the TCP
REACH_MARGIN = 0.01  # [m] key TCP poses checked at reset stay this far inside the workspace


class Outline(NamedTuple):
    """A prop's top view in its root frame, the convex hull of its collision geoms: `points` along the hull's edges
    (inside tests), the hull's counter-clockwise vertices `hull` and outward edge `normals` (separation tests), and
    `top`, its highest point over the root [m]."""

    points: torch.Tensor
    hull: torch.Tensor
    normals: torch.Tensor
    top: float


def _geom_points(model, g) -> np.ndarray:
    """Points of geom g, in its frame, whose convex hull is the geom's (a sampled one for round shapes)."""
    kind, size = model.geom_type[g], model.geom_size[g]
    ring = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        start, count = model.mesh_vertadr[model.geom_dataid[g]], model.mesh_vertnum[model.geom_dataid[g]]
        return np.asarray(model.mesh_vert[start:start + count], dtype=float)
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * size
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        circle = np.stack((size[0] * np.cos(ring), size[0] * np.sin(ring)), -1)
        return np.concatenate([np.c_[circle, np.full(len(ring), z)] for z in (-size[1], size[1])])
    if kind in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        polar = np.linspace(0, np.pi, 9)[:, None]
        sphere = np.stack((np.sin(polar) * np.cos(ring), np.sin(polar) * np.sin(ring),
                           np.cos(polar) * np.ones_like(ring)), -1).reshape(-1, 3)
        if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
            return sphere * size
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            return sphere * size[0]
        return np.concatenate([sphere * size[0] + (0, 0, z) for z in (-size[1], size[1])])
    centre, half = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
    return centre + np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half


def _hull_outline(points: np.ndarray, top: float, device) -> Outline:
    """The Outline of the convex hull of xy points (N, 2)."""
    from scipy.spatial import ConvexHull

    hull = points[ConvexHull(points).vertices]  # counter-clockwise
    edges = np.roll(hull, -1, 0) - hull
    normals = np.stack((edges[:, 1], -edges[:, 0]), -1) / np.linalg.norm(edges, axis=-1, keepdims=True)
    dense = np.concatenate([np.linspace(v, v + e, max(2, int(np.ceil(np.linalg.norm(e) / 0.005))), endpoint=False)
                            for v, e in zip(hull, edges, strict=True)])
    as_tensor = partial(torch.as_tensor, dtype=torch.float32, device=device)
    return Outline(as_tensor(dense), as_tensor(hull), as_tensor(normals), top)


def _outline(model, name: str, joints: dict, device) -> Outline:
    data = mujoco.MjData(model)
    for joint, value in joints.items():
        data.qpos[model.joint(f"{name}/{joint}").qposadr[0]] = value
    mujoco.mj_forward(model, data)
    bodies = {b for b in range(model.nbody) if model.body(b).name.startswith(name + "/")}
    if not bodies:
        raise ValueError(f"no bodies of entity {name!r}")
    root = min(bodies)
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies]
    solid = [g for g in geoms if model.geom_contype[g] or model.geom_conaffinity[g]]
    rotation, origin = data.xmat[root].reshape(3, 3), data.xpos[root]
    points = np.concatenate([
        (_geom_points(model, g) @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g] - origin) @ rotation
        for g in solid or geoms])  # a flat marker without collision geoms: its visual geoms
    return _hull_outline(points[:, :2], float(points[:, 2].max()), device)


def prop_outline(env, name: str, joints: tuple = ()) -> Outline:
    """The top view of entity `name` (cached), with `joints` ((joint, value), ...) set, else at the model's zero."""
    cache = env.extras.setdefault("kuka_outlines", {})
    key = (name, tuple(joints))
    if key not in cache:
        cache[key] = _outline(env.sim.mj_model, name, dict(joints), env.device)
    return cache[key]


def _rotate(v: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """(V, 2) points in a prop frame -> (N, V, 2) rotated by each yaw."""
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    return torch.stack((c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]), -1)


def outline_inside(outline: Outline, xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Worlds where the whole outline at (xy, yaw) lies inside the object region."""
    points = xy[:, None] + _rotate(outline.points, yaw)
    return in_object_region(points.reshape(-1, 2)).reshape(len(xy), -1).all(-1)


def outline_separation(a: Outline, xy_a, yaw_a, b: Outline, xy_b, yaw_b) -> torch.Tensor:
    """A lower bound of the distance between two convex outlines (separating axes), negative when they overlap."""
    va, vb = xy_a[:, None] + _rotate(a.hull, yaw_a), xy_b[:, None] + _rotate(b.hull, yaw_b)

    def along(normals, first, second):  # gap from `first` to `second` along `first`'s edge normals
        reach = torch.einsum("nkd,nvd->nkv", normals, first).amax(-1)
        start = torch.einsum("nkd,nvd->nkv", normals, second).amin(-1)
        return (start - reach).amax(-1)

    return torch.maximum(along(_rotate(a.normals, yaw_a), va, vb), along(_rotate(b.normals, yaw_b), vb, va))


def _home_fingers(env):
    """The square under the home pose's TCP as an outline at its xy, and the fingertips' height."""
    if "kuka_home_fingers" not in env.extras:
        arm = arm_term(env)
        home = env.scene["robot"].data.default_joint_pos[:1, arm.arm_ids]
        tcp = arm.controller.tcp_pose(home.to(arm.controller.arm.skew.dtype))[0][0].float()  # OSC float, imp double
        square = torch.tensor([(-1, -1), (1, -1), (1, 1), (-1, 1)], dtype=torch.float32, device=env.device)
        normals = torch.tensor([(0, -1), (1, 0), (0, 1), (-1, 0)], dtype=torch.float32, device=env.device)
        outline = Outline(square * HOME_CLEAR, square * HOME_CLEAR, normals, 0.0)
        env.extras["kuka_home_fingers"] = (outline, tcp[:2], float(tcp[2]) - FINGER_DROP)
    return env.extras["kuka_home_fingers"]


@dataclass(frozen=True)
class Placement:
    """One prop of a layout. `z` is its root height over the table top; its yaw is drawn from `yaw`, about the
    direction from the robot base to the prop with `facing`; `joints` ((joint, value), ...) are its joints at reset
    where they change its outline (a drawer pulled out)."""

    name: str
    z: float
    yaw: tuple[float, float] = (-math.pi, math.pi)
    facing: bool = False
    joints: tuple = ()


def sample_layout(env, placements, count: int, generator, *, gap: float = GAP, obstacles: dict | None = None,
                  accept: Callable | None = None, tries: int = 500) -> dict:
    """Random layouts, per world: name -> (position (count, 3), yaw (count,)). Each prop in turn gets a centre
    uniform over the object region's rectangle and a yaw uniform in its range, redrawn until its whole outline lies
    inside the object region (docs/simulation.md), `gap` clear of the props before it and of `obstacles` (name ->
    (xy (count, 2), yaw (count,)) of props placed already), and, if it reaches up to the home pose's fingers, clear of
    the square under them. A world where a prop finds no room in `tries` draws, or whose finished layout
    `accept(layout)` rejects (a task's own condition, such as a reachable key pose; `layout` also holds the
    obstacles, as (xy, yaw)), is drawn again from its first prop."""
    device = env.device
    outlines = {p.name: prop_outline(env, p.name, p.joints) for p in placements}
    fixed = {name: (xy, yaw, prop_outline(env, name)) for name, (xy, yaw) in (obstacles or {}).items()}
    fingers, home_xy, finger_z = _home_fingers(env)
    low = torch.tensor((OBJECT_X[0], OBJECT_Y[0]), device=device)
    high = torch.tensor((OBJECT_X[1], OBJECT_Y[1]), device=device)
    xy = {p.name: torch.zeros((count, 2), device=device) for p in placements}
    yaw = {p.name: torch.zeros(count, device=device) for p in placements}
    todo = torch.arange(count, device=device)
    for _ in range(100):
        ok = torch.ones(len(todo), dtype=torch.bool, device=device)
        for i, placement in enumerate(placements):
            outline = outlines[placement.name]
            tall = TABLE_Z + placement.z + outline.top > finger_z - HOME_CLEAR_Z
            pending = ok.clone()
            for _ in range(tries):
                rows = pending.nonzero().squeeze(-1)
                if not len(rows):
                    break
                worlds = todo[rows]
                m = len(rows)
                p = low + (high - low) * torch.rand((m, 2), generator=generator, device=device)
                lo, hi = placement.yaw
                a = lo + (hi - lo) * torch.rand(m, generator=generator, device=device)
                if placement.facing:
                    a = a + torch.atan2(p[:, 1], p[:, 0])
                good = outline_inside(outline, p, a)
                for other in placements[:i]:
                    good &= outline_separation(outline, p, a, outlines[other.name], xy[other.name][worlds],
                                               yaw[other.name][worlds]) >= gap
                for other_xy, other_yaw, other in fixed.values():
                    good &= outline_separation(outline, p, a, other, other_xy[worlds], other_yaw[worlds]) >= gap
                if tall:
                    good &= outline_separation(outline, p, a, fingers, home_xy.expand(m, 2), a.new_zeros(m)) >= 0
                xy[placement.name][worlds[good]] = p[good]
                yaw[placement.name][worlds[good]] = a[good]
                pending[rows[good]] = False
            ok &= ~pending
        if accept is not None and ok.any():
            kept = todo[ok]
            judged = {name: (other_xy[kept], other_yaw[kept]) for name, (other_xy, other_yaw, _) in fixed.items()}
            judged |= {p.name: (_position(xy[p.name][kept], p.z), yaw[p.name][kept]) for p in placements}
            ok[ok.clone()] = accept(judged)
        todo = todo[~ok]
        if not len(todo):
            break
    else:
        raise RuntimeError(f"No clear layout for {[p.name for p in placements]}")
    return {p.name: (_position(xy[p.name], p.z), yaw[p.name]) for p in placements}


def tcp_reachable(points: torch.Tensor, margin: float = REACH_MARGIN) -> torch.Tensor:
    """TCP positions (..., 3) at least `margin` inside the TCP workspace's box, far arc and near arc: a task's key
    poses, checked at reset."""
    w = TCP_WORKSPACE
    r = points[..., :2].norm(dim=-1)
    return ((points[..., 0] >= w.x[0] + margin) & (points[..., 1].abs() <= w.y[1] - margin) & (r <= w.r_max - margin)
            & (r >= w.min_reach(points[..., 2].contiguous()) + margin))


def _position(xy, z):
    return torch.cat((xy, torch.full_like(xy[:, :1], TABLE_Z + z)), -1)


def apply_layout(env, ids, layout: dict) -> None:
    for name, (position, yaw) in layout.items():
        write_state(env, name, ids, position, yaw_quaternion(yaw))
