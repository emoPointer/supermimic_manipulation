"""Printed parts at runtime: reads a task's assets/parts.json and the same STL files the printer gets.

Visual geoms (the print mesh, group 2) are seen by cameras; collision geoms (group 3) are not. The body inertial
comes from the manifest, so geoms carry no mass. PLA contact values are nominal until the friction tests.

Owns `load_parts`, `add_part`, `set_inertial`, `free_part_cfg`, `fixed_part_cfg` and the geom groups. It does not
generate the files (clab.env.cad, through `clab assets build <task>`).

    from clab.env.parts import fixed_part_cfg, free_part_cfg, load_parts
    parts = load_parts(ASSETS); box = free_part_cfg(parts["box"], "box")

parts.json is in metres and kilograms in each part's own frame; the STL files are millimetres, loaded at 0.001.
"""

from __future__ import annotations

import json
from pathlib import Path

import mujoco
import numpy as np
from mjlab.entity import EntityCfg

from clab.camera import rotation_quaternion

MM = (0.001, 0.001, 0.001)
PLA_FRICTION = (1.0, 0.005, 0.0001)  # sliding, torsional, rolling: nominal until the incline tests
VISUAL_GROUP = 2
COLLISION_GROUP = 3
_TYPES = {"box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
          "sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}


def load_parts(folder: Path) -> dict:
    """The manifest of a task's assets folder, each record with its folder attached."""
    folder = Path(folder)
    parts = json.loads((folder / "parts.json").read_text())
    return {name: {**part, "folder": folder} for name, part in parts.items()}


def _mesh(spec: mujoco.MjSpec, name: str, folder: Path, file: str) -> None:
    key = f"{name}.stl"
    spec.assets[key] = (folder / file).read_bytes()
    spec.add_mesh(name=name, file=key, scale=MM)


def add_part(spec: mujoco.MjSpec, body, part: dict, *, name: str, friction=PLA_FRICTION, rgba=None,
             pos=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)) -> None:
    """Attach a part's visual and collision geoms to `body`, at `pos`, `quat` in the body frame. `name` prefixes the
    geoms. Set the body's inertial with `set_inertial`; this adds none."""
    folder = part["folder"]
    _mesh(spec, f"{name}_visual", folder, part["file"])
    body.add_geom(name=f"{name}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_visual", pos=pos,
                  quat=quat, contype=0, conaffinity=0, group=VISUAL_GROUP, mass=0.0,
                  rgba=rgba if rgba is not None else part["rgba"])
    offset, rotation = np.asarray(pos, float), np.empty(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(quat, float))
    rotation = rotation.reshape(3, 3)
    for index, collider in enumerate(part["colliders"]):
        common = dict(name=f"{name}_collision_{index}", group=COLLISION_GROUP, mass=0.0, friction=friction,
                      rgba=(0.15, 0.85, 0.35, 0.35))
        if collider["type"] == "mesh":
            _mesh(spec, f"{name}_collision_{index}", folder, collider["file"])
            body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_collision_{index}", pos=pos, quat=quat,
                          **common)
            continue
        combined = np.empty(4)
        mujoco.mju_mulQuat(combined, np.asarray(quat, float), np.asarray(collider["quat"], float))
        body.add_geom(type=_TYPES[collider["type"]], size=collider["size"], pos=offset + rotation @ collider["pos"],
                      quat=combined, **common)


def set_inertial(body, part: dict, mass: float | None = None) -> None:
    """Body inertial from the manifest; `mass` overrides it at the same uniform density (a weighed part)."""
    scale = 1.0 if mass is None else mass / part["mass"]
    principal, axes = np.linalg.eigh(np.asarray(part["inertia"]) * scale)
    axes[:, 0] *= np.sign(np.linalg.det(axes))
    body.explicitinertial = True
    body.mass, body.ipos, body.inertia = part["mass"] * scale, part["com"], principal
    body.iquat = rotation_quaternion(axes)


def free_part_cfg(part: dict, name: str, *, mass=None, friction=PLA_FRICTION, rgba=None) -> EntityCfg:
    """A loose printed part as an entity: a free body named `name`."""

    def spec_fn():
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name=name)
        body.add_freejoint(name=f"{name}_free")
        add_part(spec, body, part, name=name, friction=friction, rgba=rgba)
        set_inertial(body, part, mass)
        return spec

    return EntityCfg(spec_fn=spec_fn)


def fixed_part_cfg(parts: dict[str, dict], name: str, *, friction=PLA_FRICTION) -> EntityCfg:
    """Printed parts bolted together and clamped to the table: a mocap body named `name` that only resets move."""

    def spec_fn():
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name=name, mocap=True)
        for label, part in parts.items():
            add_part(spec, body, part, name=label, friction=friction)
        return spec

    return EntityCfg(spec_fn=spec_fn)
