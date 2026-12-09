"""The KUKA cell (iiwa 7 + 2F-85 on the 1.2 x 0.9 m breadboard table, D455 on its stand) as an mjlab scene.

World = the robot base frame iiwa_link_0 (metres, z up). The layout gives the table pose and size, the
robot's base plate and the D455 stand: assets/layout.json by default, the mjlab-style sim domain,
or the scene.json of a cell bundle (written by the bundle tools' seg_bind.py from the registered
reconstruction), which adds Gaussian appearance (static.ply, robot.ply and robot_bindings.npz for
clab.render.splats). Camera sensors: the D405 wrist camera and the D455 environment camera from
the hand-eye calibrations (clab.cell.cameras), plus an overview. docs/simulation.md describes the cell;
docs/task_authoring.md is the guide for task authors.

Owns `make_scene_cfg` (the mjlab SceneCfg), the fixtures (`fixture_spec`, `d455_stand_geoms`) and the sensors'
geom groups. It adds no task props and no actions (env.make does).

    from clab.cell.scene import make_scene_cfg
    scene = make_scene_cfg(num_envs=4, width=320, height=180, actuation="torque")
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from mjlab.entity import EntityCfg
from mjlab.scene import SceneCfg
from mjlab.sensor.camera_sensor import CameraSensorCfg

from clab.camera import attach_cameras, rotation_quaternion
from clab.cell.cameras import load_hand_eye
from clab.cell.layout import load_layout
from clab.cell.robot import LENS_HOUSING_GROUP, robot_cfg

SENSOR_GEOM_GROUPS = (0, 2)  # mjlab needs one set for all sensors; this one leaves out LENS_HOUSING_GROUP
GREY_TOP = (0.62, 0.63, 0.64, 1.0)  # aluminium breadboard
BLACK = (0.08, 0.08, 0.09, 1.0)
SILVER = (0.70, 0.71, 0.73, 1.0)  # D455 housing
# D455 housing (124 x 26 x 29 mm) in the colour optical frame: its centre sits 17.5 mm along optical x from the
# RGB lens (RGB module next to the right imager) and 10.8 mm behind it
D455_HOUSING_CENTRE = np.array([0.0175, 0.0, -0.0108])
D455_HOUSING_HALF = np.array([0.062, 0.0145, 0.013])
D455_LENS_GEOMS = ("d455_housing", "d455_front")


def d455_stand_geoms(layout: dict) -> list[dict]:
    """The D455 stand as MuJoCo primitives in iiwa_link_0: foot, two-section telescopic pole, the mount arm from
    the pole top to the housing back, the silver housing and its black front. Shared by the sim fixtures and
    the Gaussian extraction (the bundle tools' seg_bind.py), so both domains use one geometry."""
    s, top = layout["d455_stand"], layout["table"]["top_z"]
    x, y = s["base_xy"]
    foot_top = top + s["foot_height"]
    split = s.get("split_z", foot_top + 0.45 * (s["top_z"] - foot_top))
    T = load_hand_eye("env").parent_from_optical
    R = T[:3, :3]
    centre = R @ D455_HOUSING_CENTRE + T[:3, 3]
    back = centre - R[:, 2] * D455_HOUSING_HALF[2]
    front = centre + R[:, 2] * (D455_HOUSING_HALF[2] + 0.0005)
    quat = tuple(rotation_quaternion(R))
    cyl = mujoco.mjtGeom.mjGEOM_CYLINDER
    return [
        dict(name="d455_stand_foot", type=cyl, size=(s["foot_radius"], s["foot_height"] / 2, 0),
             pos=(x, y, top + s["foot_height"] / 2), rgba=BLACK),
        dict(name="d455_stand_pole", type=cyl, size=(s["pole_radius"], (split - foot_top) / 2, 0),
             pos=(x, y, (split + foot_top) / 2), rgba=BLACK),
        dict(name="d455_stand_pole_upper", type=cyl,
             size=(s.get("upper_radius", 0.85 * s["pole_radius"]), (s["top_z"] - split) / 2, 0),
             pos=(x, y, (s["top_z"] + split) / 2), rgba=BLACK),
        dict(name="d455_mount", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(s.get("mount_radius", 0.012), 0, 0),
             fromto=(x, y, s["top_z"], *back), rgba=BLACK),
        dict(name="d455_housing", type=mujoco.mjtGeom.mjGEOM_BOX, size=tuple(D455_HOUSING_HALF), pos=tuple(centre),
             quat=quat, rgba=SILVER),
        dict(name="d455_front", type=mujoco.mjtGeom.mjGEOM_BOX,
             size=(D455_HOUSING_HALF[0] - 0.002, D455_HOUSING_HALF[1] - 0.002, 0.0005), pos=tuple(front), quat=quat,
             rgba=BLACK),
    ]


def _yaw_quat(deg):
    a = np.radians(deg) / 2
    return (np.cos(a), 0.0, 0.0, np.sin(a))


def fixture_spec(layout: dict) -> mujoco.MjSpec:
    """Table (top slab + legs), the robot base plate and the D455 stand, all static; every geom is a collision
    volume (the Gaussian domain's fixture splats lie on them)."""
    spec = mujoco.MjSpec()
    t = layout["table"]
    body = spec.worldbody.add_body(name="table", pos=(*t["centre_xy"], 0.0), quat=_yaw_quat(t["yaw_deg"]))
    L, W = t["size"]
    body.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=(L / 2, W / 2, t["thickness"] / 2),
                  pos=(0, 0, t["top_z"] - t["thickness"] / 2), rgba=GREY_TOP, density=0,
                  friction=(1.0, 0.005, 0.0001))
    leg_h = t["height"] - t["thickness"]
    for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1)), 1):
        body.add_geom(name=f"table_leg_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
                      size=(t["leg_width"] / 2, t["leg_width"] / 2, leg_h / 2),
                      pos=(sx * (L / 2 - t["leg_inset"]), sy * (W / 2 - t["leg_inset"]),
                           t["top_z"] - t["thickness"] - leg_h / 2), rgba=BLACK, density=0)
    p = layout["base_plate"]
    plate = spec.worldbody.add_body(name="base_plate", pos=(*p["centre_xy"], 0.0), quat=_yaw_quat(p["yaw_deg"]))
    plate.add_geom(name="base_plate", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=(p["size"][0] / 2, p["size"][1] / 2, (p["top_z"] - t["top_z"]) / 2),
                   pos=(0, 0, (p["top_z"] + t["top_z"]) / 2), rgba=BLACK, density=0)
    stand = spec.worldbody.add_body(name="d455_stand")
    for g in d455_stand_geoms(layout):
        geom = stand.add_geom(**g, density=0)
        if g["name"] in D455_LENS_GEOMS:
            geom.group = LENS_HOUSING_GROUP
    return spec


def camera_look_at(eye, target, fovy=55.0):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = eye - target  # MuJoCo camera looks along -z
    z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z)
    x /= np.linalg.norm(x)
    R = np.column_stack([x, np.cross(z, x), z])
    return tuple(eye), tuple(rotation_quaternion(R)), fovy


def make_scene_cfg(folder: Path | None = None, *, width=640, height=360, num_envs=1, appearance=False,
                   joint_pos=None, actuation="position", cameras=False) -> SceneCfg:
    """The cell from the tracked layout (folder=None) or a bundle. actuation="torque" gives the arm motors for
    clab.cell.control.osc_action_cfg, "position" the cabinet's joint impedance. appearance=True moves
    the robot and fixture visuals out of the sensor cameras' geom groups (the Gaussians replace them);
    physics and collisions are unchanged. cameras=True enables the three image sensors."""
    layout = load_layout(folder)
    wrist = load_hand_eye("wrist", width, height)
    env = load_hand_eye("env", width, height)
    robot = robot_cfg(joint_pos=joint_pos, gripper_yaw=np.radians(layout["robot"].get("gripper_yaw_deg", 0.0)),
                      cameras=[wrist], actuation=actuation)

    def world_spec():
        spec = fixture_spec(layout)
        attach_cameras(spec, (env,), frame_bodies={"iiwa_link_0": "world"})
        return spec

    def configure(spec):
        for geom in spec.geoms:
            if geom.group == 3:
                continue
            # by body as well as by name: the 2F-85's visual meshes have no names
            if appearance and any(n.startswith(("robot/", "fixtures/")) for n in (geom.name, geom.parent.name)):
                geom.group = 4
        spec.visual.headlight.ambient[:] = (0.45, 0.45, 0.45)
        spec.visual.headlight.diffuse[:] = (0.55, 0.55, 0.55)

    sensors = []
    if cameras:
        sensors = [CameraSensorCfg(name=c.name, camera_name=f"{entity}/{c.name}", width=c.width, height=c.height,
                                   data_types=("rgb", "depth"), enabled_geom_groups=SENSOR_GEOM_GROUPS, use_shadows=False)
                   for entity, c in (("robot", wrist), ("fixtures", env))]
        pos, quat, fovy = camera_look_at((1.55, -1.1, 0.95), (0.45, 0.0, 0.15))
        sensors.append(CameraSensorCfg(name="overview", pos=pos, quat=quat, fovy=fovy, width=width, height=height,
                                       data_types=("rgb", "depth"), enabled_geom_groups=SENSOR_GEOM_GROUPS,
                                       use_shadows=False))
    return SceneCfg(num_envs=num_envs, terrain=None,
                    entities={"fixtures": EntityCfg(spec_fn=world_spec), "robot": replace(robot)},
                    sensors=tuple(sensors), spec_fn=configure)
