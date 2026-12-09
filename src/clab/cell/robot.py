"""KUKA LBR iiwa 7 R800 with the cell's tool (Robotiq coupling, 2F-85, printed D405 mount, D405) as a
reusable mjlab entity.

Arm: the lbr-stack URDF (collision STL as collision, its COLLADA visuals converted to OBJ per material by
the bundle tools' prepare_kuka_scene_assets.py). Gripper: MuJoCo Menagerie robotiq_2f85 (four-bar
linkage closed by equality constraints, BSD-2-Clause), its `base` frame COUPLING_HEIGHT out along the
flange z axis; its general actuator is replaced by the equivalent position actuator on the driver tendon
(kp 100, kv 10, 0 open .. 0.8 rad closed). The coupling, mount, D405, spacers and screws are fixed geoms of
the gripper base (their CAD is in that frame). The D405 colour camera hangs on iiwa_link_flange at the
eye-in-hand calibration (the real client's hand_eye/wrist1).

Dynamics (clab.cell.dynamics): identified inertials, measured tool payload, friction and rotor
inertia. Links 1-7 are gravity compensated as the cabinet does; the tool's weight is left to the
controller, as on the robot. `actuation` selects the arm's actuators: "position" (the cabinet's joint
impedance, `iiwa_A*_position`) or "torque" (`iiwa_A*_motor`, data-sheet limits, for the OSC term).

Owns `robot_cfg` (the mjlab EntityCfg), `robot_spec` / `nominal_spec` (the MjSpec) and the asset paths. It does not
choose a controller (cell.control) or place the robot in a scene (cell.scene).

    from clab.cell.robot import robot_cfg
    robot = robot_cfg(actuation="torque")

Base frame iiwa_link_0; metres, radians, kilograms.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    from mjlab.entity import EntityCfg

from clab.camera import CameraCalibration, attach_cameras, rotation_quaternion
from clab.cell.control import PHYSICS_DT
from clab.cell.dynamics import (
    ARM_ARMATURE,
    ARM_FRICTIONLOSS,
    ARM_KP,
    MOTOR_DELAY_S,
    arm_damping,
    load_dynamics,
)
from clab.cell.names import (
    ARM_EFFORT_LIMIT,
    ARM_JOINTS,
    CAPTURE_POSE_DEG,
    COUPLING_HEIGHT,
    FLANGE_BODY,
    GRIPPER_ACTUATOR,
    GRIPPER_BASE,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    GRIPPER_PREFIX,
    GRIPPER_TENDON,
    ROOT_BODY,
    TCP_IN_FLANGE,
    TCP_SITE,
)

ASSETS = Path(__file__).resolve().parent / "assets"
URDF = ASSETS / "lbr_iiwa7_r800/iiwa7_r800.urdf"
VISUAL_OBJ = ASSETS / "lbr_iiwa7_r800/meshes/visual_obj"
GRIPPER_XML = ASSETS / "robotiq_2f85/2f85.xml"
TOOL = ASSETS / "tool"
ACTUATION = ("position", "torque")
MEDIA_FLANGE = (0.0324, 0.026)  # radius and length of the media flange cylinder (not in the URDF meshes)
LENS_HOUSING_GROUP = 1  # the calibrated lenses sit behind these faces, so camera sensors skip the group
TOOL_PARTS = {  # gripper-base-frame CAD: rgba, collides
    "coupling": ((0.12, 0.12, 0.12, 1.0), True),
    "mount": ((0.75, 0.12, 0.16, 1.0), True),  # printed (red PLA)
    "d405": ((0.30, 0.30, 0.32, 1.0), True),
    "spacers": ((0.75, 0.12, 0.16, 1.0), False),
    "screws": ((0.55, 0.55, 0.57, 1.0), False),
}


def _arm_spec(actuation: str) -> mujoco.MjSpec:
    root = ET.parse(URDF).getroot()
    for link in root.iter("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
    mj = ET.SubElement(root, "mujoco")
    ET.SubElement(mj, "compiler", meshdir=str(URDF.parent), strippath="false", discardvisual="true",
                  fusestatic="false")
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.compiler.discardvisual = False  # keep the visual geoms added below (and the gripper's)
    for geom in spec.geoms:
        geom.group = 3
    parts = json.loads((VISUAL_OBJ / "parts.json").read_text())
    for k in range(8):
        body = spec.body(f"iiwa_link_{k}")
        # URDF visual origins equal the collision origins: reuse the collision geom's frame
        frame = next(g for g in spec.geoms if g.parent.name == body.name)
        for part in parts[f"link_{k}"]:
            name = part["file"].removesuffix(".obj")
            spec.add_mesh(name=f"{name}_visual", file=str(VISUAL_OBJ / part["file"]))
            body.add_geom(name=f"{name}_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{name}_visual",
                          pos=frame.pos, quat=frame.quat, rgba=part["rgba"], contype=0, conaffinity=0,
                          group=2, mass=0.0)
    radius, length = MEDIA_FLANGE
    spec.body(FLANGE_BODY).add_geom(name="media_flange", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                    size=(radius, length / 2, 0), pos=(0, 0, -length / 2),
                                    rgba=(0.7, 0.7, 0.72, 1.0), mass=0.0)
    # MuJoCo's parent filter skips bodies welded to the world, and the two hulls overlap by 10 mm: a permanent
    # contact that holds A1
    spec.add_exclude(bodyname1=ROOT_BODY, bodyname2="iiwa_link_1")
    tcp = spec.body(FLANGE_BODY).add_site(name=TCP_SITE, pos=TCP_IN_FLANGE, size=(0.004, 0.0, 0.0),
                                          rgba=(1.0, 0.2, 0.2, 1.0), group=4)
    if tcp is None:
        raise RuntimeError("TCP site not created")
    for k, joint in enumerate(ARM_JOINTS):
        spec.joint(joint).armature = ARM_ARMATURE[k]
        spec.joint(joint).frictionloss = ARM_FRICTIONLOSS[k]
        spec.joint(joint).damping = (arm_damping(actuation)[k], 0.0, 0.0)
        name = f"{joint}_{'motor' if actuation == 'torque' else 'position'}"
        actuator = spec.add_actuator(name=name, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        if actuation == "torque":
            actuator.set_to_motor()
            actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            actuator.ctrlrange = (-ARM_EFFORT_LIMIT[k], ARM_EFFORT_LIMIT[k])
        else:
            actuator.set_to_position(kp=ARM_KP[k], dampratio=1.0)
        actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        actuator.forcerange = (-ARM_EFFORT_LIMIT[k], ARM_EFFORT_LIMIT[k])
    # Sunrise compensates the arm's weight; the tool's is part of the plant
    for k in range(1, 8):
        spec.body(f"iiwa_link_{k}").gravcomp = 1.0
    return spec


def _gripper_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(GRIPPER_XML))
    for mesh in spec.meshes:  # absolute paths: the arm spec's meshdir applies after attaching
        mesh.file = str(GRIPPER_XML.parent / spec.meshdir / mesh.file)
    spec.meshdir = ""
    mount = spec.body("base_mount")
    for geom in [g for g in spec.geoms if g.parent.name == "base_mount"]:
        spec.delete(geom)
    mount.pos = (0.0, 0.0, 0.0)
    base = spec.body("base")
    base.pos, base.quat = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    for name, (rgba, collides) in TOOL_PARTS.items():
        spec.add_mesh(name=f"tool_{name}", file=str(TOOL / f"{name}.stl"))
        base.add_geom(name=f"tool_{name}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"tool_{name}",
                      rgba=rgba, mass=0.0, contype=int(collides), conaffinity=int(collides),
                      group=LENS_HOUSING_GROUP if name == "d405" else 0)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    actuator = spec.add_actuator(name=GRIPPER_ACTUATOR.removeprefix(GRIPPER_PREFIX), target="split",
                                 trntype=mujoco.mjtTrn.mjTRN_TENDON)
    actuator.set_to_position(kp=100.0, kv=10.0)
    actuator.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
    actuator.ctrlrange = (GRIPPER_OPEN, GRIPPER_CLOSED)
    actuator.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
    actuator.forcerange = (-5.0, 5.0)
    return spec


def wrist_camera(width: int = 640, height: int = 360) -> CameraCalibration:
    """D405 colour camera from the eye-in-hand result, intrinsics scaled to width x height."""
    from clab.cell.cameras import load_hand_eye

    return load_hand_eye("wrist", width, height)


def nominal_spec(*, gripper_yaw: float = 0.0, cameras=None, actuation: str = "position") -> mujoco.MjSpec:
    """Arm + tool + gripper with the URDF and Menagerie inertials; gripper_yaw [rad] rotates the 2F-85
    about the flange axis."""
    if actuation not in ACTUATION:
        raise ValueError(f"actuation must be one of {ACTUATION}")
    spec = _arm_spec(actuation)
    frame = spec.body(FLANGE_BODY).add_frame(
        pos=(0.0, 0.0, COUPLING_HEIGHT), quat=(np.cos(gripper_yaw / 2), 0.0, 0.0, np.sin(gripper_yaw / 2)))
    spec.attach(_gripper_spec(), prefix=GRIPPER_PREFIX, frame=frame)
    if spec.body(GRIPPER_BASE) is None:
        raise RuntimeError("2F-85 attachment failed")
    if cameras:
        attach_cameras(spec, tuple(cameras), frame_bodies={FLANGE_BODY: FLANGE_BODY})
    for key in list(spec.keys):
        spec.delete(key)
    spec.option.timestep = 0.002
    return spec


def robot_spec(*, gripper_yaw: float = 0.0, cameras=None, actuation: str = "position") -> mujoco.MjSpec:
    """nominal_spec with the plant inertials of assets/calibration/dynamics.json."""
    spec = nominal_spec(gripper_yaw=gripper_yaw, cameras=cameras, actuation=actuation)
    for name, inertial in load_dynamics()["plant_inertials"].items():
        xx, yy, zz, xy, xz, yz = inertial["inertia"]
        principal, axes = np.linalg.eigh([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        axes[:, 0] *= np.sign(np.linalg.det(axes))
        body = spec.body(name)
        body.explicitinertial = True
        body.mass, body.ipos, body.inertia = inertial["mass"], inertial["com"], principal
        body.iquat, body.fullinertia = rotation_quaternion(axes), (np.nan,) * 6  # the URDF's is full
    return spec


def robot_cfg(*, pose=None, joint_pos=None, gripper_yaw: float = 0.0, cameras=None, actuation: str = "position",
              motor_delay_s=MOTOR_DELAY_S) -> EntityCfg:
    """mjlab entity at `pose` (4x4 world-from-iiwa_link_0, default identity), starting at the 2026-10-30
    capture pose with the fingers open. Torque actuation delays each joint by motor_delay_s, rounded to
    physics steps."""
    from mjlab.actuator.actuator import TransmissionType
    from mjlab.actuator.xml_actuator import XmlActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    pose = np.eye(4) if pose is None else np.asarray(pose, dtype=float)
    q = np.radians(CAPTURE_POSE_DEG) if joint_pos is None else np.asarray(joint_pos, dtype=float)
    arm = (XmlActuatorCfg(target_names_expr=("iiwa_A[1-7]",)),)
    if actuation == "torque":
        lags = [round(delay / PHYSICS_DT) for delay in motor_delay_s]
        arm = tuple(XmlActuatorCfg(target_names_expr=(joint,), delay_min_lag=lag, delay_max_lag=lag)
                    for joint, lag in zip(ARM_JOINTS, lags, strict=True))
    return EntityCfg(
        spec_fn=lambda: robot_spec(gripper_yaw=gripper_yaw, cameras=cameras, actuation=actuation),
        init_state=EntityCfg.InitialStateCfg(
            pos=tuple(pose[:3, 3]),
            rot=tuple(rotation_quaternion(pose[:3, :3])),
            joint_pos=dict(zip(ARM_JOINTS, q.tolist(), strict=True)),
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=(
                *arm,
                XmlActuatorCfg(target_names_expr=(GRIPPER_TENDON,), transmission_type=TransmissionType.TENDON),
            ),
        ),
    )
