"""DoorOpen on the KUKA cell: swing the door of the real toy microwave (cad.py, from its scan) open by at least
40 degrees and let go.

The cabinet is clamped to the table (mocap), the hinge on its +y edge, wholly inside the object region at any yaw.
A placement is kept only if the handle's whole arc to beyond the expert's opening stays inside the TCP workspace and
its near arc.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("door_open")
    clab expert door_open --controller imp --out ROLLOUTS
"""

import math
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from clab.cell.workspace import TABLE_Z, TCP_WORKSPACE
from clab.env.parts import add_part, load_parts
from clab.env.placement import Placement, apply_layout, sample_layout
from clab.env.task import Task, robot_touches
from clab.expert import Expert, fold_yaw, open_gripper, pick, planar_yaw, rise, settle, turn_about_z

ASSETS = Path(__file__).resolve().parent / "assets"
PARTS = load_parts(ASSETS)
HINGE = tuple(PARTS["carcass"]["hinge"])  # door frame (hinge axis) in the cabinet frame
BAR = tuple(PARTS["handle"]["bar"])  # pull bar axis in the door frame
BAR_TOP = PARTS["handle"]["bar_top"]  # over the cabinet bottom
GRASP_Z = BAR_TOP - 0.025  # TCP over the cabinet bottom: pads just under the pull's upper arm
# New pull: saved-state roof-contact checks need 3 mm outward clearance; 4 mm leaves 3.3 mm pad/bar overlap margin.
GRASP_OUT = 0.004
GRASP_BAR = (BAR[0] - GRASP_OUT, BAR[1])
OPEN_RANGE = (0.0, math.radians(110.0))  # PLACEHOLDER stops; the real hinge opens further
SUCCESS_ANGLE = math.radians(40.0)
EXPERT_ANGLE = math.radians(45.0)
# Placeholders until the real hinge is measured (push-pull gauge, free-decay video)
HINGE_FRICTIONLOSS = 0.05  # [N m]
HINGE_DAMPING = 0.02  # [N m s/rad]
ARC_CHECK = math.radians(47.0)  # placements must keep the handle reachable this far open
REACH_MARGIN = 0.015  # [m] inside x >= 0.40 + this, the near arc + this
FAR_R = 0.72  # design: fixture key points within r <= 0.72


def _inertial(records) -> dict:
    """Mass, centre of mass and inertia about it of rigidly joined parts, all in one frame."""
    mass = sum(r["mass"] for r in records)
    com = sum(r["mass"] * np.asarray(r["com"]) for r in records) / mass
    inertia = np.zeros((3, 3))
    for r in records:
        d = np.asarray(r["com"]) - com
        inertia += np.asarray(r["inertia"]) + r["mass"] * (d @ d * np.eye(3) - np.outer(d, d))
    return {"mass": mass, "com": com.tolist(), "inertia": inertia.tolist()}


def cabinet_cfg() -> EntityCfg:
    parts = PARTS

    def spec_fn():
        spec = mujoco.MjSpec()
        spec.compiler.degree = False
        root = spec.worldbody.add_body(name="cabinet", mocap=True)
        for name in ("carcass", "display", "dial"):
            add_part(spec, root, parts[name], name=name)
        door = root.add_body(name="door", pos=HINGE)
        # Positive = open: the free edge swings towards the robot, clockwise seen from above
        door.add_joint(name="hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 0, -1), limited=True,
                       range=OPEN_RANGE, damping=HINGE_DAMPING, frictionloss=HINGE_FRICTIONLOSS)
        add_part(spec, door, parts["door"], name="door")
        add_part(spec, door, parts["handle"], name="handle")
        inertial = _inertial((parts["door"], parts["handle"]))
        principal, axes = np.linalg.eigh(np.asarray(inertial["inertia"]))
        axes[:, 0] *= np.sign(np.linalg.det(axes))
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, axes.flatten())
        door.explicitinertial = True
        door.mass, door.ipos, door.inertia, door.iquat = inertial["mass"], inertial["com"], principal, quat
        # The retained hinge constrains the door; its offset proxy frame overlaps the carcass.
        spec.add_exclude(bodyname1="cabinet", bodyname2="door")
        return spec

    return EntityCfg(spec_fn=spec_fn, init_state=EntityCfg.InitialStateCfg(joint_pos={"hinge": 0.0}),
                     articulation=EntityArticulationInfoCfg(actuators=()))


def entities():
    return {"cabinet": cabinet_cfg()}


def _handle_arc(position, yaw, angles):
    """Grasp TCP xy (count, angles, 2), including its outward offset, for roots, yaws and door angles."""
    hinge = position.new_tensor(HINGE[:2])
    bar = position.new_tensor(GRASP_BAR)
    c, s = angles.cos(), -angles.sin()  # door angle turns about -z
    swung = torch.stack((c * bar[0] - s * bar[1], s * bar[0] + c * bar[1]), -1) + hinge  # (A, 2) cabinet frame
    cy, sy = yaw.cos()[:, None], yaw.sin()[:, None]
    x = cy * swung[None, :, 0] - sy * swung[None, :, 1]
    y = sy * swung[None, :, 0] + cy * swung[None, :, 1]
    return torch.stack((x, y), -1) + position[:, None]


def reachable(position, yaw) -> torch.Tensor:
    """Placements whose handle stays inside the TCP workspace from closed to ARC_CHECK open."""
    angles = torch.linspace(0.0, ARC_CHECK, 13, device=position.device)
    xy = _handle_arc(position, yaw, angles)
    r = xy.norm(dim=-1)
    near = float(TCP_WORKSPACE.min_reach(torch.tensor([TABLE_Z + GRASP_Z]))[0])
    inside = (xy[..., 0] >= TCP_WORKSPACE.x[0] + REACH_MARGIN) & (r >= near + REACH_MARGIN) & (r <= FAR_R)
    return inside.all(-1)


LAYOUT = (Placement("cabinet", z=0.0),)


def randomize(env, ids, generator):
    layout = sample_layout(env, LAYOUT, len(ids), generator,
                           accept=lambda layout: reachable(layout["cabinet"][0][:, :2], layout["cabinet"][1]))
    apply_layout(env, ids, layout)
    cabinet = env.scene["cabinet"]
    zero = torch.zeros((len(ids), 1), device=env.device)
    cabinet.write_joint_state_to_sim(zero, zero, env_ids=ids)


def door_angle(env) -> torch.Tensor:
    return env.scene["cabinet"].data.joint_pos[:, 0]


def success(env):
    data = env.scene["cabinet"].data
    still = data.joint_vel[:, 0].abs() <= 0.1
    return (data.joint_pos[:, 0] >= SUCCESS_ANGLE) & still & ~robot_touches(env, "cabinet")


def grasp(ctx):
    """TCP just outward of the bar axis; equivalent jaw yaw nearest home keeps J7 away from its limit."""
    position, rotation = ctx.pose("cabinet", "door")
    local = position.new_tensor((*GRASP_BAR, GRASP_Z))
    return position + (rotation @ local[:, None]).squeeze(-1), fold_yaw(planar_yaw(rotation), math.pi)


def hinge_point(ctx):
    return ctx.pose("cabinet", "door")[0]


def swing_angle(ctx):
    """About world z: the door's opening turns about -z."""
    return -(EXPERT_ANGLE - door_angle(ctx.env))


def expert(env):
    swing = turn_about_z(swing_angle, rate=0.25, name="swing", center=hinge_point, rot_tol=0.04)
    swing.tol = 0.008
    return Expert(env, [settle(), *pick(grasp)[:3], swing, open_gripper(), rise(0.10)])


TASK = Task(
    name="door_open", horizon_s=20.0, instruction="Open the door of the toy microwave",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=("cabinet",),
)  # PLACEHOLDERS: door and pull mass, hinge friction and damping, wall thickness
