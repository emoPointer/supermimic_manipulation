"""GearMesh on the KUKA cell: lower the loose gear over the steel pin so it meshes with the gear on the bearing.

The base plate is clamped anywhere in the object region; its fixed gear turns passively on a hinge (a printed axle). The
expert grasps the gear by its boss, turns it so a tooth gap faces the fixed gear's tooth (from true state), then
lowers it onto the pin with position and yaw servoing.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("gear_mesh")
    clab expert gear_mesh --controller imp --out ROLLOUTS
"""

from dataclasses import replace
from pathlib import Path

import mujoco
import torch
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.cell.workspace import TABLE_Z
from clab.env.parts import add_part, free_part_cfg, load_parts, set_inertial
from clab.env.placement import Placement, apply_layout, sample_layout
from clab.env.task import Task, at_rest, robot_touches, rotation_z
from clab.expert import (
    CLOSE,
    Expert,
    Phase,
    fold_yaw,
    object_goal_tcp,
    open_gripper,
    pick,
    planar_yaw,
    rise,
    settle,
)

ASSETS = Path(__file__).resolve().parent / "assets"
# Geometry as in cad.py, base-plate frame (plate bottom centre)
TEETH = 18
CENTRE_DISTANCE = 0.054  # sum of the two 27 mm pitch radii
SEAT_Z = 0.0076  # gear bottoms: 6 mm plate + 1.6 mm collars
PIN_TOP = SEAT_Z + 0.025  # printed 10 mm pin, 25 mm above the seat; its collider is in the base part
HINGE_DAMPING = 1e-4  # [N m s/rad] PLACEHOLDER, printed plain bearing not measured
HINGE_FRICTIONLOSS = 1e-3  # [N m] PLACEHOLDER, printed plain bearing not measured (PLA on PLA: about 4e-4)
# Friction regularisation scales with inverse inertia: on this light gear the default turns dry friction into a
# damper far weaker than HINGE_DAMPING, so stiffen it for frictionloss to mean what it says
HINGE_FRICTION_SOLIMP = (0.9999, 0.9999, 0.001, 0.5, 2.0)
GRASP_Z = 0.036  # TCP over the gear bottom: pads reach about 19 mm below the TCP at this width, 5 mm over the teeth
HOVER = 0.045  # gear bottom over the seat after the carry: 20 mm above the pin top
ENTRY = 0.028  # second alignment, 3 mm above the pin top
INSERT_SPEED = 0.02  # [m/s] ramp of the insertion target: a full-speed drop lags 4 mm sideways
SEATED_TOL = 0.002
MESH_TOL = 0.026  # [rad] 1.5 deg of tooth phase; backlash and bore play allow about 0.6 deg seated
BORE_TOL = 0.001  # pin axis inside the bore: 0.4 mm clearance, 0.19 mm polygon corners, contact softness
YAW_GAIN, YAW_LIMIT = 0.05, 0.05  # yaw servo on the gear; it lags the TCP, so slower than the shared servo
XY_GAIN, XY_LIMIT = 0.05, 0.008  # bore-to-pin servo on the gear, kept through the whole descent
ALIGNED_XY, ALIGNED_YAW = 0.0005, 0.005  # [m, rad] before the descent: inside the bore countersink and backlash
LAYOUT = (Placement("gear_base", z=0.0), Placement("gear", z=0.0))  # the pin is on the base, inside the region


def _base_spec():
    parts = load_parts(ASSETS)
    spec = mujoco.MjSpec()
    base = spec.worldbody.add_body(name="gear_base", mocap=True)
    add_part(spec, base, parts["base"], name="base")
    gear = base.add_body(name="fixed_gear", pos=(-CENTRE_DISTANCE / 2, 0.0, SEAT_Z))
    gear.add_joint(name="gear_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 0, 1), damping=HINGE_DAMPING,
                   frictionloss=HINGE_FRICTIONLOSS, solimp_friction=HINGE_FRICTION_SOLIMP)
    add_part(spec, gear, parts["fixed_gear"], name="fixed_gear")
    set_inertial(gear, parts["fixed_gear"])
    return spec


def entities():
    # Apart at the default pose: at the origin all hulls overlap and the first forward overflows the contact buffer
    gear = replace(free_part_cfg(load_parts(ASSETS)["gear"], "gear"),
                   init_state=EntityCfg.InitialStateCfg(pos=(0.45, 0.2, TABLE_Z)))
    base = EntityCfg(spec_fn=_base_spec, articulation=EntityArticulationInfoCfg(actuators=()),
                     init_state=EntityCfg.InitialStateCfg(pos=(0.62, 0.0, TABLE_Z)))
    return {"gear": gear, "gear_base": base}


def randomize(env, ids, generator):
    apply_layout(env, ids, sample_layout(env, LAYOUT, len(ids), generator))
    angle = (torch.rand((len(ids), 1), generator=generator, device=env.device) * 2 - 1) * torch.pi
    env.scene["gear_base"].write_joint_state_to_sim(angle, torch.zeros_like(angle), env_ids=ids)


def _seat(base_position, base_rotation):
    """World point of the pin axis at the gear seat."""
    offset = base_position.new_tensor((CENTRE_DISTANCE / 2, 0.0, SEAT_Z))
    return base_position + base_rotation @ offset


def mesh_yaw(base_rotation, fixed_rotation):
    """Gear yaw, modulo one tooth, that puts a gap of the loose gear on a tooth of the fixed one: mirroring through
    the pitch point maps a tooth at angle a to a gap at 2*beta + pi - a, and pi is nine teeth."""
    pitch = 2 * torch.pi / TEETH
    return torch.remainder(2 * planar_yaw(base_rotation) - planar_yaw(fixed_rotation) + pitch / 2, pitch)


def success(env):
    gear, base = env.scene["gear"].data, env.scene["gear_base"].data
    gear_rotation = matrix_from_quat(gear.root_link_quat_w)
    seat = _seat(base.root_link_pos_w, matrix_from_quat(base.root_link_quat_w))
    seated = (gear.root_link_pos_w[:, 2] - seat[:, 2]).abs() <= SEATED_TOL
    around = torch.ones_like(seated)
    for height in (0.003, PIN_TOP - SEAT_Z - 0.003):  # pin axis near both ends, in the gear frame
        point = seat + seat.new_tensor((0.0, 0.0, height))
        local = (gear_rotation.transpose(-1, -2) @ (point - gear.root_link_pos_w)[..., None]).squeeze(-1)
        around &= local[:, :2].norm(dim=-1) <= BORE_TOL
    # Seated implies meshed for solid teeth; this also rejects a gear forced through soft contacts
    fixed = env.scene["gear_base"].data.body_link_quat_w[:, env.scene["gear_base"].find_bodies("fixed_gear")[0][0]]
    target = mesh_yaw(matrix_from_quat(base.root_link_quat_w), matrix_from_quat(fixed))
    meshed = fold_yaw(planar_yaw(gear_rotation) - target, 2 * torch.pi / TEETH).abs() <= MESH_TOL
    slow = at_rest(gear)
    return seated & around & meshed & slow & ~robot_touches(env, "gear")


def grasp(ctx):
    """Boss grasp with the fingers across the line of centres, away from the fixed gear when placed."""
    position, _ = ctx.pose("gear")
    _, base_rotation = ctx.pose("gear_base")
    return position + position.new_tensor((0, 0, GRASP_Z)), fold_yaw(planar_yaw(base_rotation), torch.pi)


def _goal(ctx, height):
    """TCP pose that puts the held gear `height` over the seat, at the meshing yaw nearest its current yaw. With
    servoing on (from align), integrals on the gear's measured bore-to-pin and yaw errors cancel the OSC droop (about 2 mm, 0.6 deg,
    more than the 0.4 mm clearance and backlash); they persist from align through insert."""
    base_position, base_rotation = ctx.pose("gear_base")
    _, fixed_rotation = ctx.pose("gear_base", "fixed_gear")
    position, gear_rotation = ctx.pose("gear")
    yaw = planar_yaw(gear_rotation)
    pitch = 2 * torch.pi / TEETH
    target = yaw + fold_yaw(mesh_yaw(base_rotation, fixed_rotation) - yaw, pitch)
    seat = _seat(base_position, base_rotation)
    xy_error = seat[:, :2] - position[:, :2]
    yaw_error = target - yaw
    ctx.memo["xy_error"], ctx.memo["yaw_error"] = xy_error.norm(dim=-1), yaw_error.abs()
    on = ctx.memo["servoing"]  # per world: every phase's target is evaluated for all worlds
    yaw_bias = (ctx.memo["yaw_bias"] + YAW_GAIN * yaw_error).clamp(-YAW_LIMIT, YAW_LIMIT)
    xy_bias = (ctx.memo["xy_bias"] + XY_GAIN * xy_error).clamp(-XY_LIMIT, XY_LIMIT)
    ctx.memo["yaw_bias"] = torch.where(on, yaw_bias, ctx.memo["yaw_bias"])
    ctx.memo["xy_bias"] = torch.where(on[:, None], xy_bias, ctx.memo["xy_bias"])
    goal = seat.clone()
    goal[:, :2] += ctx.memo["xy_bias"]
    goal[:, 2] += height
    return object_goal_tcp(ctx, "gear", goal, rotation_z(target + ctx.memo["yaw_bias"]))


def _reset_bias(ctx, ids):
    ctx.remember("servoing", ids, torch.zeros(ctx.num_envs, dtype=torch.bool, device=ctx.device))
    ctx.remember("yaw_bias", ids, torch.zeros(ctx.num_envs, device=ctx.device))
    ctx.remember("xy_bias", ids, torch.zeros((ctx.num_envs, 2), device=ctx.device))


def _start_servo(ctx, ids):
    ctx.remember("servoing", ids, torch.ones(ctx.num_envs, dtype=torch.bool, device=ctx.device))


def _aligned(ctx):
    return (ctx.memo["xy_error"] < ALIGNED_XY) & (ctx.memo["yaw_error"] < ALIGNED_YAW)


def _seated(ctx):
    base_position, base_rotation = ctx.pose("gear_base")
    position, _ = ctx.pose("gear")
    return position[:, 2] - _seat(base_position, base_rotation)[:, 2] < 0.0015


def expert(env):
    def at(height):
        return lambda ctx: _goal(ctx, height)

    def ramp(ctx):
        return _goal(ctx, (ENTRY - INSERT_SPEED * ctx.time).clamp(min=-0.002))

    return Expert(env, [
        settle(),
        *pick(grasp),
        Phase("carry", at(HOVER), gripper=CLOSE, tol=0.006, rot_tol=0.05, timeout=12.0, on_enter=_reset_bias,
              travel=0.04),
        Phase("align", at(HOVER), gripper=CLOSE, arrive=False, done=_aligned, min_time=0.5, timeout=5.0,
              on_enter=_start_servo),
        Phase("entry", at(ENTRY), gripper=CLOSE, arrive=False, done=_aligned, min_time=0.3, timeout=5.0),
        Phase("insert", ramp, gripper=CLOSE, arrive=False, done=_seated, min_time=0.3, timeout=6.0),
        open_gripper(),
        rise(0.08),
    ])


TASK = Task(
    name="gear_mesh", horizon_s=24.0, instruction="Put the green gear onto the pin so it meshes with the purple gear",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=("gear",), nconmax=512, njmax=2048,
)  # PLACEHOLDERS: hinge damping and frictionloss, PLA friction
