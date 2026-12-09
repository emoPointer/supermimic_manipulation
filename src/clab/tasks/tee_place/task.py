"""TeePlace on the KUKA cell: pick up the printed T block and put it into the T outline taped on the table.

The expert grasps the stem across its width, turns the block to the outline's yaw in the air, lowers it onto the
outline and lets go. Success: the block within 15 mm and 10 deg of the outline, flat, at rest, and released.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("tee_place")
    clab expert tee_place --controller imp --out ROLLOUTS
"""

import math
from dataclasses import replace
from pathlib import Path

import mujoco
import torch
from mjlab.entity import EntityCfg

from clab.env.parts import add_part, free_part_cfg, load_parts
from clab.env.placement import Placement, apply_layout, sample_layout
from clab.env.task import Task, at_rest, robot_touches
from clab.expert import Expert, fold_yaw, pick, place_object, planar_yaw, settle, turn_about_z

ASSETS = Path(__file__).resolve().parent / "assets"
POSITION_TOL = 0.015
YAW_TOL = math.radians(10.0)
# Start: the target outline (tape) and then the block each wholly inside the object region at any yaw. The block may
# lie on the tape
TARGET_LAYOUT = (Placement("target", z=0.0),)
LAYOUT = (Placement("tee", z=0.0),)
START_CLEAR = (0.05, 0.5)  # [m, rad] starts nearer the target than both are redrawn
ON_TAPE = -1.0  # [m] sample_layout gap to the outline: any overlap

GRASP_Y = -0.02  # [m] grasp point on the stem, block frame: the 22 mm pads keep 20 mm off the bar
GRASP_HEIGHT = 0.024  # TCP over the block's bottom face: the closed pads end 3 mm above the table
PLACE_DROP = 0.003  # let go this far above the table
TURN_RATE = 0.45  # [rad/s] just under the OSC setpoint limit

PARTS = load_parts(ASSETS)


def entities():
    # PLACEHOLDER: block friction is the nominal PLA value
    return {"tee": free_part_cfg(PARTS["tee"], "tee"), "target": _outline_cfg(PARTS["target"])}


def _outline_cfg(part) -> EntityCfg:
    """The printed outline, taped flat in the real cell: a fixed visual with its collision geoms removed."""

    def spec_fn():
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name="target", mocap=True)
        add_part(spec, body, part, name="target")
        for geom in [g for g in spec.geoms if "collision" in g.name]:
            spec.delete(geom)
        return spec

    return EntityCfg(spec_fn=spec_fn)


def _wrap(angle):
    return torch.remainder(angle + math.pi, 2 * math.pi) - math.pi


def away_from_target(layout) -> torch.Tensor:
    """Starts not nearer the target than START_CLEAR in both position and yaw."""
    xy, yaw = layout["tee"]
    goal_xy, goal_yaw = layout["target"]
    near = ((xy[:, :2] - goal_xy[:, :2]).norm(dim=-1) < START_CLEAR[0]) & (
        _wrap(yaw - goal_yaw).abs() < START_CLEAR[1])
    return ~near


def randomize(env, ids, generator):
    n = len(ids)
    target = sample_layout(env, TARGET_LAYOUT, n, generator)
    apply_layout(env, ids, target)
    goal_xy, goal_yaw = target["target"]
    apply_layout(env, ids, sample_layout(env, LAYOUT, n, generator, gap=ON_TAPE,
                                         obstacles={"target": (goal_xy[:, :2], goal_yaw)}, accept=away_from_target))


def pose_error(env):
    """Block position [m] and yaw [rad] errors to the target outline, and whether the block lies flat."""
    tee, target = env.scene["tee"].data, env.scene["target"].data
    q, g = tee.root_link_quat_w, target.root_link_quat_w
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    goal_yaw = torch.atan2(2 * (g[:, 0] * g[:, 3] + g[:, 1] * g[:, 2]), 1 - 2 * (g[:, 2] ** 2 + g[:, 3] ** 2))
    distance = (tee.root_link_pos_w[:, :2] - target.root_link_pos_w[:, :2]).norm(dim=-1)
    flat = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2) > math.cos(math.radians(5.0))  # body z against world z
    return distance, _wrap(yaw - goal_yaw).abs(), flat


def success_terms(env):
    tee = env.scene["tee"].data
    distance, yaw, flat = pose_error(env)
    still = at_rest(tee)
    return dict(position=distance <= POSITION_TOL, yaw=yaw <= YAW_TOL, flat=flat, still=still,
                released=~robot_touches(env, "tee"))


def success(env):
    return torch.stack(tuple(success_terms(env).values())).all(0)


def plan_turn(ctx, ids):
    """Latch the block's turn onto the outline's yaw: the T has no symmetry, so at most half a turn either way."""
    _, tee = ctx.pose("tee")
    _, target = ctx.pose("target")
    ctx.remember("turn", ids, _wrap(planar_yaw(target) - planar_yaw(tee)))


def grasp(ctx):
    position, rotation = ctx.pose("tee")
    point = position + rotation[:, :, 1] * GRASP_Y
    point[:, 2] = position[:, 2] + GRASP_HEIGHT
    # Fingers open along the bar, across the stem; of the two such yaws, centre the wrist's whole swing on J7's middle
    turn = ctx.memo["turn"]
    return point, fold_yaw(planar_yaw(rotation) - math.pi / 2 + turn / 2, math.pi) - turn / 2


def goal(ctx):
    position, _ = ctx.pose("target")
    return position + position.new_tensor((0, 0, PLACE_DROP))


def expert(env):
    # As in square: the servo winds up over a long descent and overshoots into the table, so these two go without it
    approach, descend, close, lift = pick(grasp, lift=0.10)
    carry, hover, lower, release, retreat = place_object("tee", goal, hover=0.05, retreat=0.06)
    start = settle()
    enter = start.on_enter

    def on_enter(ctx, ids):
        enter(ctx, ids)
        plan_turn(ctx, ids)

    align = turn_about_z(lambda ctx: ctx.memo["turn"], rate=TURN_RATE, name="align")
    return Expert(env, [replace(start, on_enter=on_enter), approach, replace(descend, servo=False, tol=0.004), close,
                        lift, align, carry, hover, replace(lower, servo=False, tol=0.004), release, retreat])


TASK = Task(
    name="tee_place", horizon_s=25.0, instruction="Put the red T block into the T outline",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=("tee",), success_terms=success_terms,
)
