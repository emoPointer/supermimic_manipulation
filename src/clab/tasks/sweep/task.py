"""Sweep on the KUKA cell: pick up the printed push broom and sweep three cubes into the taped square.

The broom stands on its bristles, handle up. The expert grips the handle's top from above, the fingers closing
along the head so that they press along its wide footprint, and lifts it clear. Each stroke takes the cube farthest
from the square's centre that is not yet inside, sets the bristles down just outside it facing the centre and
pushes it in at low speed, until its centre is GOAL_R from the square's centre; where the broom cannot get behind
the cube on that line it takes a line turned by up to 40 deg. A stroke that finds every cube inside is skipped. The tufts are the only part of the head that reaches a cube, 3-15 mm over the table, below
half its height, so a cube slides rather than tips even at the simulated friction of 1. The broom never touches
the table while sweeping (SWEEP_GAP), so it cannot drag the cloth either. Success: every cube lies wholly inside
the square's inner edge, at rest on the table, touched by neither the robot nor the broom. The broom may stay held.

The square is tape on the real table and a visual in simulation, wholly inside the object region at any yaw, like
the broom and cubes around it. Geometry constants repeat cad.py, which needs the asset-prep extra.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("sweep")
    clab expert sweep --controller imp --out ROLLOUTS
"""

import math
from pathlib import Path

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.cell.workspace import TABLE_Z
from clab.env.parts import VISUAL_GROUP, free_part_cfg, load_parts
from clab.env.placement import Placement, apply_layout, sample_layout
from clab.env.task import Task, at_rest, contact_sensor, robot_touches, rotation_z
from clab.expert import CLOSE, Expert, Phase, fold_yaw, object_goal_tcp, pick, planar_yaw, settle

ASSETS = Path(__file__).resolve().parent / "assets"
CUBES = ("cube_0", "cube_1", "cube_2")
CUBE_HALF = 0.015
CUBE_RADIUS = 0.0212  # half diagonal of the footprint
HEAD_HALF = (0.059, 0.015)  # broom head's half footprint: along it, and from the origin to a pushing face
COMB_HALF = HEAD_HALF[1]
HANDLE_TOP = 0.115  # over the bristle tips
GRASP_BELOW_TOP = 0.015  # TCP under the handle's top: the closed pads reach 16 mm over the TCP, 21.6 mm under it
SQUARE_INNER = 0.065  # half the inner edge: 130 mm inside the tape
TAPE = (0.015, 0.001)  # [m] width; drawn thickness
TAPE_RGBA = (0.90, 0.90, 0.88, 1.0)
GOAL_R = 0.030  # a stroke leaves the cube's centre this far from the square's centre
INSIDE_MARGIN = 0.005  # a cube this far inside the inner edge needs no stroke
SWEEP_GAP = 0.003  # bristle tips over the table while sweeping
CARRY = 0.050  # bristle tips over the table between strokes, clear of the 30 mm cubes
STANDOFF = (0.010, 0.018)  # pushing face to the cube before a stroke; more with variation
SWEEP_SPEED = 0.05  # [m/s]
FREE = 0.012  # back-off along the stroke after it
TURNS = (0.0, 0.35, -0.35, 0.7, -0.7)  # [rad] push lines tried, off the line to the square's centre
GOAL_ACROSS = 0.035  # a turned line must pass this close to the centre
STROKES = 5  # three cubes and two spares
# Reset: the square, then broom and cubes, wholly inside the object region at any yaw, these TAPE_CLEAR outside the
# tape's outer edge; cubes not so far out that the broom behind them leaves the arm's reach
SQUARE_LAYOUT = (Placement("square", z=0.0),)
LAYOUT = (Placement("broom", z=0.0), *(Placement(name, z=CUBE_HALF) for name in CUBES))
CUBE_MAX_R = 0.68
CUBE_SPACING = 0.07
TAPE_CLEAR = 0.010  # footprints to the tape's outer edge
BROOM_CLEAR = 0.020  # broom head to cube footprints
STROKE_TCP_X, STROKE_TCP_R = 0.42, (0.48, 0.73)  # reset: TCP over the broom at the start of any first stroke
STROKE_REACH_X, STROKE_REACH_R = 0.41, (0.465, 0.75)  # expert: where it can still start a stroke
CORNERS = torch.tensor([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=torch.float32) * CUBE_HALF


def entities():
    parts = load_parts(ASSETS)
    cubes = {name: free_part_cfg(parts["cube"], name) for name in CUBES}
    return {"broom": free_part_cfg(parts["broom"], "broom"), **cubes, "square": _square_cfg()}


def _square_cfg() -> EntityCfg:
    """The taped square: four strips of tape on the table, a fixed visual that nothing collides with."""
    width, thickness = TAPE
    mid = SQUARE_INNER + width / 2
    strips = ((0.0, mid, mid + width / 2, width / 2), (0.0, -mid, mid + width / 2, width / 2),
              (mid, 0.0, width / 2, SQUARE_INNER), (-mid, 0.0, width / 2, SQUARE_INNER))

    def spec_fn():
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name="square", mocap=True)
        for i, (x, y, half_x, half_y) in enumerate(strips):
            body.add_geom(name=f"square_tape_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=(half_x, half_y, thickness / 2),
                          pos=(x, y, thickness / 2), contype=0, conaffinity=0, group=VISUAL_GROUP, mass=0.0,
                          rgba=TAPE_RGBA)
        return spec

    return EntityCfg(spec_fn=spec_fn)


def _in_square(points, centre, yaw):
    """Points (N, ..., 2) in the square's frame, which is centred on it and turned by its yaw (N,)."""
    d = points - centre.reshape(len(centre), *([1] * (points.dim() - 2)), 2)
    c, s = yaw.cos(), yaw.sin()
    c, s = c.reshape(d.shape[:1] + (1,) * (d.dim() - 2)), s.reshape(d.shape[:1] + (1,) * (d.dim() - 2))
    return torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), -1)


def _square(env):
    """Centre xy (N, 2) and yaw (N,) of the taped square."""
    data = env.scene["square"].data
    return data.root_link_pos_w[:, :2], planar_yaw(matrix_from_quat(data.root_link_quat_w))


def _stroke_start(xy, square):
    """Broom origin xy at the start of a stroke that pushes the cube at xy straight to the square's centre `square`,
    for the widest footprint the cube can turn to."""
    u = square - xy
    u = u / u.norm(dim=-1, keepdim=True)
    return xy - u * (CUBE_RADIUS + STANDOFF[1] + COMB_HALF)


def _to_head(xy, broom, yaw):
    """Distance from points xy (count, 2) to the broom head's footprint."""
    d = xy - broom
    c, s = yaw.cos(), yaw.sin()
    local = torch.stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]), -1)
    return (local.abs() - local.new_tensor(HEAD_HALF)).clamp_min(0).norm(dim=-1)


def sweepable(layout) -> torch.Tensor:
    """Layouts whose cubes stand CUBE_SPACING apart, CUBE_MAX_R out at most, clear of the broom head by BROOM_CLEAR,
    each with the start of a straight stroke to the square's centre in reach (STROKE_TCP_X, STROKE_TCP_R)."""
    broom, broom_yaw = layout["broom"][0][:, :2], layout["broom"][1]
    square = layout["square"][0][:, :2]
    ok = torch.ones(len(broom), dtype=torch.bool, device=broom.device)
    for i, name in enumerate(CUBES):
        xy = layout[name][0][:, :2]
        start = _stroke_start(xy, square)
        reach = start.norm(dim=-1)
        ok &= (xy.norm(dim=-1) <= CUBE_MAX_R) & (start[:, 0] >= STROKE_TCP_X)
        ok &= (reach >= STROKE_TCP_R[0]) & (reach <= STROKE_TCP_R[1])
        ok &= _to_head(xy, broom, broom_yaw) >= CUBE_RADIUS + BROOM_CLEAR
        for other in CUBES[:i]:
            ok &= (xy - layout[other][0][:, :2]).norm(dim=-1) >= CUBE_SPACING
    return ok


def randomize(env, ids, generator):
    n = len(ids)
    square = sample_layout(env, SQUARE_LAYOUT, n, generator)
    apply_layout(env, ids, square)
    xy, yaw = square["square"]
    layout = sample_layout(env, LAYOUT, n, generator, gap=TAPE_CLEAR, obstacles={"square": (xy[:, :2], yaw)},
                           accept=sweepable)
    apply_layout(env, ids, layout)


def _footprint(position, rotation):
    """World xy (N, 8, 2) of a cube's corners."""
    corners = CORNERS.to(position.device)
    return position[:, None, :2] + (rotation[:, None, :2, :] @ corners[None, :, :, None]).squeeze(-1)


def swept_cube(env, name):
    """Per world: the cube lies wholly inside the square's inner edge, resting on the table, slow and touched by
    neither the robot nor the broom."""
    cube = env.scene[name].data
    corners = _footprint(cube.root_link_pos_w, matrix_from_quat(cube.root_link_quat_w))
    inside = (_in_square(corners, *_square(env)).abs() <= SQUARE_INNER).all(-1).all(-1)
    resting = (cube.root_link_pos_w[:, 2] - TABLE_Z - CUBE_HALF).abs() < 0.005
    slow = at_rest(cube)
    broom = env.scene[f"broom_{name}"].data.found.flatten(1).any(1)
    return inside & resting & slow & ~broom & ~robot_touches(env, name)


def success(env):
    result = swept_cube(env, CUBES[0])
    for name in CUBES[1:]:
        result &= swept_cube(env, name)
    return result


# Expert. Broom targets are its origin, the centre of the bristle tips, and its yaw.

def grasp(ctx):
    """Handle top, fingers opening along the head."""
    position, rotation = ctx.pose("broom")
    top = position + (HANDLE_TOP - GRASP_BELOW_TOP) * rotation[:, :, 2]
    return top, fold_yaw(planar_yaw(rotation) - math.pi / 2, math.pi)


def _tcp_yaw(rotation):
    """Yaw of a pointing-down TCP rotation from the home orientation (expert.top_down)."""
    return torch.atan2(-rotation[:, 1, 0], -rotation[:, 0, 0])


def plan(ctx):
    """The next stroke in every world: whether there is none, the broom's start and end origins (N, 3), its
    rotation (N, 3, 3) and the push direction (N, 3)."""
    square, square_yaw = _square(ctx.env)
    distance, centres, footprints = [], [], []
    for name in CUBES:
        position, rotation = ctx.pose(name)
        corners = _footprint(position, rotation)
        outside = (_in_square(corners, square, square_yaw).abs() > SQUARE_INNER - INSIDE_MARGIN).any(-1).any(-1)
        distance.append(torch.where(outside, (position[:, :2] - square).norm(dim=-1), -1.0))
        centres.append(position[:, :2])
        footprints.append(corners)
    distance = torch.stack(distance, -1)
    pick_cube = distance.argmax(-1)
    skip = distance.amax(-1) < 0
    rows = torch.arange(ctx.num_envs, device=ctx.device)
    centre = torch.stack(centres, 1)[rows, pick_cube]
    corners = torch.stack(footprints, 1)[rows, pick_cube]
    standoff = STANDOFF[0] + ctx.jitter(0.0, STANDOFF[1] - STANDOFF[0])
    goal_r = GOAL_R + ctx.jitter(-0.005, 0.010)
    to_square = square - centre
    heading = torch.atan2(to_square[:, 1], to_square[:, 0])
    found = torch.zeros_like(skip)
    u, start, goal = torch.zeros_like(centre), centre.clone(), centre.clone()
    # straight at the centre if the broom can get behind the cube, else the least turned line that still passes
    # near the centre (a cube left at the square's near edge cannot be pushed straight out from the robot)
    for turn in TURNS:
        a = heading + turn
        u_a = torch.stack((a.cos(), a.sin()), -1)
        reach = ((corners - centre[:, None]) * u_a[:, None]).sum(-1).amax(-1)  # footprint ahead of the centre
        start_a = centre - u_a * (reach + standoff + COMB_HALF)[:, None]
        along = (to_square * u_a).sum(-1)
        across = (to_square[:, 0] * u_a[:, 1] - to_square[:, 1] * u_a[:, 0]).abs()
        travel = along - (goal_r.square() - across.square()).clamp_min(0).sqrt()  # stop goal_r short of the centre
        r = start_a.norm(dim=-1)
        ok = (start_a[:, 0] >= STROKE_REACH_X) & (r >= STROKE_REACH_R[0]) & (r <= STROKE_REACH_R[1])
        ok &= (across <= GOAL_ACROSS) & (travel > 0) & ~found
        u, start = torch.where(ok[:, None], u_a, u), torch.where(ok[:, None], start_a, start)
        goal = torch.where(ok[:, None], centre + u_a * travel[:, None], goal)
        found |= ok
    skip |= ~found
    start = torch.where(found[:, None], start, centre)
    end = goal - u * (CUBE_HALF + COMB_HALF)
    height = torch.full_like(start[:, :1], TABLE_Z + SWEEP_GAP)
    start, end = torch.cat((start, height), -1), torch.cat((end, height), -1)
    # either pushing face: the one that keeps the wrist nearer its middle
    yaw = torch.atan2(u[:, 1], u[:, 0]) - math.pi / 2
    _, tcp = object_goal_tcp(ctx, "broom", start, rotation_z(yaw))
    yaw = torch.where(fold_yaw(_tcp_yaw(tcp), 2 * math.pi).abs() > math.pi / 2, yaw + math.pi, yaw)
    direction = torch.cat((u, torch.zeros_like(u[:, :1])), -1)
    return skip, start, end, rotation_z(yaw), direction


def broom_tcp(ctx, origin, rotation):
    return object_goal_tcp(ctx, "broom", origin, rotation)


def stroke(k: int) -> list[Phase]:
    """Aim over the next cube, set the bristles down behind it, push it in, back off, lift. Every phase holds
    still and ends at once in a world with nothing left to sweep."""
    key = f"stroke{k}"
    up = (0.0, 0.0, CARRY - SWEEP_GAP)

    def enter(ctx, ids):
        skip, start, end, rotation, direction = plan(ctx)
        for name, value in (("skip", skip), ("start", start), ("end", end), ("rotation", rotation),
                            ("direction", direction)):
            ctx.remember(f"{key}_{name}", ids, value)

    def held(target):
        def wrapped(ctx):
            position, rotation = target(ctx)
            skip = ctx.memo[f"{key}_skip"]
            return (torch.where(skip[:, None], ctx.position, position),
                    torch.where(skip[:, None, None], ctx.rotation, rotation))

        return wrapped

    def at(name, lift=False):
        def target(ctx):
            origin = ctx.memo[f"{key}_{name}"]
            if lift:
                origin = origin + origin.new_tensor(up)
            return broom_tcp(ctx, origin, ctx.memo[f"{key}_rotation"])

        return target

    def fraction(ctx):
        start, end = ctx.memo[f"{key}_start"], ctx.memo[f"{key}_end"]
        return (SWEEP_SPEED * ctx.time / (end - start).norm(dim=-1).clamp_min(1e-6)).clamp(max=1.0)

    def sweeping(ctx):
        start, end, f = ctx.memo[f"{key}_start"], ctx.memo[f"{key}_end"], fraction(ctx)
        return broom_tcp(ctx, start + f[:, None] * (end - start), ctx.memo[f"{key}_rotation"])

    def freed(ctx):
        end = ctx.memo[f"{key}_end"] - FREE * ctx.memo[f"{key}_direction"]
        return broom_tcp(ctx, end, ctx.memo[f"{key}_rotation"])

    def lifted(ctx):
        end = ctx.memo[f"{key}_end"] - FREE * ctx.memo[f"{key}_direction"]
        return broom_tcp(ctx, end + end.new_tensor(up), ctx.memo[f"{key}_rotation"])

    def swept(ctx):
        return (fraction(ctx) >= 1.0) | ctx.memo[f"{key}_skip"]

    return [
        Phase(f"aim_{k}", held(at("start", lift=True)), gripper=CLOSE, on_enter=enter, tol=0.008, timeout=12.0,
              travel=0.05),
        Phase(f"lower_{k}", held(at("start")), gripper=CLOSE, tol=0.003, timeout=6.0, servo=True),
        Phase(f"sweep_{k}", held(sweeping), gripper=CLOSE, done=swept, timeout=10.0),
        Phase(f"free_{k}", held(freed), gripper=CLOSE, tol=0.004, timeout=4.0),
        Phase(f"lift_{k}", held(lifted), gripper=CLOSE, tol=0.01, timeout=6.0),
    ]


def expert(env):
    phases = [settle(), *pick(grasp, clearance=0.06, lift=0.06, name="pick_broom")]
    for k in range(STROKES):
        phases += stroke(k)
    return Expert(env, phases)


TASK = Task(
    name="sweep", horizon_s=46.0, instruction="Pick up the broom and sweep the three green cubes into the square",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=CUBES,
    sensors=tuple(contact_sensor(f"broom_{name}", ("broom", "broom"), (name, name)) for name in CUBES),
    nconmax=384, njmax=1536,
)
