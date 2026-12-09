"""ShapeSorter on the KUKA cell: insert all four shaped blocks fully into their matching holes, one after another.

Reset puts the base and the four blocks wholly inside the object region at any yaw, 40 mm apart. The expert runs
four rounds; each takes the block not yet in its hole nearest the TCP, picks it, carries it over its hole, aligns,
inserts and lets go. The current round's block, an index into `SHAPES`, is per-world task state (`_round`).

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("shape_sorter")
    clab expert shape_sorter --controller imp --out ROLLOUTS
"""

import math
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.cell.control import POLICY_DT
from clab.env.parts import fixed_part_cfg, free_part_cfg, load_parts
from clab.env.placement import Placement, apply_layout, sample_layout
from clab.env.task import (
    Task,
    at_rest,
    contact_sensor,
    robot_touches,
    rotation_z,
    select,
    task_state,
)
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
PARTS = load_parts(ASSETS)
SHAPES = ("circle", "square", "triangle", "cross")
HOLES = PARTS["base"]["holes"]
HOLE_FLOOR = PARTS["base"]["hole_floor"]  # over the base root (table top)
BASE_TOP = PARTS["base"]["top"]
CLEARANCE = PARTS["base"]["clearance"]
HALF_HEIGHT = PARTS["square"]["half_height"]
KEY = "shape_sorter_shape"
# The base and the four blocks wholly inside the object region at any yaw (so are the holes), 40 mm apart
LAYOUT = (Placement("base", z=0.0), *(Placement(name, z=HALF_HEIGHT) for name in SHAPES))
DEPTH_TOL = 0.002  # design: block bottom within 2 mm of the hole floor
GRASP_BELOW_TOP = 0.008  # TCP under the block top: pads reach well below the TCP and must stay over the base top
CARRY = 0.045  # block bottom over the base top while it turns and travels
HOVER = 0.003  # block bottom over the base top while aligning
DESCENT = 0.025  # [m/s] insertion speed
ALIGNED = (0.0004, 0.006)  # [m], [rad] block to hole before it goes down
YAW_GAIN, YAW_LIMIT = 0.3, 0.05  # per step, [rad]: integral on the block's yaw error, the rotation droop of the OSC


def entities():
    blocks = {shape: free_part_cfg(PARTS[shape], shape) for shape in SHAPES}
    return {"base": fixed_part_cfg({"base": PARTS["base"]}, "base"), **blocks}


def _round(env) -> torch.Tensor:
    """Per world (N,), the current round's block as an index into SHAPES."""
    return task_state(env, KEY, lambda: torch.zeros(env.num_envs, dtype=torch.long, device=env.device))


def randomize(env, ids, generator):
    _round(env)[ids] = 0
    apply_layout(env, ids, sample_layout(env, LAYOUT, len(ids), generator, gap=0.04))


def _current(env, values):
    """Per world, the value of the current block from a list ordered as SHAPES."""
    return select(values, _round(env))


def _holes(env):
    """World positions (N, 4, 3) of all holes at the base top, ordered as SHAPES, and the base yaw (N,)."""
    base = env.scene["base"].data
    position, quaternion = base.root_link_pos_w, base.root_link_quat_w
    yaw = 2 * torch.atan2(quaternion[:, 3], quaternion[:, 0])  # the base only turns about z
    centres = position.new_tensor([HOLES[name]["centre"] for name in SHAPES])
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    xy = position[:, None, :2] + torch.stack((c * centres[:, 0] - s * centres[:, 1],
                                              s * centres[:, 0] + c * centres[:, 1]), -1)
    z = (position[:, 2] + BASE_TOP)[:, None, None].expand(-1, len(SHAPES), 1)
    return torch.cat((xy, z), -1), yaw


def _hole(env):
    """World position of the current block's hole at the base top, the base yaw and the shape's symmetry."""
    holes, yaw = _holes(env)
    symmetry = _current(env, [holes.new_tensor(HOLES[name]["symmetry"]).expand(len(yaw)) for name in SHAPES])
    return _current(env, list(holes.unbind(1))), yaw, symmetry


def _block(env):
    """The current block's world position, rotation, linear and angular velocity."""
    data = [env.scene[name].data for name in SHAPES]
    return (_current(env, [d.root_link_pos_w for d in data]),
            matrix_from_quat(_current(env, [d.root_link_quat_w for d in data])),
            _current(env, [d.root_link_lin_vel_w for d in data]), _current(env, [d.root_link_ang_vel_w for d in data]))


def _wrap(angle):
    return torch.remainder(angle + torch.pi, 2 * torch.pi) - torch.pi


def inserted(env):
    """Per world and block (N, 4), ordered as SHAPES: fully in its hole, at rest on the base, not touched."""
    holes, base_yaw = _holes(env)
    c, s = base_yaw.cos(), base_yaw.sin()
    result = []
    for i, name in enumerate(SHAPES):
        data = env.scene[name].data
        offset = data.root_link_pos_w - holes[:, i]
        lateral = torch.stack((c * offset[:, 0] + s * offset[:, 1], -s * offset[:, 0] + c * offset[:, 1]), -1)
        depth = offset[:, 2] - HALF_HEIGHT - (HOLE_FLOOR - BASE_TOP)  # block bottom over the hole floor
        inside = (depth <= DEPTH_TOL) & (depth > -0.001) & (lateral.norm(dim=-1) < CLEARANCE + 0.002)
        slow = at_rest(data)
        supported = env.scene[f"{name}_support"].data.found.flatten(1).any(1)
        result.append(inside & slow & ~robot_touches(env, name) & supported)
    return torch.stack(result, -1)


def success(env):
    return inserted(env).all(-1)


def _per_shape(env, values):
    tensors = [torch.as_tensor(v, dtype=torch.float32, device=env.device) for v in values]
    return _current(env, [v.expand(env.num_envs, *v.shape) for v in tensors])


def grasp(ctx):
    """Grasp the block's top part: across faces, across the cross's arm ends, from the triangle's vertex to the
    opposite face, the circle at any yaw."""
    position, rotation, _, _ = _block(ctx.env)
    offset = _per_shape(ctx.env, [(*PARTS[name]["grasp_xy"], HALF_HEIGHT - GRASP_BELOW_TOP) for name in SHAPES])
    period = _per_shape(ctx.env, [0.0, math.pi / 2, math.pi, math.pi / 2])
    yaw = planar_yaw(rotation)
    grasp_yaw = torch.where(period > 0, fold_yaw(yaw, period.clamp(min=1e-6)), torch.zeros_like(yaw))
    return position + (rotation @ offset[..., None]).squeeze(-1), grasp_yaw


def _goal_yaw(ctx):
    """Hole yaw among the shape's symmetric copies nearest the held block's yaw; the circle keeps its yaw."""
    _, base_yaw, symmetry = _hole(ctx.env)
    yaw = planar_yaw(_block(ctx.env)[1])
    turns = torch.round(_wrap(yaw - base_yaw) / symmetry.clamp(min=1e-6))
    return torch.where(symmetry > 0, base_yaw + turns * symmetry, yaw)


def _tcp_for(ctx, goal_position, goal_rotation):
    """TCP pose that puts the drawn block at the goal, from its actual pose in the hand."""
    poses = [object_goal_tcp(ctx, name, goal_position, goal_rotation) for name in SHAPES]
    return _current(ctx.env, [p for p, _ in poses]), _current(ctx.env, [r for _, r in poses])


def choose(k: int) -> Phase:
    """Make the block not yet in its hole nearest the TCP the current one; ends at once."""
    key = f"choose_{k}"

    def enter(ctx, ids):
        blocks = torch.stack([ctx.env.scene[name].data.root_link_pos_w[:, :2] for name in SHAPES], 1)
        distance = (blocks - ctx.position[:, None, :2]).norm(dim=-1)
        nearest = torch.where(inserted(ctx.env), math.inf, distance).argmin(-1)
        _round(ctx.env)[ids] = nearest[ids]
        ctx.remember(f"{key}_p", ids, ctx.position)
        ctx.remember(f"{key}_r", ids, ctx.rotation)

    return Phase(key, lambda ctx: (ctx.memo[f"{key}_p"], ctx.memo[f"{key}_r"]), arrive=False, on_enter=enter)


def carry(k: int) -> Phase:
    """Over the hole, block bottom CARRY over the base top, turned to the hole's yaw."""

    def enter(ctx, ids):
        ctx.remember("goal_yaw", ids, _goal_yaw(ctx))

    def target(ctx):
        hole, _, _ = _hole(ctx.env)
        goal = hole + hole.new_tensor((0, 0, CARRY + HALF_HEIGHT))
        return _tcp_for(ctx, goal, rotation_z(ctx.memo["goal_yaw"]))

    return Phase(f"carry_{k}", target, gripper=CLOSE, on_enter=enter, tol=0.008, rot_tol=0.03, timeout=12.0,
                 travel=0.04)


def insert(k: int) -> Phase:
    """Hover HOVER over the hole until the block's true pose is aligned to it, then lower it to the floor. One
    phase, so the servo's integral carries over from the alignment into the descent; a yaw integral on the block
    removes the rotation droop."""
    final = HOLE_FLOOR - BASE_TOP + 0.0005  # block bottom over the base top when inserted

    def enter(ctx, ids):
        for key in ("insert_yaw", "insert_descent"):
            ctx.remember(key, ids, torch.zeros(ctx.num_envs, device=ctx.device))
        ctx.remember("insert_aligned", ids, torch.zeros(ctx.num_envs, dtype=torch.bool, device=ctx.device))

    def target(ctx):
        hole, base_yaw, symmetry = _hole(ctx.env)
        position, rotation, _, _ = _block(ctx.env)
        yaw_error = torch.where(symmetry > 0, _wrap(ctx.memo["goal_yaw"] - planar_yaw(rotation)), 0.0)
        ctx.memo["insert_yaw"] = (ctx.memo["insert_yaw"] + YAW_GAIN * yaw_error).clamp(-YAW_LIMIT, YAW_LIMIT)
        lateral = (position - hole)[:, :2].norm(dim=-1)
        aligned = ctx.memo["insert_aligned"] | ((lateral < ALIGNED[0]) & (yaw_error.abs() < ALIGNED[1]))
        ctx.memo["insert_aligned"] = aligned
        ctx.memo["insert_descent"] = ctx.memo["insert_descent"] + aligned * DESCENT * POLICY_DT
        height = (HOVER - ctx.memo["insert_descent"]).clamp(min=final)
        goal = hole + torch.stack((torch.zeros_like(height), torch.zeros_like(height), height + HALF_HEIGHT), -1)
        return _tcp_for(ctx, goal, rotation_z(ctx.memo["goal_yaw"] + ctx.memo["insert_yaw"]))

    def done(ctx):
        hole, _, _ = _hole(ctx.env)
        bottom = _block(ctx.env)[0][:, 2] - HALF_HEIGHT - hole[:, 2]
        return ctx.memo["insert_aligned"] & (bottom < final + 0.001) & (HOVER - ctx.memo["insert_descent"] <= final)

    return Phase(f"insert_{k}", target, gripper=CLOSE, arrive=False, done=done, min_time=0.3, timeout=8.0,
                 servo=True, on_enter=enter)


def expert(env):
    phases = [settle()]
    for k in range(len(SHAPES)):
        phases += [choose(k), *pick(grasp, name=f"pick_{k}"), carry(k), insert(k), open_gripper(name=f"open_{k}"),
                   rise(0.10, name=f"retreat_{k}")]
    return Expert(env, phases)


TASK = Task(
    name="shape_sorter", horizon_s=80.0, instruction="Insert all four blocks into their matching holes in the shape sorter",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=(*SHAPES, "base"),
    sensors=tuple(contact_sensor(f"{name}_support", (name, name), ("base", "base")) for name in SHAPES),
    nconmax=512, njmax=2048,
)
