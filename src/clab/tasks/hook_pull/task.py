"""HookPull on the KUKA cell: hook the cube out from under the low arch with the printed L hook.

The arch's 70 mm clearance is lower than the tool, so the gripper cannot reach the cube; its roof is a grate that the
cameras see the cube through but no finger fits. The expert picks the hook by its grip, turns it along the tunnel,
slides the head in beside the cube, steps it behind the cube and drags the cube out at low speed, the hook's corner
(head and shaft) cradling it. Success: the cube's centre is outside the
arch footprint and at x < 0.56 m, resting on the table, untouched by the robot and still. The hook may stay held.
Geometry constants repeat cad.py, which needs the asset-prep extra.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("hook_pull")
    clab expert hook_pull --controller imp --out ROLLOUTS
"""

import math
from pathlib import Path

import torch

from clab.cell.names import ROOT_BODY
from clab.cell.workspace import TABLE_Z
from clab.env.parts import fixed_part_cfg, free_part_cfg, load_parts
from clab.env.placement import Placement, apply_layout, sample_layout
from clab.env.task import (
    Task,
    at_rest,
    contact_sensor,
    robot_touches,
    rotation_z,
    write_state,
    yaw_quaternion,
)
from clab.expert import CLOSE, Expert, Phase, object_goal_tcp, pick, planar_yaw, rise, settle

ASSETS = Path(__file__).resolve().parent / "assets"
GRIP_TO_HEAD = 0.105  # grip centre to the head's centre line, along the shaft
HOOK_PRINT_YAW = math.pi / 4  # shaft direction in the hook's part frame
HEAD_REACH = 0.050  # shaft axis to the head tip
HALF_SECTION = 0.010  # shaft and head
CUBE_HALF = 0.0225
ARCH_HALF = (0.060, 0.095)  # footprint half length (tunnel, x) and half width
ARCH_INNER_HALF = 0.080
GOAL_X = 0.56  # success: cube centre at x below this
PULL_TO_X = 0.540  # where the expert drags the cube centre
GRASP_Z = 0.025  # TCP over the hook underside: closed pads reach 21.6 mm below the TCP
DRAG_Z = 0.003  # hook underside over the table while it is in the arch
ENTRY_GAP = 0.006  # head to the arch's near face before sliding in
ENTRY_YAW = 0.25  # [rad] shaft turned at the entry, the grip away from the robot's near arc; straightened going in
BESIDE_GAP = 0.015  # head tip to the cube's side on the way in
BEHIND_GAP = 0.006  # head to the cube's back before stepping across
SIDE_GAP = 0.006  # shaft to the cube's side once engaged
SLIDE_SPEED = 0.04  # [m/s] head speed in the tunnel
PULL_SPEED = 0.03
# Cube in the arch frame: centre along the tunnel (robot side -x), its side to the +y wall, yaw. The roof grate shows it
CUBE_ALONG = (-0.035, -0.020)
CUBE_TO_WALL = (0.007, 0.028)  # the cube corner reaches 4.9 mm further at yaw 0.25
CUBE_YAW = 0.25
# The hook (root at the grip centre) wholly inside the object region at any yaw, HOOK_GAP clear of arch and cube
LAYOUT = (Placement("hook", z=0.0),)
HOOK_GAP = 0.02
GRIP_CLEAR = 0.10
GRIP_MIN_R = 0.47


def entities():
    parts = load_parts(ASSETS)
    return {"hook": free_part_cfg(parts["hook"], "hook"), "cube": free_part_cfg(parts["cube"], "cube"),
            "arch": fixed_part_cfg({"arch": parts["arch"]}, "arch")}


def _to_arch(points: torch.Tensor, arch_xy: torch.Tensor, arch_yaw: torch.Tensor) -> torch.Tensor:
    """World xy (N, K, 2) into the arch frame."""
    d = points - arch_xy[:, None]
    c, s = arch_yaw.cos()[:, None], arch_yaw.sin()[:, None]
    return torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), -1)


def grip_clear(layout) -> torch.Tensor:
    """Layouts whose hook grip is GRIP_CLEAR off the arch footprint (open fingers reach 75 mm) and GRIP_MIN_R out."""
    grip, (arch_xy, arch_yaw) = layout["hook"][0][:, :2], layout["arch"]
    local = _to_arch(grip[:, None], arch_xy, arch_yaw)[:, 0]
    near = (local.abs() < arch_xy.new_tensor(ARCH_HALF) + GRIP_CLEAR).all(-1)
    return ~near & (grip.norm(dim=-1) >= GRIP_MIN_R)


def _uniform(low, high, count, generator, device):
    return low + (high - low) * torch.rand(count, generator=generator, device=device)


def randomize(env, ids, generator):
    n, device = len(ids), env.device
    arch_xy = torch.stack((_uniform(0.64, 0.68, n, generator, device), _uniform(-0.20, 0.20, n, generator, device)), -1)
    arch_yaw = torch.atan2(arch_xy[:, 1], arch_xy[:, 0]) + _uniform(-0.06, 0.06, n, generator, device)  # faces the robot
    local = torch.stack((_uniform(*CUBE_ALONG, n, generator, device),
                         ARCH_INNER_HALF - CUBE_HALF - _uniform(*CUBE_TO_WALL, n, generator, device)), -1)
    cube_xy = arch_xy + (rotation_z(arch_yaw)[:, :2, :2] @ local[..., None]).squeeze(-1)
    cube_yaw = arch_yaw + _uniform(-CUBE_YAW, CUBE_YAW, n, generator, device)
    layout = sample_layout(env, LAYOUT, n, generator, gap=HOOK_GAP,
                           obstacles={"arch": (arch_xy, arch_yaw), "cube": (cube_xy, cube_yaw)}, accept=grip_clear)
    table = torch.full((n, 1), TABLE_Z, device=device)
    write_state(env, "arch", ids, torch.cat((arch_xy, table), -1), yaw_quaternion(arch_yaw))
    write_state(env, "cube", ids, torch.cat((cube_xy, table + CUBE_HALF), -1), yaw_quaternion(cube_yaw))
    apply_layout(env, ids, layout)


def arch_frame(env):
    """Arch root xy (N, 2) and yaw (N,)."""
    data = env.scene["arch"].data
    q = data.root_link_quat_w
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    return data.root_link_pos_w[:, :2], yaw


def success(env):
    cube = env.scene["cube"].data
    arch_xy, arch_yaw = arch_frame(env)
    local = _to_arch(cube.root_link_pos_w[:, None, :2], arch_xy, arch_yaw)[:, 0]
    outside = (local.abs() > local.new_tensor(ARCH_HALF)).any(-1)
    target = cube.root_link_pos_w[:, 0] < GOAL_X
    on_table = (cube.root_link_pos_w[:, 2] - TABLE_Z - CUBE_HALF).abs() < 0.005
    slow = at_rest(cube)
    return outside & target & on_table & slow & ~robot_touches(env, "cube")


# Expert. Hook targets are the head point: on the shaft axis at the head's centre line, on the hook's underside.

def _shaft(ctx):
    """Hook shaft frame in the world: head point (N, 3) and shaft yaw (N,)."""
    position, rotation = ctx.pose("hook")
    shaft = rotation @ rotation_z(torch.full_like(position[:, 0], HOOK_PRINT_YAW))
    return position + GRIP_TO_HEAD * shaft[:, :, 0], planar_yaw(shaft)


def hook_tcp(ctx, head, yaw):
    """TCP pose that puts the held hook's head point at `head` (N, 3), its shaft level along `yaw` (N,)."""
    shaft = rotation_z(yaw)
    root = head - GRIP_TO_HEAD * shaft[:, :, 0]
    return object_goal_tcp(ctx, "hook", root, shaft @ rotation_z(torch.full_like(yaw, -HOOK_PRINT_YAW)))


def _arch(ctx):
    """Arch origin (N, 3) at the table top, yaw, and the cube in the arch frame: centre xy, half extent along
    the tunnel and across it (the cube is square, so both are the same)."""
    arch_xy, arch_yaw = arch_frame(ctx.env)
    position, rotation = ctx.pose("cube")
    local = _to_arch(position[:, None, :2], arch_xy, arch_yaw)[:, 0]
    turn = planar_yaw(rotation) - arch_yaw
    half = CUBE_HALF * (turn.cos().abs() + turn.sin().abs())
    origin = torch.cat((arch_xy, torch.full_like(arch_xy[:, :1], TABLE_Z)), -1)
    return origin, arch_yaw, local, half


def _arch_point(origin, yaw, x, y, z=DRAG_Z):
    """Arch-frame point (x, y) at height z over the table, in the world."""
    c, s = yaw.cos(), yaw.sin()
    return origin + torch.stack((c * x - s * y, s * x + c * y, torch.full_like(x, z)), -1)


def _entry(ctx):
    origin, yaw, cube, half = _arch(ctx)
    x = torch.full_like(yaw, -ARCH_HALF[0] - HALF_SECTION - ENTRY_GAP)
    return _arch_point(origin, yaw, x, cube[:, 1] - half - BESIDE_GAP - HEAD_REACH), yaw + ENTRY_YAW


def _behind(ctx):
    origin, yaw, cube, half = _arch(ctx)
    return _arch_point(origin, yaw, cube[:, 0] + half + BEHIND_GAP + HALF_SECTION,
                       cube[:, 1] - half - BESIDE_GAP - HEAD_REACH), yaw


def _engaged(ctx):
    origin, yaw, cube, half = _arch(ctx)
    return _arch_point(origin, yaw, cube[:, 0] + half + BEHIND_GAP + HALF_SECTION,
                       cube[:, 1] - half - SIDE_GAP - HALF_SECTION), yaw


def _pulled(ctx):
    """Head point that leaves the cube centre at PULL_TO_X, dragged straight out along the tunnel."""
    origin, yaw, cube, half = _arch(ctx)
    final = (PULL_TO_X - origin[:, 0] + cube[:, 1] * yaw.sin()) / yaw.cos()
    return _arch_point(origin, yaw, final + half + HALF_SECTION, cube[:, 1] - half - SIDE_GAP - HALF_SECTION), yaw


def _freed(ctx):
    """Head point backed off the cube along the tunnel, so the hook no longer touches it."""
    head, yaw = _shaft(ctx)
    return head + 0.012 * torch.stack((yaw.cos(), yaw.sin(), torch.zeros_like(yaw)), -1), yaw


def slide(name: str, goal, speed: float, *, tol=0.006, timeout=10.0, servo=False) -> Phase:
    """Move the held hook's head point in a straight line to `goal(ctx)` -> (head (N, 3), yaw (N,)), latched on
    entry, turning the shaft along with it; the reference ramps at `speed`, the setpoint limit alone would drag
    the cube at 0.10 m/s."""
    key = f"{name}_slide"

    def enter(ctx, ids):
        head, start_yaw = _shaft(ctx)
        end, yaw = goal(ctx)
        turn = torch.atan2((yaw - start_yaw).sin(), (yaw - start_yaw).cos())
        ctx.remember(f"{key}_start", ids, head)
        ctx.remember(f"{key}_end", ids, end)
        ctx.remember(f"{key}_yaw", ids, start_yaw)
        ctx.remember(f"{key}_turn", ids, turn)

    def fraction(ctx):
        start, end = ctx.memo[f"{key}_start"], ctx.memo[f"{key}_end"]
        return (speed * ctx.time / (end - start).norm(dim=-1).clamp_min(1e-6)).clamp(max=1.0)

    def target(ctx):
        start, end, f = ctx.memo[f"{key}_start"], ctx.memo[f"{key}_end"], fraction(ctx)
        return hook_tcp(ctx, start + f[:, None] * (end - start), ctx.memo[f"{key}_yaw"] + f * ctx.memo[f"{key}_turn"])

    return Phase(name, target, gripper=CLOSE, tol=tol, done=lambda ctx: fraction(ctx) >= 1.0, timeout=timeout,
                 servo=servo, on_enter=enter)


def place_hook(name: str, goal, *, height=0.0, **phase) -> Phase:
    """Bring the held hook's head point to `goal(ctx)` -> (head, yaw), `height` over it, re-aimed every step."""

    def target(ctx):
        head, yaw = goal(ctx)
        return hook_tcp(ctx, head + head.new_tensor((0, 0, height)), yaw)

    return Phase(name, target, gripper=CLOSE, **phase)


def grasp(ctx):
    """Grip centre, TCP GRASP_Z over the underside; the gripper yaw is the shaft's, so that turning the hook
    along the tunnel later (shaft yaw near 0) keeps J7 near its middle."""
    position, rotation = ctx.pose("hook")
    _, yaw = _shaft(ctx)
    return position + position.new_tensor((0, 0, GRASP_Z)), yaw


def expert(env):
    return Expert(env, [
        settle(),
        *pick(grasp, clearance=0.08, lift=0.12),
        place_hook("carry", _entry, height=0.09, tol=0.01, rot_tol=0.05, timeout=14.0),
        place_hook("lower", _entry, tol=0.003, timeout=8.0, servo=True),
        slide("insert", _behind, SLIDE_SPEED),
        slide("engage", _engaged, PULL_SPEED),
        slide("pull", _pulled, PULL_SPEED, timeout=12.0),
        slide("free", _freed, PULL_SPEED, timeout=4.0),
        rise(0.04, gripper=CLOSE, name="lift_hook"),
    ])


TASK = Task(
    name="hook_pull", horizon_s=32.0, instruction="Use the hook to pull the purple cube out from under the arch",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=("cube",),
    sensors=(contact_sensor("hook_arch", ("hook", "hook"), ("arch", "arch")),
             contact_sensor("robot_arch", ("robot", ROOT_BODY), ("arch", "arch"))),
)
