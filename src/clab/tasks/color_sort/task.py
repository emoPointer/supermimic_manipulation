"""ColorSort on the KUKA cell: each of three coloured cubes into the tray of its colour, all let go.

Entity names carry the colour (cube_red goes to tray_red); trays and cubes lie anywhere in the object region at any
yaw, so the colour-to-tray assignment lives only in the geometry. Trays are clamped for the episode, cubes are loose.
Each round the expert takes the cube nearest the TCP among those not yet placed, so its order follows the random layout.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("color_sort")
    clab expert color_sort --controller imp --out ROLLOUTS
"""

from pathlib import Path

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from clab.env.parts import fixed_part_cfg, free_part_cfg, load_parts
from clab.env.placement import Placement, apply_layout, sample_layout
from clab.env.task import Task, at_rest, contact_sensor, robot_touches, select, task_state
from clab.expert import Expert, Phase, fold_yaw, pick, place_object, planar_yaw, settle

ASSETS = Path(__file__).resolve().parent / "assets"
COLORS = ("red", "green", "brown")
KEY = "color_sort_color"
DONE = "color_sort_done"
CUBE_HALF = 0.0225
TRAY_HALF = 0.055
TRAY_FLOOR = 0.003  # floor top over the tray root
INNER_HALF = 0.052  # inside the walls
CUBE_SPACING = 0.10  # centre to centre: 59 mm of open fingers + 32 mm of neighbour leave 9 mm
FINGERS = (0.058, 0.012)  # [m] half footprint of the open fingers around a grasped cube, along and across the stroke
FINGER_GAP = 0.005  # open fingers to tray outline: they descend below the rim beside a cube
GRASP_HEIGHT = 0.009  # TCP over the cube centre: keeps the fingertip hull over the table
LIFT = 0.09  # carried cube bottom about 80 mm up, over 45 mm cubes and 20 mm trays
LAYOUT = (*(Placement(f"tray_{c}", z=0.0) for c in COLORS),
          *(Placement(f"cube_{c}", z=CUBE_HALF) for c in COLORS))


def entities():
    parts = load_parts(ASSETS)
    cubes = {f"cube_{c}": free_part_cfg(parts[f"cube_{c}"], f"cube_{c}") for c in COLORS}
    trays = {f"tray_{c}": fixed_part_cfg({f"tray_{c}": parts[f"tray_{c}"]}, f"tray_{c}") for c in COLORS}
    return {**cubes, **trays}


def _finger_points(xy, yaw):
    """Outline points (count, 10, 2) of the open fingers when the cube at `xy` with `yaw` is grasped."""
    grip = fold_yaw(yaw, torch.pi / 2)
    stroke = torch.stack((-grip.sin(), grip.cos()), -1)[:, None]
    across = torch.stack((grip.cos(), grip.sin()), -1)[:, None]
    along = torch.linspace(-FINGERS[0], FINGERS[0], 5, device=xy.device)[None, :, None]
    side = torch.tensor((-FINGERS[1], FINGERS[1]), device=xy.device)[None, :, None, None]
    return (xy[:, None, None] + side * across[:, None] + along[:, None] * stroke[:, None]).flatten(1, 2)


def fingers_clear(layout) -> torch.Tensor:
    """Layouts whose cubes stand CUBE_SPACING apart and whose open fingers around each cube, at its grasp yaw, stay
    FINGER_GAP clear of every tray: they descend below the rims beside the cube."""
    ok = torch.ones(len(layout["cube_red"][0]), dtype=torch.bool, device=layout["cube_red"][0].device)
    for i, color in enumerate(COLORS):
        xy, yaw = layout[f"cube_{color}"][0][:, :2], layout[f"cube_{color}"][1]
        for other in COLORS[:i]:
            ok &= (xy - layout[f"cube_{other}"][0][:, :2]).norm(dim=-1) >= CUBE_SPACING
        fingers = _finger_points(xy, yaw)
        for tray in COLORS:
            tray_xy, tray_yaw = layout[f"tray_{tray}"][0][:, :2], layout[f"tray_{tray}"][1]
            d = fingers - tray_xy[:, None]
            c, s = tray_yaw.cos()[:, None], tray_yaw.sin()[:, None]
            local = torch.stack((c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]), -1)
            ok &= (local.abs() - TRAY_HALF).clamp_min(0).norm(dim=-1).amin(-1) >= FINGER_GAP
    return ok


def _round(env) -> torch.Tensor:
    """Per world (N,), the current round's cube as an index into COLORS."""
    return task_state(env, KEY, lambda: torch.zeros(env.num_envs, dtype=torch.long, device=env.device))


def _chosen(env) -> torch.Tensor:
    """Per world and cube (N, 3), ordered as COLORS: a round has taken it already."""
    return task_state(env, DONE, lambda: torch.zeros((env.num_envs, len(COLORS)), dtype=torch.bool,
                                                     device=env.device))


def randomize(env, ids, generator):
    _round(env)[ids] = 0
    _chosen(env)[ids] = False
    apply_layout(env, ids, sample_layout(env, LAYOUT, len(ids), generator, accept=fingers_clear))


def _current(env, values):
    """Per world, the value of the current cube from a list ordered as COLORS."""
    return select(values, _round(env))


def sorted_cube(env, color):
    """Per world: the cube rests flat inside its own tray, supported by it, slow and free of the robot."""
    cube, tray = env.scene[f"cube_{color}"].data, env.scene[f"tray_{color}"].data
    offset = quat_apply_inverse(tray.root_link_quat_w, cube.root_link_pos_w - tray.root_link_pos_w)
    inside = (offset[:, :2].abs() < INNER_HALF).all(-1)
    resting = (offset[:, 2] - TRAY_FLOOR - CUBE_HALF).abs() < 0.01
    slow = at_rest(cube)
    supported = env.scene[f"{color}_support"].data.found.flatten(1).any(1)
    return inside & resting & slow & supported & ~robot_touches(env, f"cube_{color}")


def success(env):
    return sorted_cube(env, "red") & sorted_cube(env, "green") & sorted_cube(env, "brown")


def held(ctx):
    poses = [ctx.pose(f"cube_{color}") for color in COLORS]
    return _current(ctx.env, [p for p, _ in poses]), _current(ctx.env, [r for _, r in poses])


def grasp(ctx):
    position, rotation = held(ctx)
    return position + position.new_tensor((0, 0, GRASP_HEIGHT)), fold_yaw(planar_yaw(rotation), torch.pi / 2)


def goal(ctx):
    position = _current(ctx.env, [ctx.pose(f"tray_{color}")[0] for color in COLORS])
    return position + position.new_tensor((0, 0, TRAY_FLOOR + CUBE_HALF + 0.004))


def choose(k: int) -> Phase:
    """Make the cube not yet chosen nearest the TCP the current one; ends at once."""
    key = f"choose_{k}"

    def enter(ctx, ids):
        cubes = torch.stack([ctx.env.scene[f"cube_{color}"].data.root_link_pos_w[:, :2] for color in COLORS], 1)
        distance = (cubes - ctx.position[:, None, :2]).norm(dim=-1)
        choice = torch.where(_chosen(ctx.env), torch.inf, distance).argmin(-1)
        _round(ctx.env)[ids] = choice[ids]
        _chosen(ctx.env)[ids, choice[ids]] = True
        ctx.remember(f"{key}_p", ids, ctx.position)
        ctx.remember(f"{key}_r", ids, ctx.rotation)

    return Phase(key, lambda ctx: (ctx.memo[f"{key}_p"], ctx.memo[f"{key}_r"]), arrive=False, on_enter=enter)


def expert(env):
    # Every carry is above all cubes and trays, and each tray takes one cube, so any order is free of collisions
    phases = [settle()]
    for k in range(len(COLORS)):
        phases += [choose(k), *pick(grasp, clearance=0.08, lift=LIFT, name=f"pick_{k}")]
        phases += place_object(held, goal, hover=0.04, retreat=0.06, name=f"place_{k}")
    return Expert(env, phases)


TASK = Task(
    name="color_sort", horizon_s=45.0, instruction="Put each cube into the tray of its color",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=tuple(f"cube_{c}" for c in COLORS),
    sensors=tuple(contact_sensor(f"{c}_support", (f"cube_{c}", f"cube_{c}"), (f"tray_{c}", f"tray_{c}"))
                  for c in COLORS),
    nconmax=384, njmax=1536,
)
