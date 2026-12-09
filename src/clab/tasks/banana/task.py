"""Banana on the KUKA cell: put the real banana on the real plate (both modelled from their scan) and let go.

Success: banana/plate root XY distance under XY_TOLERANCE, root
height difference in HEIGHT_RANGE, banana-plate contact, not held, at rest. The banana is longer than the plate's
flat floor, so it lands with its ends on the sloped wall; the expert lowers it until its collision hulls clear
the plate's inner surface by PLACE_GAP everywhere.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("banana")
    clab expert banana --controller imp --out ROLLOUTS
"""

from dataclasses import replace
from pathlib import Path

import torch

from clab.cell.control import DECIMATION
from clab.env.parts import fixed_part_cfg, free_part_cfg, load_parts
from clab.env.placement import Placement, apply_layout, sample_layout
from clab.env.task import Task, at_rest, contact_sensor, robot_touches
from clab.expert import Expert, fold_yaw, pick, place_object, settle

ASSETS = Path(__file__).resolve().parent / "assets"
PARTS = load_parts(ASSETS)
BANANA, PLATE = PARTS["banana"], PARTS["plate"]
HULL_POINTS = BANANA["hull_points"]  # part frame
GRASP_POINT = BANANA["grasp_point"]  # centre of the banana's middle section, part frame
FOOTPRINT_CENTRE = (*BANANA["footprint_centre"], 0.0)  # centre of its smallest enclosing circle seen from above
FLOOR_Z, FLOOR_R, RIM_R, PLATE_H = PLATE["floor_z"], PLATE["floor_r"], PLATE["rim_r"], PLATE["height"]
INNER_RIM_R = RIM_R - 0.004  # cad.LIP
GRASP_RISE = 0.006  # TCP over the middle section's centre
PLACE_GAP = 0.005
XY_TOLERANCE = 0.05
HEIGHT_RANGE = (0.003, 0.12)
LAYOUT = (Placement("plate", z=0.0), Placement("banana", z=0.0005))


def entities():
    return {"banana": free_part_cfg(BANANA, "banana"), "plate": fixed_part_cfg({"plate": PLATE}, "plate")}


def randomize(env, ids, generator):
    apply_layout(env, ids, sample_layout(env, LAYOUT, len(ids), generator))


def _contact(data) -> torch.Tensor:
    """Plate contact within this action: a strictly negative distance in
    the substep history, or a current touch."""
    return (data.found > 0).any(dim=-1) | (data.dist_history < 0).any(dim=(-2, -1))


def success(env):
    banana, plate = env.scene["banana"].data, env.scene["plate"].data
    offset = banana.root_link_pos_w - plate.root_link_pos_w
    near = offset[:, :2].norm(dim=-1) < XY_TOLERANCE
    above = (offset[:, 2] > HEIGHT_RANGE[0]) & (offset[:, 2] < HEIGHT_RANGE[1])
    slow = at_rest(banana)
    return near & above & _contact(env.scene["banana_plate"].data) & slow & ~robot_touches(env, "banana")


def grasp(ctx):
    """Across the middle section: the fingers close along the banana's x, its narrow axis there."""
    position, rotation = ctx.pose("banana")
    point = position + (rotation @ position.new_tensor(GRASP_POINT)[:, None]).squeeze(-1)
    narrow = rotation[:, :, 0]
    yaw = torch.atan2(narrow[:, 1], narrow[:, 0]) - torch.pi / 2
    return point + point.new_tensor((0, 0, GRASP_RISE)), fold_yaw(yaw, torch.pi)


def _surface(r: torch.Tensor) -> torch.Tensor:
    """Height of the plate's inner surface over its bottom at radius r: the floor, then the straight wall."""
    wall = FLOOR_Z + (r - FLOOR_R) / (INNER_RIM_R - FLOOR_R) * (PLATE_H - FLOOR_Z)
    return torch.where(r <= FLOOR_R, torch.full_like(r, FLOOR_Z), wall.clamp(max=PLATE_H))


def goal(ctx):
    """Root position with the banana's footprint centre over the plate's centre, as low as keeps every collision
    hull point, as the banana now hangs in the hand, PLACE_GAP over the plate's inner surface."""
    plate, _ = ctx.pose("plate")
    _, rotation = ctx.pose("banana")
    centre = (rotation @ rotation.new_tensor(FOOTPRINT_CENTRE)[:, None]).squeeze(-1)
    points = rotation.new_tensor(HULL_POINTS) @ rotation.transpose(-1, -2)  # (N, P, 3), relative to the root
    target = plate.clone()
    target[:, :2] -= centre[:, :2]
    r = (points[..., :2] + target[:, None, :2] - plate[:, None, :2]).norm(dim=-1)
    target[:, 2] += (_surface(r) - points[..., 2]).amax(-1) + PLACE_GAP
    return target


def expert(env):
    return Expert(env, [settle(), *pick(grasp), *place_object("banana", goal)])


TASK = Task(
    name="banana", horizon_s=32.0, instruction="Put the banana on the red plate",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=("banana",),
    sensors=(replace(contact_sensor("banana_plate", ("banana", "banana"), ("plate", "plate"), fields=("found", "dist"),
                                     reduce="mindist"),
                     history_length=DECIMATION),),
)  # PLACEHOLDERS: banana mass, plate floor height, banana friction (the PLA value)
