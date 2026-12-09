"""ShelfPlace on the KUKA cell: lift the real bowl by its rim onto the top of the real wooden drawer box (both
modelled from their scan, cad.py) and let go.

The bowl's 113 mm rim is wider than the open gripper, so the fingers pinch its wall, closing radially, one finger
inside the bowl, at the rim point a quarter turn from the robot's side, on the side away from the box: the point
nearest the robot can be too close to the base for the elbow when the bowl is on the near arc.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("shelf_place")
    clab expert shelf_place --controller imp --out ROLLOUTS
"""

from pathlib import Path

import torch

from clab.env.parts import fixed_part_cfg, free_part_cfg, load_parts
from clab.env.placement import Placement, apply_layout, sample_layout
from clab.env.task import Task, at_rest, contact_sensor, robot_touches
from clab.expert import Expert, fold_yaw, pick, place_object, settle

ASSETS = Path(__file__).resolve().parent / "assets"
PARTS = load_parts(ASSETS)
SHELF, BOWL = PARTS["shelf"], PARTS["bowl"]
TOP_Z = SHELF["top_z"]  # top board over the table: 125.5 mm carcass, 16.6 mm board
TOP_SIZE, TOP_X = SHELF["top_size"], SHELF["top_x"]
RIM_R, BOWL_H, WALL, FOOT_R = BOWL["rim_r"], BOWL["height"], BOWL["wall"], BOWL["foot_r"]
GRASP_DEPTH = 0.014  # TCP (closed pad centre) under the rim: pads on the near-vertical top of the wall
PLACE_GAP = 0.004  # lowest point of the foot over the box's top at release: the bowl hangs ~12 deg in the pinch
LIFT = 0.22  # over the grasp, before carrying: the bowl's bottom clears the 142 mm box
CARRY_Z = 0.27  # TCP height while carrying
HEIGHT_TOL = 0.003
TILT_COS = 0.9848  # cos 10 deg
LAYOUT = (Placement("shelf", z=0.0), Placement("bowl", z=0.0005))
LAYOUT_GAP = 0.05


def entities():
    return {"bowl": free_part_cfg(BOWL, "bowl"), "shelf": fixed_part_cfg({"shelf": SHELF}, "shelf")}


def randomize(env, ids, generator):
    apply_layout(env, ids, sample_layout(env, LAYOUT, len(ids), generator, gap=LAYOUT_GAP))


def _local(env, position):
    """Shelf-frame position of world points."""
    shelf = env.scene["shelf"].data
    offset = position - shelf.root_link_pos_w
    q = shelf.root_link_quat_w
    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack((c * offset[:, 0] + s * offset[:, 1], -s * offset[:, 0] + c * offset[:, 1], offset[:, 2]), -1)


def success(env):
    bowl = env.scene["bowl"].data
    local = _local(env, bowl.root_link_pos_w)
    on_top = ((local[:, 0] - TOP_X).abs() < TOP_SIZE[0] / 2) & (local[:, 1].abs() < TOP_SIZE[1] / 2)
    height = (local[:, 2] - TOP_Z).abs() <= HEIGHT_TOL
    q = bowl.root_link_quat_w
    upright = 1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2) >= TILT_COS  # world z component of the bowl axis
    slow = at_rest(bowl)
    supported = env.scene["bowl_support"].data.found.flatten(1).any(1)
    return on_top & height & upright & slow & supported & ~robot_touches(env, "bowl")


def grasp(ctx):
    """On the rim's middle, square to the line from the robot base, on the side away from the box; fingers closing
    along the radius there. The wrist camera then looks along the line from the base, out or in, whichever keeps J7
    central: carried, it rides 84 mm over the TCP, far over the box's top."""
    bowl, _ = ctx.pose("bowl")
    shelf, _ = ctx.pose("shelf")
    radial = torch.atan2(bowl[:, 1], bowl[:, 0]) + torch.pi / 2
    toward_box = (shelf[:, :2] - bowl[:, :2]) * torch.stack((radial.cos(), radial.sin()), -1)
    radial = torch.where(toward_box.sum(-1) > 0, radial + torch.pi, radial)
    direction = torch.stack((radial.cos(), radial.sin(), torch.zeros_like(radial)), -1)
    point = bowl + (RIM_R - WALL / 2) * direction
    point[:, 2] = bowl[:, 2] + BOWL_H - GRASP_DEPTH
    return point, fold_yaw(radial - torch.pi / 2, torch.pi)  # closing axis at yaw + pi/2


def goal(ctx):
    """Bottom centre over the top's centre, as low as keeps the foot's ring, as the bowl now hangs in the hand,
    PLACE_GAP over the top."""
    position, rotation = ctx.pose("shelf")
    landing = position + (rotation @ position.new_tensor((TOP_X, 0.0, TOP_Z))[:, None]).squeeze(-1)
    _, bowl = ctx.pose("bowl")
    angles = torch.linspace(0.0, 2 * torch.pi, 25, device=position.device)[:-1]
    foot = torch.stack((angles.cos(), angles.sin(), torch.zeros_like(angles)), -1) * FOOT_R  # (P, 3) bowl frame
    lowest = (foot @ bowl.transpose(-1, -2))[..., 2].amin(-1)  # (N,) relative to the bottom centre
    landing[:, 2] += PLACE_GAP - lowest
    return landing


def expert(env):
    return Expert(env, [settle(0.25), *pick(grasp, lift=LIFT),
                        *place_object("bowl", goal, hover=0.03, retreat=0.06, travel_z=CARRY_Z)])


TASK = Task(
    name="shelf_place", horizon_s=20.0, instruction="Put the blue bowl on top of the wooden box",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=("bowl",),
    sensors=(contact_sensor("bowl_support", ("bowl", "bowl"), ("shelf", "shelf")),),
)  # PLACEHOLDERS: bowl mass, wall and floor thickness; box pull sizes
