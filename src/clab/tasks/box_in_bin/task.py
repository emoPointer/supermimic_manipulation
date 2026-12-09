"""BoxInBin on the KUKA cell: put the printed box flat in the printed bin and let go.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("box_in_bin")
    clab expert box_in_bin --controller imp --out ROLLOUTS
"""

from pathlib import Path

import torch

from clab.env.parts import fixed_part_cfg, free_part_cfg, load_parts
from clab.env.placement import Placement, apply_layout, sample_layout
from clab.env.task import Task, at_rest, contact_sensor, robot_touches
from clab.expert import Expert, fold_yaw, pick, place_object, planar_yaw, settle

ASSETS = Path(__file__).resolve().parent / "assets"
BOX_HALF_HEIGHT = 0.0505
FLOOR = 0.0095  # bin floor top over the bin root
GRASP_HEIGHT = 0.025  # TCP over the box centre, so the pads close on the upper half
INNER = (0.1025, 0.0675)  # half inner size of the bin
LAYOUT = (Placement("bin", z=0.0), Placement("box", z=BOX_HALF_HEIGHT))


def entities():
    parts = load_parts(ASSETS)
    return {"box": free_part_cfg(parts["box"], "box"), "bin": fixed_part_cfg({"bin": parts["bin"]}, "bin")}


def randomize(env, ids, generator):
    apply_layout(env, ids, sample_layout(env, LAYOUT, len(ids), generator))


def success(env):
    box, bin_ = env.scene["box"].data, env.scene["bin"].data
    offset = box.root_link_pos_w - bin_.root_link_pos_w
    c, s = torch.cos(_yaw(bin_)), torch.sin(_yaw(bin_))
    x = c * offset[:, 0] + s * offset[:, 1]
    y = -s * offset[:, 0] + c * offset[:, 1]
    inside = (x.abs() < INNER[0]) & (y.abs() < INNER[1])
    resting = (offset[:, 2] - FLOOR - BOX_HALF_HEIGHT).abs() < 0.015
    slow = at_rest(box)
    return inside & resting & slow & ~robot_touches(env, "box") & env.scene["box_support"].data.found.flatten(1).any(1)


def _yaw(data):
    q = data.root_link_quat_w
    return torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))


def grasp(ctx):
    position, rotation = ctx.pose("box")
    return position + position.new_tensor((0, 0, GRASP_HEIGHT)), fold_yaw(planar_yaw(rotation), torch.pi)


def goal(ctx):
    position, _ = ctx.pose("bin")
    return position + position.new_tensor((0, 0, FLOOR + BOX_HALF_HEIGHT + 0.004))


def expert(env):
    return Expert(env, [settle(), *pick(grasp), *place_object("box", goal)])


TASK = Task(
    name="box_in_bin", horizon_s=20.0, instruction="Put the red box into the yellow bin",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=("box",),
    sensors=(contact_sensor("box_support", ("box", "box"), ("bin", "bin")),),
)
