"""CupStack on the KUKA cell: nest the small cup in the middle one and the middle one in the large one, let go.

The large cup stays where it is. Each held cup is gripped high, on the 12 mm under its rim, so that it can be let go
with the pads just clear of the large cup's rim: the drop onto the nested rest is then about 2 cm, which the
tapered walls funnel without tipping or bouncing out. Order: middle into large, then small into middle.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("cup_stack")
    clab expert cup_stack --controller imp --out ROLLOUTS
"""

from dataclasses import replace
from pathlib import Path

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.cell.workspace import TABLE_Z
from clab.env.parts import free_part_cfg, load_parts
from clab.env.placement import Placement, apply_layout, sample_layout
from clab.env.task import Task, at_rest, robot_touches
from clab.expert import Expert, pick, place_object, settle

ASSETS = Path(__file__).resolve().parent / "assets"
CUPS = ("large", "middle", "small")
HEIGHT = {"large": 0.070, "middle": 0.064, "small": 0.058}  # cad.CUPS
NEST_DEPTH = 0.003  # a nested cup rests on the floor of the one around it (cad: 1.2 mm radial gap)
DEPTH_TOL = 0.005  # design: nested depth within 5 mm
MAX_PENETRATION = 0.001  # design: contact penetration at most 1 mm, so a cup through a floor is no success
INSIDE_XY = 0.005  # axis offset of a nested cup; the walls allow about 1 mm
MAX_TILT = torch.pi / 18  # design: mouth tilt at most 10 deg
GRIP_DEPTH = 0.012  # pads close on this much wall under the rim
PAD_BELOW_TCP = 0.016  # pad bottom under the TCP when closed on a 57-66 mm wall (0.015-0.017 measured)
RIM_CLEARANCE = 0.004  # pad bottom over the large cup's rim when letting go
RELEASE_TOL = 0.002  # the walls leave 3 mm around the held cup's base at release height
# PLACEHOLDER, not measured. At the default 0.02 s a cup landing at 0.7 m/s sinks about 5 mm into a 3 mm floor and
# a foot passes through it (7 of 32 worlds); printed PLA is far stiffer than that
CONTACT_TIMECONST = 0.005
LAYOUT = tuple(Placement(name, z=0.0) for name in CUPS)
# Between cup outlines: the open fingers reach about 61 mm from the gripped cup's axis, the smallest cup's wall is
# 28.5 mm from it, so a neighbour stays about 12 mm clear while gripping under a rim
CUP_GAP = 0.045


def entities():
    parts = load_parts(ASSETS)
    return {name: _apart(free_part_cfg(parts[name], name), name, 0.15 * (i - 1)) for i, name in enumerate(CUPS)}


def _apart(cfg, name, y):
    """Compile the cup on the table at its own spot (three cups in one place overflow the first contact buffer),
    with its contact stiffened: see CONTACT_TIMECONST."""

    def spec_fn():
        spec = cfg.spec_fn()
        spec.body(name).pos = (0.55, y, TABLE_Z)
        for geom in spec.geoms:
            if "_collision_" in geom.name:
                geom.solref = (CONTACT_TIMECONST, 1.0)
        return spec

    return replace(cfg, spec_fn=spec_fn)


def randomize(env, ids, generator):
    apply_layout(env, ids, sample_layout(env, LAYOUT, len(ids), generator, gap=CUP_GAP))


def _nested(env, inner, outer):
    a, b = env.scene[inner].data.root_link_pos_w, env.scene[outer].data.root_link_pos_w
    offset = a - b
    depth = offset[:, 2] - NEST_DEPTH
    return (offset[:, :2].norm(dim=-1) < INSIDE_XY) & (depth.abs() <= DEPTH_TOL) & (depth >= -MAX_PENETRATION)


def success(env):
    ok = _nested(env, "small", "middle") & _nested(env, "middle", "large")
    for name in CUPS:
        data = env.scene[name].data
        upright = matrix_from_quat(data.root_link_quat_w)[:, 2, 2] >= torch.cos(torch.tensor(MAX_TILT))
        slow = at_rest(data)
        ok &= upright & slow & ~robot_touches(env, name)
    return ok


def grasp_of(name):
    def grasp(ctx):
        position, _ = ctx.pose(name)
        tcp = position + position.new_tensor((0, 0, HEIGHT[name] - GRIP_DEPTH + PAD_BELOW_TCP))
        return tcp, torch.zeros_like(position[:, 0])

    return grasp


def goal_in(held, receiver):
    """Root of the held cup when let go: over the receiver's axis, as low as the pads clearing the large rim allow,
    never under the nested rest."""

    def goal(ctx):
        position, _ = ctx.pose(receiver)
        held_z = ctx.pose(held)[0][:, 2]
        rim = ctx.pose("large")[0][:, 2] + HEIGHT["large"]
        release = rim + RIM_CLEARANCE + PAD_BELOW_TCP - (ctx.position[:, 2] - held_z)
        z = torch.maximum(position[:, 2] + NEST_DEPTH, release)
        return torch.cat((position[:, :2], z[:, None]), -1)

    return goal


def expert(env):
    return Expert(env, [
        settle(),
        *pick(grasp_of("middle"), name="pick_middle"),
        *place_object("middle", goal_in("middle", "large"), name="place_middle", tol=RELEASE_TOL),
        *pick(grasp_of("small"), name="pick_small"),
        *place_object("small", goal_in("small", "middle"), name="place_small", tol=RELEASE_TOL),
    ])


TASK = Task(
    name="cup_stack", horizon_s=40.0, instruction="Nest the red cup in the green cup, then the brown cup in the red cup",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=CUPS, nconmax=384, njmax=1536,
)
