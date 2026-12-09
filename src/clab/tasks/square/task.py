"""Square on the KUKA cell: grasp the printed nut by its side handle, thread it over the fixed peg, seat it, let go.

Success is the final state only (AssemblyCriteria defaults): the peg runs through the hole, the nut lies on the base
(height within 2 mm of the seated offset, tilt at most 5 deg, the base carries it), penetrations at most 1 mm, the
nut is at rest and the robot has let go. How the nut was grasped does not matter.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("square")
    clab expert square --controller imp --out ROLLOUTS
"""

from dataclasses import replace
from pathlib import Path

import torch
from mjlab.sensor import ContactMatch, ContactSensorCfg

from clab.env.parts import fixed_part_cfg, free_part_cfg, load_parts
from clab.env.placement import Placement, apply_layout, sample_layout
from clab.env.task import Task, contact_sensor, robot_touches
from clab.expert import Expert, fold_yaw, pick, place_object, planar_yaw, settle, turn_about_z
from clab.tasks.square.geometry import (
    NUT_HALF_HEIGHT,
    NUT_SEATED_OFFSET,
    AssemblyCriteria,
    seating_geometry,
)

ASSETS = Path(__file__).resolve().parent / "assets"
CRITERIA = AssemblyCriteria()
PEG_ROOT_Z = 0.06  # peg root over the table: base bottom on the table
HANDLE_X = 0.064  # grasp point on the exposed handle, nut frame
GRASP_HEIGHT = 0.013  # TCP over the nut centre: the closed pads end about 2 mm above the table
SEAT_DROP = 0.003  # let go this far above the seat
TURN_RATE = 0.45  # [rad/s] just under the OSC setpoint limit
MAX_PLACE_R = 0.74  # TCP radius kept inside the 0.76 m far arc when the handle points outward
MIN_PLACE_X, MIN_PLACE_R = 0.415, 0.47  # and off the x >= 0.40 edge and the near arc when it points back
LAYOUT = (Placement("peg", z=PEG_ROOT_Z), Placement("nut", z=NUT_HALF_HEIGHT))


def entities():
    parts = load_parts(ASSETS)
    return {"nut": free_part_cfg(parts["nut"], "nut"), "peg": fixed_part_cfg({"peg": parts["peg"]}, "peg")}


def randomize(env, ids, generator):
    apply_layout(env, ids, sample_layout(env, LAYOUT, len(ids), generator))


def success_terms(env):
    nut, peg = env.scene["nut"].data, env.scene["peg"].data
    seated = seating_geometry(nut.root_link_pos_w, nut.root_link_quat_w, peg.root_link_pos_w, peg.root_link_quat_w,
                              CRITERIA)
    base = env.scene["nut_base_support"].data
    supported = (base.found > 0).any(-1) & (base.force[..., 2].sum(-1).abs() >= CRITERIA.support_force_min)
    safe = torch.ones_like(seated)
    for name in ("nut_peg_contact", "nut_table_contact"):
        data = env.scene[name].data
        safe &= ((data.found == 0) | (data.dist >= -CRITERIA.max_penetration)).all(-1)
    slow = (nut.root_link_lin_vel_w.norm(dim=-1) <= CRITERIA.linear_speed_max) & (
        nut.root_link_ang_vel_w.norm(dim=-1) <= CRITERIA.angular_speed_max)
    return dict(seated=seated, supported=supported, no_penetration=safe, slow=slow,
                released=~robot_touches(env, "nut"))


def success(env):
    terms = iter(success_terms(env).values())
    result = next(terms).clone()
    for value in terms:
        result &= value
    return result


def plan_turn(ctx, ids):
    """Latch the yaw turn squaring the hole with the peg: 7.75 mm clearance aligned, only 1.5 mm at 45 deg. The four
    square yaws differ by where the handle ends; take the smallest turn that leaves the TCP in reach."""
    _, nut = ctx.pose("nut")
    peg_position, peg = ctx.pose("peg")
    yaw = planar_yaw(nut)
    turns = planar_yaw(peg)[:, None] - yaw[:, None] + ctx.position.new_tensor((0, 1, 2, 3)) * torch.pi / 2
    turns = torch.remainder(turns + torch.pi, 2 * torch.pi) - torch.pi
    final = yaw[:, None] + turns
    tcp = torch.stack((peg_position[:, 0, None] + HANDLE_X * final.cos(),
                       peg_position[:, 1, None] + HANDLE_X * final.sin()), -1)
    reach = tcp.norm(dim=-1)
    out = (reach > MAX_PLACE_R) | (reach < MIN_PLACE_R) | (tcp[..., 0] < MIN_PLACE_X)
    best = (turns.abs() + 10.0 * out).argmin(-1, keepdim=True)
    ctx.remember("turn", ids, turns.gather(1, best).squeeze(1))


def grasp(ctx):
    position, rotation = ctx.pose("nut")
    point = position + rotation[:, :, 0] * HANDLE_X
    point[:, 2] = position[:, 2] + GRASP_HEIGHT
    turn = ctx.memo["turn"]  # centre the wrist's whole swing on J7's middle
    return point, fold_yaw(planar_yaw(rotation) + turn / 2, torch.pi) - turn / 2


def goal(ctx):
    position, _ = ctx.pose("peg")
    return position + position.new_tensor((0, 0, NUT_SEATED_OFFSET + SEAT_DROP))


def expert(env):
    # Servo winds up over a long descent and overshoots 8 mm, into the table here; the hole has 7.75 mm per side
    approach, descend, close, lift = pick(grasp, lift=0.12)
    carry, hover, lower, release, retreat = place_object("nut", goal, hover=0.06, retreat=0.05)
    start = settle()
    enter = start.on_enter

    def on_enter(ctx, ids):
        enter(ctx, ids)
        plan_turn(ctx, ids)

    align = turn_about_z(lambda ctx: ctx.memo["turn"], rate=TURN_RATE, name="align")
    return Expert(env, [replace(start, on_enter=on_enter), approach, replace(descend, servo=False, tol=0.004), close,
                        lift, align, carry, hover, replace(lower, servo=False, tol=0.004), release, retreat])


def _sensors():
    nut = ContactMatch(mode="body", pattern="nut", entity="nut")
    support = ContactSensorCfg(name="nut_base_support", primary=nut,
                               secondary=ContactMatch(mode="geom", pattern="peg_collision_0", entity="peg"),
                               fields=("found", "force"), reduce="netforce")
    pairs = (contact_sensor(name, ("nut", "nut"), other, fields=("found", "dist"), reduce="mindist")
             for name, other in (("nut_peg_contact", ("peg", "peg")), ("nut_table_contact", ("fixtures", "table"))))
    return (support, *pairs)


TASK = Task(
    name="square", horizon_s=20.0, instruction="Put the green square nut onto the red peg",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=("nut",), sensors=_sensors(), success_terms=success_terms,
)
