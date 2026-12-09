"""MugHang on the KUKA cell: thread the printed mug's handle onto the tree's branch and let it hang.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("mug_hang")
    clab expert mug_hang --controller imp --out ROLLOUTS
"""

import math
from pathlib import Path

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse

from clab.cell.workspace import TABLE_Z
from clab.env.parts import add_part, fixed_part_cfg, load_parts, set_inertial
from clab.env.placement import Placement, apply_layout, sample_layout, tcp_reachable
from clab.env.task import Task, at_rest, contact_sensor, robot_touches
from clab.expert import (
    CLOSE,
    Expert,
    Phase,
    object_goal_tcp,
    open_gripper,
    pick,
    planar_yaw,
    rise,
    settle,
)

# geometry of the mug and tree
MUG_BOTTOM_OFFSET = -0.0420880482
HANDLE_ANCHOR = (0.0, 0.03, 0.0)
TREE_BOTTOM_OFFSET = -0.095
BRANCH_INNER = (0.015, 0.0, 0.055)
BRANCH_OUTER = (0.095, 0.0, 0.055)
BRANCH_LENGTH = 0.08
ASSETS = Path(__file__).resolve().parent / "assets"
LAYOUT = (Placement("tree", z=-TREE_BOTTOM_OFFSET), Placement("mug", z=0.0005 - MUG_BOTTOM_OFFSET))
# Success, in the tree frame: root box, height, handle on the finite branch segment
ROOT_BOX = (0.085, 0.05)
MIN_HEIGHT = 0.11  # [m] mug root over the table top
HANDLE_RADIAL = 0.018  # [m] handle anchor to the branch segment
PROJECTION_MARGIN = 0.005
MIN_ALIGNMENT = 0.75  # mug x . branch direction
FREE_DAMPING = 0.0005  # placeholder freejoint damping, not measured on the print
GRASP = (0.0, -0.0505, 0.016)  # mug frame: wall opposite the handle, 25 mm below the rim
HOLE = (0.0, 0.0277, -0.0008)  # mug frame: centre of the handle hole
BRANCH_Z = BRANCH_INNER[2]  # tree frame
PRE_THREAD_X, HANG_X = 0.115, 0.060  # tree x of the hole: past the branch tip, then on the branch
CARRY_OVER = 0.10  # [m] over the thread height, so the mug bottom passes over the post top
LIFT = 0.21  # [m] TCP lift off the table, to the carry height
SEAT_DROP = 0.010  # [m] from the hole centred on the branch to the handle just over it
MAX_GRASP_YAW = math.radians(150)  # J7 room at the pick


def mug_cfg(part: dict) -> EntityCfg:
    def spec_fn():
        spec = mujoco.MjSpec()
        body = spec.worldbody.add_body(name="mug")
        body.add_freejoint(name="mug_free").damping[:] = (FREE_DAMPING, 0.0, 0.0)
        add_part(spec, body, part, name="mug")
        set_inertial(body, part)
        return spec

    return EntityCfg(spec_fn=spec_fn)


def entities():
    parts = load_parts(ASSETS)
    return {"mug": mug_cfg(parts["mug"]),
            "tree": fixed_part_cfg({"tree": parts["tree"], "branch": parts["branch"]}, "tree")}


def hang_reachable(layout) -> torch.Tensor:
    """Layouts whose carry, pre-thread and hang TCP poses (hang_target with the GRASP hold) are reachable."""
    position, yaw = layout["tree"]
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    hole = position.new_tensor((PRE_THREAD_X, PRE_THREAD_X, HANG_X))  # carry, descend, thread
    local_y = GRASP[1] - HOLE[1]  # the mug turned as the tree: TCP = hole + (GRASP - HOLE) in the tree frame
    x = position[:, :1] + c * hole - s * local_y
    y = position[:, 1:2] + s * hole + c * local_y
    z = position[:, 2:3] + BRANCH_Z - HOLE[2] + GRASP[2] + hole.new_tensor((CARRY_OVER, 0.0, 0.0))
    return tcp_reachable(torch.stack((x, y, z.expand_as(x)), -1)).all(-1)


def randomize(env, ids, generator):
    apply_layout(env, ids, sample_layout(env, LAYOUT, len(ids), generator, accept=hang_reachable))


def handle_geometry(mug, tree):
    """Anchor distance to the finite branch segment, projection along it, and branch direction . mug x."""
    pos, quat = mug.root_link_pos_w, mug.root_link_quat_w

    def in_mug(point):
        point = pos.new_tensor(point).expand_as(pos)
        return quat_apply_inverse(quat, tree.root_link_pos_w + quat_apply(tree.root_link_quat_w, point) - pos)

    inner, outer = in_mug(BRANCH_INNER), in_mug(BRANCH_OUTER)
    direction = (outer - inner) / BRANCH_LENGTH
    anchor = pos.new_tensor(HANDLE_ANCHOR)
    projection = ((anchor - inner) * direction).sum(-1)
    closest = inner + projection.clamp(0, BRANCH_LENGTH)[:, None] * direction
    return (anchor - closest).norm(dim=-1), projection, direction[:, 0]


def success(env):
    mug, tree = env.scene["mug"].data, env.scene["tree"].data
    relative = quat_apply_inverse(tree.root_link_quat_w, mug.root_link_pos_w - tree.root_link_pos_w)
    radial, projection, alignment = handle_geometry(mug, tree)
    placed = ((relative[:, 0].abs() < ROOT_BOX[0]) & (relative[:, 1].abs() < ROOT_BOX[1])
              & (mug.root_link_pos_w[:, 2] > TABLE_Z + MIN_HEIGHT))
    engaged = ((radial <= HANDLE_RADIAL) & (projection >= -PROJECTION_MARGIN)
               & (projection <= BRANCH_LENGTH + PROJECTION_MARGIN) & (alignment >= MIN_ALIGNMENT))
    slow = at_rest(mug)
    supported = env.scene["mug_on_tree"].data.found.flatten(1).any(1)
    return placed & engaged & slow & supported & ~robot_touches(env, "mug")


def grasp(ctx):
    """Pinch the wall opposite the handle, fingers across it. The hand ends at the tree's yaw, which puts the wrist
    camera on the branch tip's side, away from the post; if the pick would run out of J7, it uses the other side."""
    position, rotation = ctx.pose("mug")
    _, tree_rotation = ctx.pose("tree")
    tree_yaw = planar_yaw(tree_rotation)
    delta = torch.remainder(tree_yaw - planar_yaw(rotation) + torch.pi, 2 * torch.pi) - torch.pi
    yaw = tree_yaw - delta
    yaw = torch.where(yaw.abs() > MAX_GRASP_YAW, yaw - yaw.sign() * torch.pi, yaw)
    point = (rotation @ position.new_tensor(GRASP)[..., None]).squeeze(-1)
    return position + point, yaw


def hang_target(hole_x, *, drop=0.0, over=0.0):
    """TCP pose that puts the upright mug's hole at tree (hole_x, 0, branch height - drop), `over` higher in world."""

    def target(ctx):
        position, rotation = ctx.pose("tree")
        point = position.new_tensor((hole_x, -HOLE[1], BRANCH_Z - drop - HOLE[2]))
        root = position + (rotation @ point[..., None]).squeeze(-1)
        root[:, 2] += over
        return object_goal_tcp(ctx, "mug", root, rotation)

    return target


def expert(env):
    return Expert(env, [
        settle(), *pick(grasp, lift=LIFT),
        Phase("carry", hang_target(PRE_THREAD_X, over=CARRY_OVER), gripper=CLOSE, tol=0.01, timeout=12.0),
        Phase("descend", hang_target(PRE_THREAD_X), gripper=CLOSE, tol=0.003, timeout=5.0, servo=True),
        Phase("thread", hang_target(HANG_X), gripper=CLOSE, tol=0.003, timeout=4.0, servo=True),
        Phase("seat", hang_target(HANG_X, drop=SEAT_DROP), gripper=CLOSE, tol=0.003, timeout=3.0, servo=True),
        open_gripper(), rise(0.12),
    ])


TASK = Task(
    name="mug_hang", horizon_s=24.0, instruction="Hang the red mug on the wooden mug tree",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=("mug",),
    sensors=(contact_sensor("mug_on_tree", ("mug", "mug"), ("tree", "tree")),), nconmax=512, njmax=2048,
)
