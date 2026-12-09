"""Drawer on the KUKA cell: grasp and lift the pod, release it in the open drawer, push the drawer shut by contact.
The housing and drawer model the real yellow drawer box (cad.py, from its scan); the pod is a printed coffee pod.

The ordered process is a small per-world state (`Process`) that
`success` advances once per policy step: stable two-finger grasp and lift, release inside, contact push, final hold.
The housing, with the drawer pulled out, and the pod lie wholly inside the object region at any yaw; a layout is
kept only if the pod's release point and the push's start and end stay inside the TCP workspace (drawer_reachable).
In the 0.29 m deep region the 0.36 m housing ends up sideways, its open side towards y = 0.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("drawer")
    clab expert drawer --controller imp --out ROLLOUTS
"""

import math
from pathlib import Path

import mujoco
import torch
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.cell import names as D
from clab.cell.control import POLICY_DT
from clab.env.parts import add_part, free_part_cfg, load_parts, set_inertial
from clab.env.placement import Placement, apply_layout, sample_layout, tcp_reachable
from clab.env.task import Task, at_rest, contact_sensor, robot_touches, task_state
from clab.expert import CLOSE, Expert, Phase, fold_yaw, pick, place_object, planar_yaw, rise, settle

ASSETS = Path(__file__).resolve().parent / "assets"
PARTS = load_parts(ASSETS)
SLIDE_RANGE = (0.0, 0.14)  # [m] the 211 mm tray keeps 71 mm inside at the far stop
INITIAL_SLIDE = 0.13
SLIDE_DAMPING = 0.1  # [N s/m] placeholder for the real runners, not measured
SLIDE_FRICTIONLOSS = 0.5  # [N] placeholder, not measured; at 0 the shut drawer crept open under the pod's contacts
HOUSING_Z = 0.0  # housing root on the table
DRAWER_FLOOR = PARTS["drawer"]["floor_z"]  # drawer floor top over the housing root
OPENING = PARTS["housing"]["opening_x"]  # housing's open face, housing frame
FRONT = PARTS["knob"]["face_x"]  # the knob's face, the drawer's foremost point, drawer frame
POD_HALF = 0.023103  # pod root to its bottom and top
# Process thresholds
GRASP_STEPS = math.ceil(0.3 / POLICY_DT - 1e-9)
RELEASE_STEPS = math.ceil(0.3 / POLICY_DT - 1e-9)
MIN_POD_LIFT = 0.04
MIN_CLOSE_DELTA = 0.015
CLOSED = 0.03
# Expert
POD_PLACE_X = OPENING - INITIAL_SLIDE / 2  # pod centre in the drawer frame: mid-way along the opening at the start
FINGER_HALF = 0.017  # TCP to the front panel at contact: the closed spring links touch first, pads are 11 mm
GRASP_Z = 0.008  # TCP over the pod root: closed pads reach 21.6 mm below the TCP, so they stay off the table
PUSH_Z = PARTS["knob"]["z"]  # TCP over the housing root while pushing: closed pads meet the knob (27 to 59 mm)
PUSH_TO = 0.008  # [m] slide the push aims for, short of the 0 stop
LAYOUT = (Placement("drawer", z=HOUSING_Z, joints=(("slide", INITIAL_SLIDE),)), Placement("pod", z=POD_HALF))
# Key TCP points in the housing frame at reset: the pod's release (goal + GRASP_Z), the push's start, end and back-off
KEY_POINTS = (
    (INITIAL_SLIDE + POD_PLACE_X, DRAWER_FLOOR + POD_HALF + 0.006 + GRASP_Z),
    (INITIAL_SLIDE + FRONT + FINGER_HALF + 0.03, PUSH_Z),
    (PUSH_TO + FRONT + FINGER_HALF, PUSH_Z),
    (PUSH_TO + FRONT + FINGER_HALF + 0.04, PUSH_Z),
)


def fixture_cfg() -> EntityCfg:
    """Mocap housing clamped to the table and the drawer on a passive slide along the housing x axis."""
    parts = PARTS

    def spec_fn():
        spec = mujoco.MjSpec()
        housing = spec.worldbody.add_body(name="housing", mocap=True)
        add_part(spec, housing, parts["housing"], name="housing")
        set_inertial(housing, parts["housing"])
        drawer = housing.add_body(name="drawer")
        drawer.add_joint(name="slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=(1, 0, 0), limited=True,
                         range=SLIDE_RANGE, damping=(SLIDE_DAMPING, 0, 0), frictionloss=SLIDE_FRICTIONLOSS)
        add_part(spec, drawer, parts["drawer"], name="drawer")
        add_part(spec, drawer, parts["knob"], name="knob")
        set_inertial(drawer, parts["drawer"], parts["drawer"]["mass"] + parts["knob"]["mass"])
        # The slide is the guide. Faces 0 mm apart on a mocap parent, which the parent filter misses, only give the
        # joint phantom friction that differs per world with float rounding at the housing yaw
        spec.add_exclude(bodyname1="housing", bodyname2="drawer")
        return spec

    return EntityCfg(spec_fn=spec_fn, articulation=EntityArticulationInfoCfg(actuators=()))


def entities():
    return {"drawer": fixture_cfg(), "pod": free_part_cfg(PARTS["pod"], "pod")}


class Process:
    """Per-world ordered milestones: 0 grasp/lift, 1 release inside, 2 contact push, 3 closed (final hold).
    A lost grasp after it was confirmed, a drop outside the drawer or the pod leaving the drawer while it is
    pushed fails the world for the episode."""

    def __init__(self, count, device):
        self.stage = torch.zeros(count, dtype=torch.long, device=device)
        self.pod_z0 = torch.zeros(count, device=device)
        self.close_q = torch.zeros(count, device=device)
        self.grasp_count = torch.zeros(count, dtype=torch.long, device=device)
        self.release_count = torch.zeros_like(self.grasp_count)
        self.confirmed = torch.zeros(count, dtype=torch.bool, device=device)
        self.pushed = torch.zeros_like(self.confirmed)
        self.failed = torch.zeros_like(self.confirmed)

    def reset(self, ids, pod_z):
        self.stage[ids] = 0
        self.pod_z0[ids] = pod_z
        for name in ("close_q", "grasp_count", "release_count", "confirmed", "pushed", "failed"):
            getattr(self, name)[ids] = 0

    def update(self, *, slide, pod_z, inside, grasped, contact):
        prior, alive = self.stage.clone(), ~self.failed
        lifting = (prior == 0) & alive
        self.grasp_count = torch.where(lifting, torch.where(grasped, self.grasp_count + 1, 0), self.grasp_count)
        self.failed |= lifting & self.confirmed & ~grasped
        self.confirmed |= lifting & (self.grasp_count >= GRASP_STEPS)
        lifted = lifting & ~self.failed & self.confirmed & grasped & (pod_z - self.pod_z0 >= MIN_POD_LIFT)
        self.stage[lifted] = 1

        releasing = (prior == 1) & alive
        self.failed |= releasing & ~grasped & ~inside
        free = releasing & ~grasped & inside
        self.release_count = torch.where(releasing, torch.where(free, self.release_count + 1, 0), self.release_count)
        released = releasing & ~self.failed & (self.release_count >= RELEASE_STEPS)
        self.stage[released] = 2
        self.close_q[released] = slide[released]

        closing = (prior == 2) & alive
        self.failed |= closing & (grasped | ~inside)
        self.pushed |= closing & contact
        closed = closing & ~self.failed & self.pushed & (self.close_q - slide >= MIN_CLOSE_DELTA) & (slide <= CLOSED)
        self.stage[closed] = 3
        return (self.stage == 3) & ~self.failed


def process(env) -> Process:
    return task_state(env, "drawer_process", lambda: Process(env.num_envs, env.device))


def drawer_reachable(layout) -> torch.Tensor:
    position, yaw = layout["drawer"]
    local = position.new_tensor(KEY_POINTS)
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    points = torch.stack((position[:, :1] + c * local[:, 0], position[:, 1:2] + s * local[:, 0],
                          position[:, 2:3] + local[:, 1]), -1)
    return tcp_reachable(points).all(-1)


def randomize(env, ids, generator):
    layout = sample_layout(env, LAYOUT, len(ids), generator, accept=drawer_reachable)
    apply_layout(env, ids, layout)
    fixture = env.scene["drawer"]
    slide = torch.full((len(ids), 1), INITIAL_SLIDE, device=env.device)
    fixture.write_joint_state_to_sim(slide, torch.zeros_like(slide), env_ids=ids)
    process(env).reset(ids, layout["pod"][0][:, 2])


def _pod_in_housing(env):
    """Pod root in the housing frame and the drawer slide."""
    fixture, pod = env.scene["drawer"].data, env.scene["pod"].data
    rotation = matrix_from_quat(fixture.root_link_quat_w)
    local = (rotation.transpose(-1, -2) @ (pod.root_link_pos_w - fixture.root_link_pos_w)[..., None]).squeeze(-1)
    return local, fixture.joint_pos[:, 0]


def success(env):
    local, slide = _pod_in_housing(env)
    inside = ((local[:, 0] - slide).abs() < 0.08) & (local[:, 1].abs() < 0.08) & (local[:, 2] < 0.06)
    found = {name: env.scene[name].data.found.flatten(1).any(1) for name in ("left_pod", "right_pod", "robot_slider")}
    grasped = found["left_pod"] & found["right_pod"]
    ordered = process(env).update(slide=slide, pod_z=env.scene["pod"].data.root_link_pos_w[:, 2], inside=inside,
                                  grasped=grasped, contact=found["robot_slider"])
    pod = env.scene["pod"].data
    slow = at_rest(pod)
    still = env.scene["drawer"].data.joint_vel[:, 0].abs() <= 0.01
    released = ~robot_touches(env, "pod") & ~robot_touches(env, "drawer")
    return ordered & (slide < CLOSED) & inside & ~grasped & slow & still & released


# Expert


def _housing(ctx):
    return ctx.pose("drawer")


def _world(ctx, local):
    position, rotation = _housing(ctx)
    return position + (rotation @ local[..., None]).squeeze(-1)


def _slide(ctx):
    return ctx.env.scene["drawer"].data.joint_pos[:, 0]


def _yaw(ctx):
    """Fingers across the drawer (along the housing y axis), wrist turned near +90 deg on either side."""
    return fold_yaw(planar_yaw(_housing(ctx)[1]) - math.pi / 2, math.pi) + math.pi / 2


def grasp(ctx):
    position, _ = ctx.pose("pod")
    return position + position.new_tensor((0, 0, GRASP_Z)), _yaw(ctx)


def goal(ctx):
    local = torch.zeros((ctx.num_envs, 3), device=ctx.device)
    local[:, 0] = _slide(ctx) + POD_PLACE_X
    # Let go 6 mm over the floor: the pod creeps up a millimetre or two in the hand, and lower fingertips reach
    # the floor first while the left spring link meets the housing
    local[:, 2] = DRAWER_FLOOR + POD_HALF + 0.006
    return _world(ctx, local)


def push_phases() -> list[Phase]:
    """Fingers closed in front of the drawer, down to the knob's height, along -x of the housing until shut."""

    def enter(ctx, ids):
        ctx.remember("push_q", ids, _slide(ctx))
        ctx.remember("push_high", ids, ctx.position[:, 2])
        ctx.remember("push_r", ids, ctx.rotation)

    def at(x_offset, high):
        def target(ctx):
            local = torch.zeros((ctx.num_envs, 3), device=ctx.device)
            local[:, 0] = x_offset(ctx)
            local[:, 2] = PUSH_Z
            position = _world(ctx, local)
            if high:
                position[:, 2] = ctx.memo["push_high"]
            return position, ctx.memo["push_r"]

        return target

    def front(clearance):
        return lambda ctx: ctx.memo["push_q"] + FRONT + FINGER_HALF + clearance

    shut = at(lambda ctx: torch.full_like(ctx.memo["push_q"], PUSH_TO + FRONT + FINGER_HALF), False)
    return [
        Phase("push_over", at(front(0.03), True), gripper=CLOSE, on_enter=enter, tol=0.01, timeout=8.0),
        Phase("push_down", at(front(0.03), False), gripper=CLOSE, tol=0.004, min_time=0.6, timeout=6.0),
        Phase("push", shut, gripper=CLOSE, arrive=False, done=lambda ctx: _slide(ctx) <= PUSH_TO + 0.004, timeout=8.0),
        # Stay in front of the panel: the near-frictionless slide coasts into its stop and would rebound
        Phase("push_hold", shut, gripper=CLOSE, arrive=False, min_time=1.5, timeout=4.0),
        Phase("push_back", at(lambda ctx: _slide(ctx) + FRONT + FINGER_HALF + 0.04, False), gripper=CLOSE,
              tol=0.008, timeout=5.0),
        rise(0.10, name="leave", gripper=CLOSE),
    ]


def expert(env):
    return Expert(env, [settle(), *pick(grasp), *place_object("pod", goal, hover=0.06, retreat=0.08),
                        *push_phases()])


TASK = Task(
    name="drawer", horizon_s=60.0, instruction="Put the green pod into the open drawer and push the drawer closed",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=("pod", "drawer"),
    sensors=(
        contact_sensor("left_pod", ("robot", D.GRIPPER_PREFIX + "left_follower"), ("pod", "pod")),
        contact_sensor("right_pod", ("robot", D.GRIPPER_PREFIX + "right_follower"), ("pod", "pod")),
        contact_sensor("robot_slider", ("robot", D.ROOT_BODY), ("drawer", "drawer")),
    ),
)
