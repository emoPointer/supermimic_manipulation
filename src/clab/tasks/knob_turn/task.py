"""KnobTurn on the KUKA cell: turn the real knob (cad.py, from its scan) until its red stripe points toward the
robot, and let go.

Objective: the stripe's world direction lies within TOLERANCE of the horizontal direction from the knob axis to the
robot base axis (iiwa_link_0's z axis = J1, the world origin), which is visible in every frame whatever the base's
random yaw (a goal angle in the base's own frame would not be observable to a camera).
Initial stripe angle: uniform over the full circle apart from a +-EXCLUDE band around the goal, so the shortest turn
is 30 to 180 deg either way. The expert turns by the shortest signed rotation, its wrist pre-wound by half of it.

Owns the task's entities, reset layout, success rule and scripted expert, exported as `TASK`. The part geometry is
cad.py's, read here from assets/parts.json; shared helpers are clab.env and clab.expert. Base frame iiwa_link_0,
metres, radians, seconds.

    from clab.tasks import load_task; task = load_task("knob_turn")
    clab expert knob_turn --controller imp --out ROLLOUTS
"""

import math
from pathlib import Path

import mujoco
import torch
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from clab.env.parts import add_part, load_parts, set_inertial
from clab.env.placement import Placement, apply_layout, sample_layout
from clab.env.task import Task, robot_touches
from clab.expert import Expert, open_gripper, pick, planar_yaw, rise, settle, turn_about_z

ASSETS = Path(__file__).resolve().parent / "assets"
PARTS = load_parts(ASSETS)
HINGE_Z = PARTS["knob"]["hinge_z"]  # knob underside over the table top: 53.3 mm base, 6.8 mm collar
KNOB_HEIGHT = PARTS["knob"]["height"]  # 29.6 mm, the lowest 4.3 mm the flared skirt
GRASP_DEPTH = 0.018  # TCP (closed fingertips) under the knob top: pads on the upper 18 mm, tips 7 mm over the skirt
TOLERANCE = math.radians(10.0)
EXCLUDE = math.radians(30.0)  # initial stripe at least this far from the goal (shortest turn 30 to 180 deg)
STILL = 0.1  # [rad/s]
# PLACEHOLDERS: the real unit's drag is not measured
FRICTIONLOSS = 0.02  # [Nm]
DAMPING = 0.002  # [Nm s/rad]
ARMATURE = 1e-5  # [kg m^2] keeps the light knob well conditioned
LAYOUT = (Placement("knob", z=0.0),)


def _spec():
    spec = mujoco.MjSpec()
    base = spec.worldbody.add_body(name="knob_base", mocap=True)
    add_part(spec, base, PARTS["base"], name="base")
    knob = base.add_body(name="knob", pos=(0, 0, HINGE_Z))
    knob.add_joint(name="knob_hinge", type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0, 0, 1), damping=DAMPING,
                   frictionloss=FRICTIONLOSS, armature=ARMATURE)
    add_part(spec, knob, PARTS["knob"], name="knob")
    add_part(spec, knob, PARTS["stripe"], name="stripe")
    set_inertial(knob, PARTS["knob"], PARTS["knob"]["mass"] + PARTS["stripe"]["mass"])
    return spec


def entities():
    return {"knob": EntityCfg(spec_fn=_spec, articulation=EntityArticulationInfoCfg(actuators=()))}


def _wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def knob_angle(env) -> torch.Tensor:
    """Stripe angle from the base's x axis, counter-clockwise seen from above, wrapped to (-pi, pi]."""
    return _wrap(env.scene["knob"].data.joint_pos[:, 0])


def _base(env):
    """Knob base position (N, 3) and yaw (N,) in the world."""
    data = env.scene["knob"].data
    q = data.root_link_quat_w  # wxyz, a pure yaw for the mocap base
    return data.root_link_pos_w, 2 * torch.atan2(q[:, 3], q[:, 0])


def world_angle(env) -> torch.Tensor:
    """Stripe direction in the world, counter-clockwise from world +x, wrapped."""
    return _wrap(_base(env)[1] + knob_angle(env))


def goal_angle(env) -> torch.Tensor:
    """World direction from the knob axis to the robot base axis (J1, the world origin), in the table plane."""
    position, _ = _base(env)
    return torch.atan2(-position[:, 1], -position[:, 0])


def error(env) -> torch.Tensor:
    """Signed rotation (N,) [rad] from the stripe to the goal, (-pi, pi]: counter-clockwise positive."""
    return _wrap(goal_angle(env) - world_angle(env))


def randomize(env, ids, generator):
    layout = sample_layout(env, LAYOUT, len(ids), generator)
    apply_layout(env, ids, layout)
    position, yaw = layout["knob"]
    offset = EXCLUDE + (2 * math.pi - 2 * EXCLUDE) * torch.rand(len(ids), generator=generator, device=env.device)
    goal = torch.atan2(-position[:, 1], -position[:, 0])
    angle = _wrap(goal + offset - yaw)[:, None]  # stripe offset from the goal uniform in [30, 330] deg
    env.scene["knob"].write_joint_state_to_sim(angle, torch.zeros_like(angle), env_ids=ids)


def success_terms(env):
    knob = env.scene["knob"].data
    return {"on_mark": error(env).abs() <= TOLERANCE, "still": knob.joint_vel[:, 0].abs() <= STILL,
            "released": ~robot_touches(env, "knob")}


def success(env):
    terms = success_terms(env)
    return terms["on_mark"] & terms["still"] & terms["released"]


def episode_info(env) -> dict:
    """Per-world reset facts for the episode record [deg]."""
    return {"knob_world_start_deg": torch.rad2deg(world_angle(env)), "knob_goal_deg": torch.rad2deg(goal_angle(env)),
            "knob_required_turn_deg": torch.rad2deg(error(env)), "knob_base_yaw_deg": torch.rad2deg(_base(env)[1])}


def grasp(ctx):
    """On the knob axis, wrist pre-wound by minus half the shortest turn: the twist runs from -delta/2 to +delta/2 of
    the home wrist yaw, so J7 stays central (the knob is round, any grasp yaw holds it)."""
    position, _ = ctx.pose("knob", "knob")
    return position + position.new_tensor((0, 0, KNOB_HEIGHT - GRASP_DEPTH)), -error(ctx.env) / 2


def _turn(ctx):
    """The turn planned at the grasp (-2 x its yaw), corrected by any slip since, without flipping its direction near
    180 deg."""
    yaw = _wrap(planar_yaw(ctx.memo["pick_goal_r"]) - math.pi)  # top_down(yaw)'s x axis is world -x rotated by yaw
    planned = -2 * yaw
    return planned + _wrap(error(ctx.env) - planned)


def expert(env):
    return Expert(env, [settle(), *pick(grasp)[:-1], turn_about_z(_turn), open_gripper(),
                        rise(0.08, name="retreat")])


# Objective: the stripe toward the robot base axis (J1) +-10 deg, from the knob axis in the table plane; initial
# stripe uniform over the circle except +-30 deg around the goal; 180 deg turns succeed by about 16 s.
# PLACEHOLDERS: knob frictionloss and damping
TASK = Task(
    name="knob_turn", horizon_s=19.0, instruction="Turn the knob so the red mark points toward the robot",
    entities=entities, randomize=randomize, success=success, expert=expert, objects=("knob",),
    success_terms=success_terms, episode_info=episode_info,
)
