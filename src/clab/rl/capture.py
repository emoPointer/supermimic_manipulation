"""Pack task plant state, controller memory and episode context for KUKA replay.

A task binds its fixture, moving body and collider names to PlantCapture for
a free object or HingeCapture for a passive joint. Use the runner's
`KukaAdapter(env).read()` for a snapshot. Poses and twists use iiwa_link_0,
SI units, and wxyz quaternions. Collider friction follows native asset order.
"""

from importlib.resources import files

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.cell import names
from clab.env.parts import load_parts
from clab.rl.control import TrainImpAction
from clab.rl.kinematics import GripperKinematics, IiwaKinematics
from clab.rl.kuka_mdp import HINGE_STATE, STATE, Fields, matrix_to_six


def collider_names(task_name, entity_parts):
    """Native collider names in the specified (scene entity, asset part) order."""
    parts = load_parts(files(f"clab.tasks.{task_name}") / "assets")
    return tuple(
        f"{entity}/{part}_collision_{i}"
        for entity, part in entity_parts
        for i in range(len(parts[part]["colliders"]))
    )


def context_layout(task_geoms, *, hinge=False, fixture=True, objects=1):
    """Body order is moving objects then iiwa links 1..7; geom order is hand, task, table."""
    count = objects + 7
    widths = (("fixture_position", 3), ("fixture_rotation", 6)) if fixture else ()
    widths += (
        ("body_mass", count),
        ("body_inertia", 3 * count),
        ("body_ipos", 3 * count),
        ("geom_friction", 3 * (12 + len(task_geoms) + 1)),
        ("arm_damping", 7),
        ("arm_armature", 7),
        ("arm_frictionloss", 7),
        ("gripper_damping", 8),
        ("gripper_gain", 1),
        ("payload", 1),
        ("cabinet_D", 7),
    )
    if hinge:
        widths += (("hinge_damping", 1), ("hinge_armature", 1), ("hinge_frictionloss", 1))
    return widths


class PlantCapture:
    """Resolve model addresses once, then pack batched device tensors at the policy boundary."""

    layout = STATE
    fixture_name: str | None
    moving_body: str
    extra_bodies = ()
    task_geoms: tuple[str, ...]
    context_widths: tuple[tuple[str, int], ...]

    def __init__(self, env, success):
        self.env = env
        model = env.sim.mj_model
        self.arm = env.action_manager.get_term("arm")
        self.gripper = GripperKinematics(model)
        self.success = success
        self.replay_hold = success
        self.fixture = env.scene[self.fixture_name] if self.fixture_name else None
        self.context_fields = Fields(self.context_widths)
        self.body_names = (
            self.moving_body, *self.extra_bodies, *(f"robot/{name}" for name in names.LINK_BODIES[1:])
        )
        surfaces = (*self.task_geoms, "fixtures/table_top")

        def index(values):
            return torch.as_tensor(values, dtype=torch.long, device=env.device)

        self.body_ids = index([model.body(n).id for n in self.body_names])
        self.geom_ids = index((*self.gripper.geom_ids, *(model.geom(n).id for n in surfaces)))
        arm_joints = [model.joint(f"robot/{name}").id for name in names.ARM_JOINTS]
        self.arm_q = index(model.jnt_qposadr[arm_joints])
        self.arm_v = index(model.jnt_dofadr[arm_joints])
        self.gripper_q = index(model.jnt_qposadr[list(self.gripper.joint_ids)])
        self.gripper_v = index(model.jnt_dofadr[list(self.gripper.joint_ids)])
        obj_joint = model.body_jntadr[model.body(self.moving_body).id]
        self.object_q = int(model.jnt_qposadr[obj_joint])
        self.object_v = int(model.jnt_dofadr[obj_joint])
        self.payload_body = model.body("robot/" + names.GRIPPER_BASE).id
        self.nominal_tool_mass = float(model.body_mass[self.payload_body])
        self.grip_actuator = model.actuator("robot/" + names.GRIPPER_ACTUATOR).id

    def _object_fields(self, q, v):
        o, u = self.object_q, self.object_v
        # qpos/qvel are current before autoreset. The free joint stores its
        # linear velocity in world axes and angular velocity in local axes.
        rotation = matrix_from_quat(q[:, o + 3 : o + 7])
        angular = (rotation @ v[:, u + 3 : u + 6].unsqueeze(-1)).squeeze(-1)
        return dict(
            object_position=q[:, o : o + 3],
            object_rotation=matrix_to_six(rotation),
            object_velocity=torch.cat((v[:, u : u + 3], angular), -1),
        )

    def state(self):
        env, arm = self.env, self.arm
        q, v = env.sim.data.qpos, env.sim.data.qvel
        ctrl = arm.controller
        return self.layout.pack(
            dict(
                arm_q=q[:, self.arm_q],
                arm_dq=v[:, self.arm_v],
                gripper_q=q[:, self.gripper_q],
                gripper_dq=v[:, self.gripper_v],
                **self._object_fields(q, v),
                q_des=ctrl.q_des.float(),
                qdot_des=ctrl.qdot_des.float(),
                command_velocity=ctrl.command_velocity.float(),
                setpoint_position=ctrl.setpoint_position.float(),
                setpoint_rotation=matrix_to_six(ctrl.setpoint_rotation.float()),
                setpoint_velocity=ctrl.setpoint_velocity.float(),
                gripper_target=arm._gripper_target,
                previous_action=arm.raw_action,
                clock=env.episode_length_buf.float()[:, None],
                success_count=self.replay_hold.counter.float()[:, None],
            )
        )

    def completed_state(self):
        return self.state()

    def _joint_context(self, physical):
        return {}

    def context(self):
        physical = self.env.sim.model
        poses = {}
        if self.fixture is not None:
            fixture = self.fixture.data
            poses = dict(
                fixture_position=fixture.root_link_pos_w,
                fixture_rotation=matrix_to_six(matrix_from_quat(fixture.root_link_quat_w)),
            )
        b, g, j = self.body_ids, self.geom_ids, self.arm_v
        return self.context_fields.pack(
            dict(
                **poses,
                body_mass=physical.body_mass[:, b],
                body_inertia=physical.body_inertia[:, b].flatten(1),
                body_ipos=physical.body_ipos[:, b].flatten(1),
                geom_friction=physical.geom_friction[:, g].flatten(1),
                arm_damping=physical.dof_damping[:, j],
                arm_armature=physical.dof_armature[:, j],
                arm_frictionloss=physical.dof_frictionloss[:, j],
                gripper_damping=physical.dof_damping[:, self.gripper_v],
                gripper_gain=physical.actuator_gainprm[:, self.grip_actuator, :1],
                payload=physical.body_mass[:, self.payload_body, None] - self.nominal_tool_mass,
                cabinet_D=self.arm.cabinet.D.float(),
                **self._joint_context(physical),
            )
        )


class HingeCapture(PlantCapture):
    """One unwrapped passive joint and its own consecutive imagined-clearance streak."""

    layout = HINGE_STATE

    def _object_fields(self, q, v):
        return dict(
            hinge_q=q[:, self.object_q : self.object_q + 1],
            hinge_dq=v[:, self.object_v : self.object_v + 1],
        )

    def _joint_context(self, physical):
        joint = slice(self.object_v, self.object_v + 1)
        return dict(
            hinge_damping=physical.dof_damping[:, joint],
            hinge_armature=physical.dof_armature[:, joint],
            hinge_frictionloss=physical.dof_frictionloss[:, joint],
        )

    def completed_state(self):
        state, context = self.state(), self.context()
        if isinstance(self.arm, TrainImpAction) and self.arm.controller.dtype == torch.float32:
            frames = self.arm.policy_geometry()[0]
            hand = self.gripper.from_flange(
                *IiwaKinematics.flange_from_frames(frames), self.layout.get(state, "gripper_q")
            )
            candidate = self.mdp.candidate_from_hand(state, context, hand)
        else:
            candidate = self.mdp._candidate(state, context)
        counter = self.replay_hold.counter
        counter.copy_(torch.where(candidate > 0.5, counter + 1, 0))
        self.layout.get(state, "success_count").copy_(counter[:, None])
        return state
