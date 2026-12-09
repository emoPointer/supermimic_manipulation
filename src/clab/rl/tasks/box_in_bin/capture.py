"""Compiled addresses for box-in-bin plant state, controller memory and physics context.

The runner takes snapshots with BoxCapture.state() and BoxCapture.context().
Joint angles are radians, positions are in metres in iiwa_link_0 and inertias
are body-local in kg m². Native success is read from the environment.
"""

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.cell import names
from clab.rl.kinematics import GripperKinematics
from clab.rl.kuka_mdp import STATE, Fields, matrix_to_six

# Within each field, body order is box, arm links 1..7. Friction order is moving
# finger collisions (compiled order), box, bin floor/walls and table top; the
# innermost axis is MuJoCo's sliding/torsional/rolling triple. Both field order
# and geometry order are stable across randomized episodes.
BOX_CONTEXT_FIELDS = (
    ("fixture_position", 3),
    ("fixture_rotation", 6),
    ("body_mass", 8),
    ("body_inertia", 24),
    ("body_ipos", 24),
    ("geom_friction", 57),
    ("arm_damping", 7),
    ("arm_armature", 7),
    ("arm_frictionloss", 7),
    ("gripper_damping", 8),
    ("gripper_gain", 1),
    ("payload", 1),
    ("cabinet_D", 7),
)


class BoxCapture:
    """Resolve compiled plant addresses once. Only per-world tensors enter replay."""

    def __init__(self, env, success):
        self.env = env
        model = env.sim.mj_model
        self.arm = env.action_manager.get_term("arm")
        self.gripper = GripperKinematics(model)
        self.success = success
        self.context_fields = Fields(BOX_CONTEXT_FIELDS)
        self.body_names = ("box/box", *(f"robot/{name}" for name in names.LINK_BODIES[1:]))
        task_geoms = (
            "box/box_collision_0",
            *(f"bin/bin_collision_{i}" for i in range(5)),
            "fixtures/table_top",
        )

        def index(values):
            return torch.as_tensor(values, dtype=torch.long, device=env.device)

        self.body_ids = index([model.body(n).id for n in self.body_names])
        self.geom_ids = index((*self.gripper.geom_ids, *(model.geom(n).id for n in task_geoms)))
        arm_joints = [model.joint(f"robot/{name}").id for name in names.ARM_JOINTS]
        self.arm_q = index(model.jnt_qposadr[arm_joints])
        self.arm_v = index(model.jnt_dofadr[arm_joints])
        self.gripper_q = index(model.jnt_qposadr[list(self.gripper.joint_ids)])
        self.gripper_v = index(model.jnt_dofadr[list(self.gripper.joint_ids)])
        obj_joint = model.body_jntadr[model.body(self.body_names[0]).id]
        self.object_q = int(model.jnt_qposadr[obj_joint])
        self.object_v = int(model.jnt_dofadr[obj_joint])
        self.payload_body = model.body("robot/" + names.GRIPPER_BASE).id
        self.nominal_tool_mass = float(model.body_mass[self.payload_body])
        self.grip_actuator = model.actuator("robot/" + names.GRIPPER_ACTUATOR).id

    def state(self):
        env, arm = self.env, self.arm
        q, v = env.sim.data.qpos, env.sim.data.qvel
        o, u = self.object_q, self.object_v
        # qpos/qvel are current even at the pre-autoreset metric. MuJoCo's free
        # joint linear velocity is in world axes; its angular velocity is local.
        rotation = matrix_from_quat(q[:, o + 3 : o + 7])
        angular = (rotation @ v[:, u + 3 : u + 6].unsqueeze(-1)).squeeze(-1)
        ctrl = arm.controller
        return STATE.pack(
            dict(
                arm_q=q[:, self.arm_q],
                arm_dq=v[:, self.arm_v],
                gripper_q=q[:, self.gripper_q],
                gripper_dq=v[:, self.gripper_v],
                object_position=q[:, o : o + 3],
                object_rotation=matrix_to_six(rotation),
                object_velocity=torch.cat((v[:, u : u + 3], angular), -1),
                q_des=ctrl.q_des.float(),
                qdot_des=ctrl.qdot_des.float(),
                command_velocity=ctrl.command_velocity.float(),
                setpoint_position=ctrl.setpoint_position.float(),
                setpoint_rotation=matrix_to_six(ctrl.setpoint_rotation.float()),
                setpoint_velocity=ctrl.setpoint_velocity.float(),
                gripper_target=arm._gripper_target,
                previous_action=arm.raw_action,
                clock=env.episode_length_buf.float()[:, None],
                success_count=self.success.counter.float()[:, None],
            )
        )

    def context(self):
        env = self.env
        physical = env.sim.model
        fixture = env.scene["bin"].data
        b, g, j = self.body_ids, self.geom_ids, self.arm_v
        return self.context_fields.pack(
            dict(
                fixture_position=fixture.root_link_pos_w,
                fixture_rotation=matrix_to_six(matrix_from_quat(fixture.root_link_quat_w)),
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
            )
        )
