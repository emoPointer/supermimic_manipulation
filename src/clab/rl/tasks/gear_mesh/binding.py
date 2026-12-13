"""Bind GearMesh measurements and replay to the native KUKA scene.

Use TASK_BINDING.capture(env, hold) at a policy boundary. The collector owns
phase snapshots and holds. Poses are in iiwa_link_0, SI units, wxyz.
"""

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.cell.workspace import TABLE_Z
from clab.rl.capture import PlantCapture, collider_names, context_layout
from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.reset_categories import Category
from clab.rl.task_binding import TaskBinding
from clab.rl.task_geometry import distance_reward, grasp_angle
from clab.rl.tasks.gear_mesh import geometry as geo
from clab.rl.tasks.gear_mesh.mdp import GearMeshMDP
from clab.tasks.gear_mesh import task


class GearMeshCapture(PlantCapture):
    layout = GearMeshMDP.state
    fixture_name = "gear_base"
    moving_body = "gear/gear"
    task_geoms = collider_names(
        "gear_mesh", (("gear", "gear"), ("gear_base", "base"), ("gear_base", "fixed_gear"))
    )
    context_widths = context_layout(task_geoms, hinge=True) + (
        ("fixed_mass", 1),
        ("fixed_inertia", 3),
        ("fixed_ipos", 3),
    )

    def __init__(self, env, success):
        super().__init__(env, success)
        model = env.sim.mj_model
        hinge = model.joint("gear_base/gear_hinge")
        self.gear_q = int(hinge.qposadr[0])
        self.gear_v = int(hinge.dofadr[0])
        self.fixed = model.body("gear_base/fixed_gear").id

    def _object_fields(self, q, v):
        return {
            **super()._object_fields(q, v),
            "gear_q": q[:, self.gear_q : self.gear_q + 1],
            "gear_dq": v[:, self.gear_v : self.gear_v + 1],
        }

    def _joint_context(self, physical):
        joint = slice(self.gear_v, self.gear_v + 1)
        return dict(
            hinge_damping=physical.dof_damping[:, joint],
            hinge_armature=physical.dof_armature[:, joint],
            hinge_frictionloss=physical.dof_frictionloss[:, joint],
            fixed_mass=physical.body_mass[:, self.fixed : self.fixed + 1],
            fixed_inertia=physical.body_inertia[:, self.fixed],
            fixed_ipos=physical.body_ipos[:, self.fixed],
        )


class GearMeshMeasurements(FreeObjectMeasurements):
    entities = ("gear", "gear_base")
    grasp_contact = ("gear", "subtree", "gear")
    open_width = GearMeshMDP.held_band[1]
    noise = FreeObjectMeasurements.noise + (0.001,) * 3

    def observation(self, env):
        base = env.scene["gear_base"].data
        hinge = geo.hinge_features(base.joint_pos, base.joint_vel)
        return torch.cat((super().observation(env), hinge), -1)

    def targets(self, env, tcp, tcp_rotation):
        poses = self.actor_poses(env)
        grasp, wrist = geo.grasp_pose(poses[0], poses[3])
        distance = (tcp - grasp).norm(dim=-1) + 0.05 * grasp_angle(tcp_rotation, wrist)
        errors = geo.assembly_errors(*poses, env.scene["gear_base"].data.joint_pos[:, 0])
        return (
            distance_reward(distance),
            distance_reward(errors[0].norm(dim=-1)),
            geo.native_placement(*errors),
        )


TASK_BINDING = TaskBinding(
    GearMeshMDP, GearMeshCapture.context_widths, GearMeshCapture, GearMeshMeasurements
)
# Raised from (192, 640) after 1024-world GPU training hit 219 physics overflows by iter 700.
CONTACT_CAPACITY = (320, 1152)

RESET_CATEGORIES = {
    "approach": Category("pick_approach", "approach", alternate_midpoint="pick_descend"),
    "pre_grasp": Category("pick_descend", "pregrasp"),
    "grasped_on_table": Category("close", "grasped"),
    "grasped_in_air": Category("pick_lift", "grasped"),
    "entry": Category("entry", "grasped"),
    "seated": Category("insert", "grasped"),
}


def reset_region_ok(env, category, drift_limit):
    """The shared validator checks the jaws, stops, drift and penetration on every hold."""
    gear = env.scene["gear"].data
    if category.phase in ("entry", "insert"):
        base = env.scene["gear_base"].data
        offset, miss, phase = geo.assembly_errors(
            gear.root_link_pos_w,
            matrix_from_quat(gear.root_link_quat_w),
            base.root_link_pos_w,
            matrix_from_quat(base.root_link_quat_w),
            base.joint_pos[:, 0],
        )
        if category.phase == "insert":
            return geo.native_placement(offset, miss, phase)
        return (
            ((offset[:, 2] - task.ENTRY).abs() < drift_limit)
            & (offset[:, :2].norm(dim=-1) <= task.BORE_TOL)
            & (phase.abs() <= task.MESH_TOL)
        )
    height = gear.root_link_pos_w[:, 2] - TABLE_Z
    if category.phase == "pick_lift":
        return height > drift_limit
    return height.abs() <= drift_limit
