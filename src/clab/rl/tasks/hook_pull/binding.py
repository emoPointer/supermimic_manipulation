"""Capture the two free joints and measure one hook-pull actor frame.

Use TASK_BINDING.capture(env, hold).state() at 20 Hz. Poses and velocities
use iiwa_link_0, SI units and wxyz. Native success concerns only the cube.
"""

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.rl.capture import PlantCapture, collider_names, context_layout
from clab.rl.kuka_mdp import matrix_to_six
from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.task_binding import TaskBinding
from clab.rl.task_geometry import distance_reward, grasp_angle
from clab.rl.tasks.hook_pull.geometry import (
    arch_xy,
    cube_frame,
    cube_progress,
    grasp_pose,
    placement,
)
from clab.rl.tasks.hook_pull.mdp import HookPullMDP


class HookPullCapture(PlantCapture):
    layout = HookPullMDP.state
    fixture_name = "arch"
    moving_body = "hook/hook"
    task_geoms = collider_names("hook_pull", (("hook", "hook"), ("cube", "cube"), ("arch", "arch")))
    # EVD2 randomizes both free bodies. The shared block already includes the hook.
    context_widths = context_layout(task_geoms) + (
        ("cube_mass", 1),
        ("cube_inertia", 3),
        ("cube_ipos", 3),
    )

    def __init__(self, env, success):
        super().__init__(env, success)
        model = env.sim.mj_model
        self.cube = model.body("cube/cube").id
        joint = model.body_jntadr[self.cube]
        self.cube_q = int(model.jnt_qposadr[joint])
        self.cube_v = int(model.jnt_dofadr[joint])

    def _object_fields(self, q, v):
        i, j = self.cube_q, self.cube_v
        rotation = matrix_from_quat(q[:, i + 3 : i + 7])
        angular = (rotation @ v[:, j + 3 : j + 6, None]).squeeze(-1)
        return dict(
            **super()._object_fields(q, v),
            cube_position=q[:, i : i + 3],
            cube_rotation=matrix_to_six(rotation),
            cube_velocity=torch.cat((v[:, j : j + 3], angular), -1),
        )

    def _joint_context(self, physical):
        return dict(
            cube_mass=physical.body_mass[:, self.cube, None],
            cube_inertia=physical.body_inertia[:, self.cube],
            cube_ipos=physical.body_ipos[:, self.cube],
        )


class HookPullMeasurements(FreeObjectMeasurements):
    entities = ("hook", "arch")
    grasp_contact = ("hook", "subtree", "hook")
    open_width = HookPullMDP.held_band[1]
    noise = FreeObjectMeasurements.noise + FreeObjectMeasurements.pose_noise * 3

    def observation(self, env):
        cube = env.scene["cube"].data
        return cube_frame(
            super().observation(env),
            self.actor_poses(env),
            self.measured_tcp(env),
            cube.root_link_pos_w,
            matrix_from_quat(cube.root_link_quat_w),
        )

    def targets(self, env, tcp, tcp_rotation):
        hook, rotation, arch, basis = self.actor_poses(env)
        cube = env.scene["cube"].data.root_link_pos_w
        grasp, wrist = grasp_pose(hook, rotation)
        distance = (tcp - grasp).norm(dim=-1) + 0.05 * grasp_angle(tcp_rotation, wrist)
        local = arch_xy(cube, arch, basis)
        placed = (placement(cube, local, 0.005) > 0).all(-1)
        return distance_reward(distance), cube_progress(cube, local), placed


TASK_BINDING = TaskBinding(
    HookPullMDP, HookPullCapture.context_widths, HookPullCapture, HookPullMeasurements
)
CONTACT_CAPACITY = (64, 224)
