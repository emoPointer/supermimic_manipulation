"""Bind the sorter scene to measured rewards, actor frames and replay.

Use TASK_BINDING.measurements(env).observation(env) at 20 Hz. SI, iiwa_link_0,
wxyz. Real grasps use pad sensors and the native task owns success.
"""

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.control.actions import arm_term
from clab.env.task import contact_sensor
from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.task_binding import TaskBinding
from clab.rl.task_geometry import distance_reward, grasp_angle
from clab.rl.tasks.shape_sorter import geometry as geo
from clab.rl.tasks.shape_sorter.capture import ShapeSorterCapture
from clab.rl.tasks.shape_sorter.mdp import ShapeSorterMDP
from clab.tasks.shape_sorter import task


class ShapeSorterMeasurements(FreeObjectMeasurements):
    entities = ("circle", "base")
    noise = (0.0,) * 7 + (0.001,) * 8 + FreeObjectMeasurements.pose_noise * 10

    @classmethod
    def sensors(cls):
        return tuple(
            contact_sensor(f"{side}_{name}", ("robot", f"gripper_{side}_pad"), (name, name))
            for name in task.SHAPES
            for side in ("left", "right")
        )

    def actor_poses(self, env):
        blocks = [env.scene[name].data for name in task.SHAPES]
        base = env.scene["base"].data
        return (
            torch.stack([b.root_link_pos_w for b in blocks], 1),
            matrix_from_quat(torch.stack([b.root_link_quat_w for b in blocks], 1)),
            base.root_link_pos_w,
            matrix_from_quat(base.root_link_quat_w),
        )

    def observation(self, env):
        arm = arm_term(env)
        return geo.frame(
            *self.actor_poses(env),
            arm.raw_action,
            arm.joint_state()[0],
            env.sim.data.ten_length[:, self.tendon, None],
            *self.measured_tcp(env),
        )

    def manipulation(self, env):
        if self.step != env.common_step_counter:
            tcp, wrist = self.measured_tcp(env)
            poses = self.actor_poses(env)
            held = torch.stack(
                [
                    env.scene[f"left_{name}"].data.found.flatten(1).any(1)
                    & env.scene[f"right_{name}"].data.found.flatten(1).any(1)
                    for name in task.SHAPES
                ],
                1,
            )
            offset, _, _ = geo.errors(*poses)
            depth = offset[..., 2]
            landed = (
                (depth <= task.DEPTH_TOL)
                & (depth > -0.001)
                & (offset[..., :2].norm(dim=-1) < task.CLEARANCE + 0.002)
            )
            active = geo.active(poses[0], tcp, held, landed)
            points, targets = geo.grasps(*poses[:2], wrist)
            distance = (points - tcp[:, None]).norm(dim=-1)
            angle = grasp_angle(wrist[:, None], targets)
            opened = self.opening(env)[:, None] >= tcp.new_tensor(ShapeSorterMDP.held_band)[:, 1]
            reach = distance_reward(distance + 0.05 * angle) * active * (opened | held)
            carry = distance_reward(offset.norm(dim=-1)) * (landed | (held & active))
            self.dense = reach.sum(1), carry.sum(1)
            self.step = env.common_step_counter
        return self.dense


TASK_BINDING = TaskBinding(
    ShapeSorterMDP, ShapeSorterCapture.context_widths, ShapeSorterCapture, ShapeSorterMeasurements
)
CONTACT_CAPACITY = (384, 1536)
