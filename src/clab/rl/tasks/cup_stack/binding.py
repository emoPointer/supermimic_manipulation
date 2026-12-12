"""Capture three free cups and measure the current native pick and place.

Use TASK_BINDING.capture(env, hold).state() at 20 Hz. SI, iiwa_link_0, wxyz.
All poses are dynamic. Context stores physical parameters in CUPS order.
"""

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.env.task import at_rest, contact_sensor, robot_touches
from clab.expert import top_down
from clab.rl.capture import PlantCapture, collider_names, context_layout
from clab.rl.kuka_mdp import matrix_to_six
from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.task_binding import TaskBinding
from clab.rl.task_geometry import distance_reward, grasp_angle
from clab.rl.tasks.cup_stack import geometry as geo
from clab.rl.tasks.cup_stack.mdp import CupStackMDP
from clab.tasks.cup_stack import task

CONTACT_CAPACITY = (128, 448)


class CupCapture(PlantCapture):
    layout = CupStackMDP.state
    fixture_name = None
    moving_body = "large/large"
    extra_bodies = ("middle/middle", "small/small")
    task_geoms = collider_names("cup_stack", [(name, name) for name in task.CUPS])
    context_widths = context_layout(task_geoms, fixture=False, objects=len(task.CUPS))

    def __init__(self, env, success):
        super().__init__(env, success)
        m = env.sim.mj_model
        self.joints = {}
        for name in task.CUPS:
            joint = m.body_jntadr[m.body(f"{name}/{name}").id]
            self.joints[name] = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])

    def _object_fields(self, q, v):
        fields = {}
        for name, (i, j) in self.joints.items():
            rotation = matrix_from_quat(q[:, i + 3 : i + 7])
            angular = (rotation @ v[:, j + 3 : j + 6, None]).squeeze(-1)
            fields[f"{name}_position"] = q[:, i : i + 3]
            fields[f"{name}_rotation"] = matrix_to_six(rotation)
            fields[f"{name}_velocity"] = torch.cat((v[:, j : j + 3], angular), -1)
        return fields


class CupMeasurements(FreeObjectMeasurements):
    entities = ("middle", "large")
    noise = FreeObjectMeasurements.noise + FreeObjectMeasurements.pose_noise * 3

    @classmethod
    def sensors(cls):
        return tuple(
            contact_sensor(f"{side}_{cup}", ("robot", f"gripper_{side}_pad"), (cup, cup))
            for cup in ("middle", "small")
            for side in ("left", "right")
        )

    def observation(self, env):
        small = env.scene["small"].data
        extra = geo.small_frame(
            small.root_link_pos_w,
            matrix_from_quat(small.root_link_quat_w),
            *self.actor_poses(env),
            *self.measured_tcp(env),
        )
        return torch.cat((super().observation(env), extra), -1)

    def manipulation(self, env):
        if self.step == env.common_step_counter:
            return self.dense
        tcp, wrist = self.measured_tcp(env)
        large, middle, small = (env.scene[name].data for name in task.CUPS)
        first = task._nested(env, "middle", "large")
        second = first & at_rest(middle) & at_rest(large) & ~robot_touches(env, "middle")
        cup = torch.where(second[:, None], small.root_link_pos_w, middle.root_link_pos_w)
        receiver = torch.where(second[:, None], middle.root_link_pos_w, large.root_link_pos_w)
        height = torch.where(second, task.HEIGHT["small"], task.HEIGHT["middle"])
        grasp = geo.grasp(cup, height)
        angle = grasp_angle(wrist, top_down(torch.zeros_like(height)), axial=True)
        goal_z = geo.release_z(cup, receiver, large.root_link_pos_w, tcp)
        goal = torch.cat((receiver[:, :2], goal_z[:, None]), -1)

        def held(name):
            return env.scene[f"left_{name}"].data.found.flatten(1).any(1) & env.scene[
                f"right_{name}"
            ].data.found.flatten(1).any(1)

        grasped = torch.where(second, held("small"), held("middle"))
        placed = torch.where(second, task._nested(env, "small", "middle"), first)
        band = CupStackMDP.held_band
        opened = self.opening(env) >= torch.where(second, band["small"][1], band["middle"][1])
        reach = distance_reward((tcp - grasp).norm(dim=-1) + 0.05 * angle)
        carry = distance_reward((cup - goal).norm(dim=-1))
        self.dense = reach * (opened | grasped) * ~placed, carry * (grasped | placed)
        self.step = env.common_step_counter
        return self.dense


TASK_BINDING = TaskBinding(CupStackMDP, CupCapture.context_widths, CupCapture, CupMeasurements)
