"""Measured pod/housing actor poses, slide, active process state and staged rewards.

DrawerMeasurements(env).observation(env) reads one clean frame in iiwa_link_0
(metres, radians, seconds). Only the termination term may advance native success.
"""

import torch

from clab.env.make import success_steps
from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.task_geometry import grasp_angle
from clab.rl.tasks.drawer.geometry import (
    PROCESS_FIELDS,
    PROCESS_OBS_DIM,
    clip_action_history,
    drawer_goal,
    drawer_grasp_pose,
    panel_target,
    process_observation,
    stage_progress,
)
from clab.tasks.drawer.task import process


class DrawerMeasurements(FreeObjectMeasurements):
    entities = ("pod", "drawer")
    noise = FreeObjectMeasurements.noise + (0.001, 0.001) + (0.0,) * PROCESS_OBS_DIM

    @classmethod
    def sensors(cls):
        # The vendored task already supplies both finger/pod contacts and slider contact.
        return ()

    def physical_frame(self, env):
        frame = super().observation(env)
        drawer = env.scene["drawer"].data
        return torch.cat(
            (
                frame[:, :9],
                clip_action_history(frame[:, 9:16]),
                frame[:, 16:],
                drawer.joint_pos[:, :1],
                drawer.joint_vel[:, :1],
            ),
            -1,
        )

    def process_observation(self, env):
        proc = process(env)
        # mjlab infers actor dimensions before it constructs the termination manager.
        if hasattr(env, "termination_manager"):
            hold = env.termination_manager.get_term_cfg("success").func
            count, steps = hold.counter, hold.required_steps
        else:
            count, steps = torch.zeros_like(proc.grasp_count), success_steps()
        return process_observation({k: getattr(proc, k) for k in PROCESS_FIELDS}, count, steps)

    def observation(self, env):
        return torch.cat((self.physical_frame(env), self.process_observation(env)), -1)

    def manipulation(self, env):
        if self.step != env.common_step_counter:
            pod, _, fixture, fixture_R = self.actor_poses(env)
            slide = env.scene["drawer"].data.joint_pos[:, 0]
            tcp, tcp_R = self.measured_tcp(env)
            proc = process(env)
            grasp, grasp_R = drawer_grasp_pose(pod, fixture_R)
            to_pod = (tcp - grasp).norm(dim=-1) + 0.05 * grasp_angle(tcp_R, grasp_R)
            to_panel = (tcp - panel_target(fixture, fixture_R, slide)).norm(dim=-1)
            reach = 1 - (10 * torch.where(proc.stage < 2, to_pod, to_panel)).tanh()
            goal = drawer_goal(fixture, fixture_R, slide)
            progress = stage_progress(proc.stage, pod[:, 2], proc.pod_z0, pod, goal, slide)
            self.dense = reach * ~proc.failed, progress * ~proc.failed
            self.step = env.common_step_counter
        return self.dense
