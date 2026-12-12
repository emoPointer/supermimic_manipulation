"""Bind the three free cubes, fixed trays and measured pad contacts to replay.

Use TASK_BINDING.capture(env, hold).state() at 20 Hz. Poses and velocities
are in iiwa_link_0 (SI, wxyz). Native sensors own real grasp and success.
"""

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.env.task import contact_sensor
from clab.rl.capture import PlantCapture, collider_names, context_layout
from clab.rl.kuka_mdp import matrix_to_six
from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.task_binding import TaskBinding
from clab.rl.task_geometry import distance_reward, grasp_angle
from clab.rl.tasks.color_sort import geometry as geo
from clab.rl.tasks.color_sort.mdp import EXTRA, ColorSortMDP
from clab.tasks.color_sort import task

_ENTITIES = (*task.TASK.objects, *(f"tray_{c}" for c in task.COLORS))


class ColorSortCapture(PlantCapture):
    layout = ColorSortMDP.state
    fixture_name = "tray_red"
    moving_body = "cube_red/cube_red"
    task_geoms = collider_names("color_sort", ((name, name) for name in _ENTITIES))
    context_widths = context_layout(task_geoms) + tuple(
        field
        for color in EXTRA
        for field in (
            (f"tray_{color}_position", 3),
            (f"tray_{color}_rotation", 6),
            (f"cube_{color}_mass", 1),
            (f"cube_{color}_inertia", 3),
            (f"cube_{color}_ipos", 3),
        )
    )

    def __init__(self, env, success):
        super().__init__(env, success)
        model = env.sim.mj_model
        self.cubes = {}
        for color in EXTRA:
            body = model.body(f"cube_{color}/cube_{color}").id
            joint = model.body_jntadr[body]
            self.cubes[color] = (body, int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint]))

    def _object_fields(self, q, v):
        fields = super()._object_fields(q, v)
        for color, (_, i, j) in self.cubes.items():
            rotation = matrix_from_quat(q[:, i + 3 : i + 7])
            angular = (rotation @ v[:, j + 3 : j + 6, None]).squeeze(-1)
            fields[f"cube_{color}_position"] = q[:, i : i + 3]
            fields[f"cube_{color}_rotation"] = matrix_to_six(rotation)
            fields[f"cube_{color}_velocity"] = torch.cat((v[:, j : j + 3], angular), -1)
        return fields

    def _joint_context(self, physical):
        fields = {}
        for color, (body, _, _) in self.cubes.items():
            tray = self.env.scene[f"tray_{color}"].data
            fields[f"tray_{color}_position"] = tray.root_link_pos_w
            fields[f"tray_{color}_rotation"] = matrix_to_six(
                matrix_from_quat(tray.root_link_quat_w)
            )
            fields[f"cube_{color}_mass"] = physical.body_mass[:, body, None]
            fields[f"cube_{color}_inertia"] = physical.body_inertia[:, body]
            fields[f"cube_{color}_ipos"] = physical.body_ipos[:, body]
        return fields


def _pair(env, color):
    cube = env.scene[f"cube_{color}"].data
    tray = env.scene[f"tray_{color}"].data
    return (
        cube.root_link_pos_w,
        matrix_from_quat(cube.root_link_quat_w),
        tray.root_link_pos_w,
        matrix_from_quat(tray.root_link_quat_w),
    )


class ColorSortMeasurements(FreeObjectMeasurements):
    entities = ("cube_red", "tray_red")
    noise = FreeObjectMeasurements.noise + FreeObjectMeasurements.pose_noise * 6

    @classmethod
    def sensors(cls):
        return tuple(
            contact_sensor(f"{side}_{name}", ("robot", f"gripper_{side}_pad"), (name, name))
            for name in task.TASK.objects
            for side in ("left", "right")
        )

    def observation(self, env):
        tcp = self.measured_tcp(env)
        return torch.cat(
            [
                super().observation(env),
                *(geo.pair_frame(_pair(env, color), tcp) for color in EXTRA),
            ],
            -1,
        )

    def manipulation(self, env):
        if self.step != env.common_step_counter:
            tcp, wrist = self.measured_tcp(env)
            pairs = [_pair(env, color) for color in task.COLORS]
            held = torch.stack(
                [
                    env.scene[f"left_{name}"].data.found.flatten(1).any(1)
                    & env.scene[f"right_{name}"].data.found.flatten(1).any(1)
                    for name in task.TASK.objects
                ],
                1,
            )
            error = torch.stack([geo.offset(pair) for pair in pairs], 1)
            landed = geo.placed(error).bool()
            active = geo.active(pairs, tcp, held, landed)
            reaches = []
            for pair in pairs:
                grasp, target = geo.grasp_pose(*pair[:2])
                reaches.append(
                    distance_reward((tcp - grasp).norm(dim=-1) + 0.05 * grasp_angle(wrist, target))
                )
            opened = self.opening(env) >= ColorSortMDP.held_band[1]
            reach = torch.stack(reaches, 1) * active * (opened[:, None] | held)
            carry = distance_reward(error.norm(dim=-1)) * (landed | (held & active))
            self.dense = reach.sum(1), carry.sum(1)
            self.step = env.common_step_counter
        return self.dense


TASK_BINDING = TaskBinding(
    ColorSortMDP, ColorSortCapture.context_widths, ColorSortCapture, ColorSortMeasurements
)
CONTACT_CAPACITY = (56, 208)
