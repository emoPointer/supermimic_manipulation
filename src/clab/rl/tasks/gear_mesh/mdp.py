"""Predict the loose gear and bearing, and guide a held gear into mesh.

Use GearMeshMDP(gripper, fields).reward(s, a, s1, c) for imagination only.
Positions use iiwa_link_0 in metres, hinge angles radians and velocities per second.
"""

import torch

from clab.cell.control import POLICY_DT
from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.kuka_mdp import (
    _ANALYTIC_FIELDS,
    _BOOKKEEPING,
    _CONTROLLER_FIELDS,
    _OBJECT_FIELDS,
    _ROBOT_FIELDS,
    Fields,
)
from clab.rl.task_geometry import distance_reward
from clab.rl.tasks.gear_mesh import geometry as geo
from clab.tasks.gear_mesh.task import TASK

_HORIZON = round(TASK.horizon_s / POLICY_DT)
_PREDICTED = _ROBOT_FIELDS + _OBJECT_FIELDS + (("gear_q", 1), ("gear_dq", 1)) + _CONTROLLER_FIELDS


class GearMeshMDP(FreeObjectMDP):
    task = "gear_mesh"
    frame_dim = 54
    obs_dim = 5 * frame_dim
    state = Fields(_PREDICTED + _ANALYTIC_FIELDS + _BOOKKEEPING)
    delta = Fields((name, 3 if name == "object_rotation" else width) for name, width in _PREDICTED)
    state_dim = state.size
    delta_dim = delta.size
    strict_margins = ("released",)
    gate_widths = {"meshed": 0.02, "linear_slow": 0.01, "angular_slow": 0.1}
    early_release_penalty = 0.5
    hold_cost = 0.2
    placed_weight = 0.5
    # 30 mm boss with 2 mm allowance for compression and enclosing boxes.
    held_band = (0.028, 0.032)

    def __init__(self, gripper, context_fields, *, max_steps=_HORIZON, **settings):
        super().__init__(gripper, context_fields, max_steps=max_steps, **settings)
        self.error_floor[self.delta.slices["gear_q"]] = 1e-3

    def _observe_at_tcp(self, s, c, tcp):
        frame = super()._observe_at_tcp(s, c, tcp)
        hinge = geo.hinge_features(self.state.get(s, "gear_q"), self.state.get(s, "gear_dq"))
        return torch.cat((frame, hinge), -1)

    def _pose(self, s, c):
        return (*self._actor_poses(s, c), self.state.get(s, "gear_q")[:, 0])

    @staticmethod
    def _grasp_target(pose):
        return geo.grasp_pose(pose[0], pose[3])

    def _grasp_from_hand(self, pose, hand):
        opening = self.gripper.opening(hand)
        material, between = geo.boss_grasp(self._pads(hand), *pose[:2])
        return material * self._closed_on_object(opening, self.held_band[1]), opening, between

    @staticmethod
    def _placement(offset, miss, phase):
        return dict(
            seated=0.006 - offset[:, 2].abs(),
            around=0.004 - miss,
            meshed=0.08 - phase.abs(),
        )

    def candidate_margins(self, s, c):
        pose = self._pose(s, c)
        velocity = self.state.get(s, "object_velocity")
        gap = geo.release_gap(self._hand(s), *pose[:2], self.gripper.pad_box_indices[0])
        return {
            **self._placement(*geo.assembly_errors(*pose)),
            "linear_slow": self.rest_linear - velocity[:, :3].norm(dim=-1),
            "angular_slow": self.rest_angular - velocity[:, 3:].norm(dim=-1),
            "released": gap,
        }

    def _placed(self, errors):
        return (torch.stack(tuple(self._placement(*errors).values()), -1) >= 0).all(-1).float()

    def _command_cost_before(self, s, a, c):
        with torch.no_grad():
            pose = self._pose(s, c)
            (tcp, _), hand = self._tcp_and_hand(s)
            held, _, _ = self._grasp_from_hand(pose, hand)
            placed = self._placed(geo.assembly_errors(*pose))
            distance = (tcp - self._grasp_target(pose)[0]).norm(dim=-1)
        return self._gripper_command_cost(a, held, placed, distance)

    def _task_reward(self, s, a, s1, c):
        pose = self._pose(s1, c)
        errors = geo.assembly_errors(*pose)
        placed = self._placed(errors)
        (tcp, tcp_R), hand = self._tcp_and_hand(s1)
        grasp, grasp_R = self._grasp_target(pose)
        held, opening, between = self._grasp_from_hand(pose, hand)
        opened = self._gate(opening - self.held_band[1], 0.002)
        closing = ((tcp - grasp).norm(dim=-1) < 0.025) & (between > 0.5)
        reach = self._approach_reaching(
            tcp, tcp_R, grasp, grasp_R, opened, held, placed, closing=closing
        )
        distance, alignment = geo.guidance(errors[0], pose[1], errors[2])
        carried = placed + (1 - placed) * held
        transport = carried * (distance_reward(distance) + alignment)
        release = self._release_progress(opening, placed)
        return POLICY_DT * (
            0.2 * (reach + transport + release)
            + self.placed_weight * placed
            - self._command_cost_before(s, a, c)
        )
