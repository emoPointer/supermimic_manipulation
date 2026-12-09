"""Imagination gates and shaping for an expert that pinches and places a free object.

Use a BananaMDP or ShelfPlaceMDP with the KUKA capture fields. All lengths are
metres in iiwa_link_0, rotations wxyz and angular speeds rad/s. The task supplies
the live expert targets, grasp material, landing region and sensor proxies.
"""

import torch
from kinematics import IiwaKinematics
from kuka_mdp import KukaMDP, six_to_matrix
from mjlab.utils.lab_api.math import quat_from_matrix
from task_geometry import grasp_angle, straight_through_gate


def _distance_score(distance):
    return 1 - 0.5 * (torch.tanh(distance / 0.5) + torch.tanh(distance / 0.05))


class FreeObjectMDP(KukaMDP):
    """Fields, costs and success hold come from KukaMDP; each task owns its geometry."""

    def _pose(self, s, c):
        return (
            self.state.get(s, "object_position"),
            quat_from_matrix(six_to_matrix(self.state.get(s, "object_rotation"))),
            self.context.get(c, "fixture_position"),
            quat_from_matrix(six_to_matrix(self.context.get(c, "fixture_rotation"))),
        )

    def _hand(self, s):
        return self.gripper(self.state.get(s, "arm_q"), self.state.get(s, "gripper_q"))

    def _pads(self, hand):
        ids = list(self.gripper.pad_box_indices)
        return hand.geom_position[:, ids], hand.geom_rotation[:, ids], hand.geom_half_size[ids]

    def candidate_margins(self, s, c):
        """Per-condition signed margins for comparing captured or imagined candidates."""
        pose = self._pose(s, c)
        velocity = self.state.get(s, "object_velocity")
        margins = self._native_margins(pose, velocity)
        margins["linear_slow"] = self.rest_linear - velocity[:, :3].norm(dim=-1)
        margins["angular_slow"] = self.rest_angular - velocity[:, 3:].norm(dim=-1)
        return {**margins, **self.contacts(*pose, self._pads(self._hand(s)))}

    def _candidate(self, s, c):
        margin = self.candidate_margins(s, c)
        result = s.new_ones(s.shape[0])
        for key, value in margin.items():
            hard = value > 0 if key in self.strict_margins else value >= 0
            width = self.gate_widths.get(key, 0.002)
            result = result * straight_through_gate(hard, value, width)
        return result

    def _grasp(self, s, pose):
        hand = self._hand(s)
        opening = self.gripper.opening(hand)
        jaws = self._pads(hand)[0].reshape(-1, 2, 2, 3).mean(dim=2)
        holding = self._between(jaws, pose) * self._band(opening, *self.held_band, 0.002)
        return holding, opening

    def _transport_distance(self, pose, goal, tcp):
        return (pose[0] - goal).norm(dim=-1)

    def _release_progress(self, opening, placed):
        """Forward progress begins beyond the held band; its gradient starts at a loaded grasp."""
        low, high = self.held_band
        # Two millimetres of additional opening gives one millimetre of travel per jaw.
        end = high + 0.002
        progress = ((opening - high) / 0.002).clamp(0, 1)
        soft = torch.where(opening < end, (opening - low).clamp_min(0) / (end - low), 1.0)
        return placed * (progress.detach() + (soft - soft.detach()))

    def _task_reward(self, s, a, s1, c):
        pose = self._pose(s1, c)
        tcp, tcp_R = IiwaKinematics.tcp_pose(self.state.get(s1, "arm_q"))
        grasp, grasp_R = self._grasp_target(pose)
        grasp_distance = (tcp - grasp).norm(dim=-1) + 0.05 * grasp_angle(tcp_R, grasp_R)
        goal, _ = self._goal(pose)
        placed = self._landing(pose, goal).detach()
        holding, opening = self._grasp(s1, pose)
        open_hand = self._gate(opening - self.held_band[1], 0.002)
        reach = (1 - placed) * torch.maximum(holding, open_hand) * _distance_score(grasp_distance)
        carry = (placed + (1 - placed) * holding) * _distance_score(
            self._transport_distance(pose, goal, tcp)
        )
        release = self._release_progress(opening, placed)

        before = self._pose(s, c)
        before_goal, _ = self._goal(before)
        early = (self._grasp(s, before)[0] * (1 - self._landing(before, before_goal))).detach()
        return 0.2 * (reach + carry + release) - 2 * early * self._commands_open(a)
