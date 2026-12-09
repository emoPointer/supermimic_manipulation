"""Imagined grasp, turn and release for a KUKA cell with a passive fixture hinge.

Concrete tasks supply the moving key frame and fixture geometry in iiwa_link_0.
Use `mdp.reward(state, action, post, context)` on a batch of imagined endpoints.
Lengths are metres, hinge angles radians, hinge speeds rad/s and quaternions wxyz.
Live sensor success and the ten-step hold belong to capture and the shared MDP.
"""

import torch
from kinematics import IiwaKinematics
from kuka_mdp import HINGE_DELTA, HINGE_STATE, KukaMDP, six_to_matrix
from mjlab.utils.lab_api.math import quat_from_matrix
from task_geometry import straight_through_gate


class ArticulatedMDP(KukaMDP):
    """The world model predicts hinge state; fixture FK determines both actor poses."""

    state = HINGE_STATE
    delta = HINGE_DELTA
    state_dim = state.size
    delta_dim = delta.size
    grip_tolerance = 0.002
    contact_band = 0.001

    def targets(self, s, s1):
        # Reversals can lose the small endpoint when the increment is rounded to float32.
        return s1[..., : self.delta_dim].double() - s[..., : self.delta_dim].double()

    def state_error(self, pred, target):
        return pred[..., : self.delta_dim] - target[..., : self.delta_dim]

    def _integrate_plant(self, s, delta):
        return (s[..., : self.delta_dim] + delta).to(s.dtype)

    def _fixture(self, s, c):
        return (
            self.context.get(c, "fixture_position"),
            quat_from_matrix(six_to_matrix(self.context.get(c, "fixture_rotation"))),
            self.state.get(s, "hinge_q").squeeze(-1),
        )

    def _actor_poses(self, s, c):
        fixture = self._fixture(s, c)
        return *self.key_frame(*fixture), *self.goal_pose(*fixture)

    def _hand(self, s):
        return self.gripper(self.state.get(s, "arm_q"), self.state.get(s, "gripper_q"))

    def _grasp_from_hand(self, fixture, hand):
        slots = list(self.gripper.pad_box_indices)
        pads = (
            hand.geom_position[:, slots],
            hand.geom_rotation[:, slots],
            hand.geom_half_size[slots],
        )
        key = self.key_frame(*fixture)
        # Left 1/2 and right 1/2 form two continuous contact faces. Either pad on
        # each face may touch, but the pinch must straddle the moving part's axis.
        per_jaw = self.grip_gaps(fixture, key, pads).reshape(-1, 2, 2).amin(-1)
        contact = self._gate(self.contact_band - per_jaw.amax(-1), self.contact_band)
        left, right = pads[0].reshape(-1, 2, 2, 3).mean(2).unbind(1)
        span = right - left
        direction = torch.nn.functional.normalize(span, dim=-1)
        lateral = ((key[0] - (left + right) * 0.5) * direction).sum(-1).abs()
        between = self._gate(0.5 * span.norm(dim=-1) - lateral, self.grip_tolerance)
        opening = self.gripper.opening(hand)
        band = self._band(
            opening,
            self.grip_width - self.grip_tolerance,
            self.grip_width + self.grip_tolerance,
            self.grip_tolerance,
        )
        return contact * between * band, opening

    def _grasp(self, s, c):
        return self._grasp_from_hand(self._fixture(s, c), self._hand(s))

    def _candidate_margins(self, s, c):
        fixture = self._fixture(s, c)
        margins = self.hinge_margins(fixture, self.state.get(s, "hinge_dq").squeeze(-1))
        margins["released"] = self.release_margin(fixture, self._hand(s))
        return margins

    def _candidate(self, s, c):
        margins = self._candidate_margins(s, c)
        clear = margins["released"]
        return (
            self._gate(margins[self.angle_condition], 0.02)
            * self._gate(margins["still"], 0.02)
            * straight_through_gate(clear > 0, clear, self.grip_tolerance)
        )

    def _task_reward(self, s, a, s1, c):
        fixture = self._fixture(s1, c)
        hand = self._hand(s1)
        holding, opening = self._grasp_from_hand(fixture, hand)
        margins = self.hinge_margins(fixture, self.state.get(s1, "hinge_dq").squeeze(-1))
        placed = (margins[self.angle_condition] >= 0).to(s.dtype)
        tcp, tcp_rot = IiwaKinematics.tcp_pose(self.state.get(s1, "arm_q"))
        grasp, grasp_rot = self.grasp_pose(*fixture)
        distance = (tcp - grasp).norm(dim=-1) + 0.05 * self.wrist_angle(tcp_rot, grasp_rot)
        kernel = 1 - 0.5 * (torch.tanh(distance / 0.5) + torch.tanh(distance / 0.05))
        open_hand = self._gate(opening - self.grip_width - self.grip_tolerance, self.grip_tolerance)
        reaching = kernel * torch.maximum(open_hand, holding) * (1 - placed)
        transport = self.transport(fixture) * (placed + (1 - placed) * holding)

        # Opening by 2 mm clears a centred pinch by 1 mm per jaw. Once open,
        # a further 20 mm of withdrawal rewards moving clear of the entire fixture.
        opened = ((opening - self.grip_width) / (2 * self.contact_band)).clamp(0, 1)
        clear = self.release_margin(fixture, hand)
        retreat = (clear / 0.02).clamp(0, 1) * self._gate(margins["still"], 0.02)
        pre_fixture = self._fixture(s, c)
        pre_held, _ = self._grasp_from_hand(pre_fixture, self._hand(s))
        pre_margins = self.hinge_margins(pre_fixture, self.state.get(s, "hinge_dq").squeeze(-1))
        early = (pre_held * (pre_margins[self.angle_condition] < 0)).detach() * self._commands_open(
            a
        )
        return 0.2 * (reaching + transport + placed * opened) + 0.05 * placed * retreat - 2 * early
