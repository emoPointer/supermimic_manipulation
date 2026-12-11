"""Imagined grasp, turn and release for a KUKA cell with a passive fixture hinge.

Concrete tasks supply the moving key frame and fixture geometry in iiwa_link_0.
Use `mdp.reward(state, action, post, context)` on a batch of imagined endpoints.
Lengths are metres, hinge angles radians, hinge speeds rad/s and quaternions wxyz.
Live sensor success and the ten-step hold belong to capture and the shared MDP.
"""

import torch
from mjlab.utils.lab_api.math import quat_from_matrix

from clab.cell.control import POLICY_DT
from clab.rl.free_object_mdp import GraspReleaseMDP
from clab.rl.kinematics import IiwaKinematics
from clab.rl.kuka_mdp import HINGE_DELTA, HINGE_STATE, six_to_matrix
from clab.rl.task_geometry import straight_through_gate


class ArticulatedMDP(GraspReleaseMDP):
    """The world model predicts hinge state; fixture FK determines both actor poses."""

    state = HINGE_STATE
    delta = HINGE_DELTA
    state_dim = state.size
    delta_dim = delta.size
    grip_tolerance = 0.002
    contact_band = 0.001
    early_release_penalty = 0.5
    hold_cost = 0.2
    placed_weight = 0.5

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
        closed = self._closed_on_object(opening, self.grip_width + self.grip_tolerance)
        return contact * between * closed, opening, between

    def _grasp(self, s, c):
        return self._grasp_from_hand(self._fixture(s, c), self._hand(s))[:2]

    def candidate_from_hand(self, s, c, hand):
        """Imagined hinge-success candidate using the supplied endpoint gripper geometry."""
        fixture = self._fixture(s, c)
        margins = self.hinge_margins(fixture, self.state.get(s, "hinge_dq").squeeze(-1))
        margins["released"] = self.release_margin(fixture, hand)
        return self._candidate_from_margins(margins)

    def _candidate(self, s, c):
        return self.candidate_from_hand(s, c, self._hand(s))

    def _candidate_from_margins(self, margins):
        clear = margins["released"]
        return (
            self._gate(margins[self.angle_condition], 0.02)
            * self._gate(margins["still"], 0.02)
            * straight_through_gate(clear > 0, clear, self.grip_tolerance)
        )

    def _task_reward(self, s, a, s1, c):
        frames = IiwaKinematics.frames(self.state.get(s1, "arm_q"))
        tcp = IiwaKinematics.tcp_from_frames(frames)
        return self._imagined_terms(s, a, s1, c, frames, tcp)[1]

    def _imagined_terms(self, s, a, s1, c, frames, tcp):
        # The reward, one-step candidate and success streak use the same released endpoint.
        fixture = self._fixture(s1, c)
        hand = self.gripper.from_flange(
            *IiwaKinematics.flange_from_frames(frames), self.state.get(s1, "gripper_q")
        )
        holding, opening, between = self._grasp_from_hand(fixture, hand)
        margins = self.hinge_margins(fixture, self.state.get(s1, "hinge_dq").squeeze(-1))
        clear = self.release_margin(fixture, hand)
        candidate = self._candidate_from_margins({**margins, "released": clear})
        placed_grad = self._gate(margins[self.angle_condition], 0.02)
        placed = placed_grad.detach()
        tcp_pos, tcp_rot = tcp
        grasp, grasp_rot = self.grasp_pose(*fixture)
        open_hand = self._gate(opening - self.grip_width - self.grip_tolerance, self.grip_tolerance)
        closing = ((tcp_pos - grasp).norm(dim=-1) < 0.025) & (between > 0.5)
        reaching = self._approach_reaching(
            tcp_pos, tcp_rot, grasp, grasp_rot, open_hand, holding, placed,
            angle_fn=self.wrist_angle, closing=closing,
        )
        transport = self.transport(fixture) * (placed + (1 - placed) * holding)

        # Opening by 2 mm clears a centred pinch by 1 mm per jaw. Once open,
        # a further 20 mm of withdrawal rewards moving clear of the entire fixture.
        opened = ((opening - self.grip_width) / (2 * self.contact_band)).clamp(0, 1)
        low = self.grip_width - self.grip_tolerance
        end = self.grip_width + 2 * self.contact_band
        soft = torch.where(opening < end, (opening - low).clamp_min(0) / (end - low), 1.0)
        opened = opened.detach() + (soft - soft.detach())
        retreat = (clear / 0.02).clamp(0, 1) * self._gate(margins["still"], 0.02)
        with torch.no_grad():
            pre_fixture = self._fixture(s, c)
            (pre_tcp, _), pre_hand = self._tcp_and_hand(s)
            pre_held, _, _ = self._grasp_from_hand(pre_fixture, pre_hand)
            pre_margins = self.hinge_margins(pre_fixture, self.state.get(s, "hinge_dq").squeeze(-1))
            pre_placed = (pre_margins[self.angle_condition] >= 0).to(s.dtype)
            pre_grasp, _ = self.grasp_pose(*pre_fixture)
            pre_distance = (pre_tcp - pre_grasp).norm(dim=-1)
        reward = POLICY_DT * (
            0.2 * (reaching + transport + placed * opened)
            + self.placed_weight * placed_grad
            + 0.05 * placed * retreat
            - self._gripper_command_cost(a, pre_held, pre_placed, pre_distance)
        )
        return candidate, reward
