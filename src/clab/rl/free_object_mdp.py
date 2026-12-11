"""Imagined gripper command costs and free-object pick-and-place rewards.

Use a BananaMDP or ShelfPlaceMDP with the KUKA capture fields. All lengths are
metres in iiwa_link_0, rotations wxyz and angular speeds rad/s. The task supplies
the live expert targets, grasp material, landing region and sensor proxies.
"""

import torch
from mjlab.utils.lab_api.math import quat_from_matrix

from clab.cell.control import POLICY_DT
from clab.rl.kinematics import IiwaKinematics
from clab.rl.kuka_mdp import KukaMDP, six_to_matrix
from clab.rl.task_geometry import (
    distance_reward,
    imagined_grasp_angle,
    pad_gaps,
    part_boxes_on,
    straight_through_gate,
)


class GraspReleaseMDP(KukaMDP):
    """Imagined reaching and binary command costs shared by pick/place and hinge tasks."""

    early_release_penalty = 2.0  # per second
    hold_cost = 2.0  # per second after placement
    gripper_margin = 1.0

    def _tcp_and_hand(self, s):
        frames = IiwaKinematics.frames(self.state.get(s, "arm_q"))
        hand = self.gripper.from_flange(
            *IiwaKinematics.flange_from_frames(frames), self.state.get(s, "gripper_q")
        )
        return IiwaKinematics.tcp_from_frames(frames), hand

    @staticmethod
    def _reaching(distance, open_hand, holding, placed):
        # A closed empty hand can still approach. Opening or grasping pays four times as much.
        hand_weight = 0.25 + 0.75 * torch.maximum(open_hand, holding)
        return distance_reward(distance) * hand_weight * (1 - placed)

    def _closed_on_object(self, opening, high, floor=0.002):
        above_floor = torch.where(opening < floor, self._gate(opening - floor, 0.002), 1.0)
        return above_floor * self._gate(high - opening, 0.002)

    @staticmethod
    def _approach_reaching(
        tcp_pos, tcp_rot, grasp_pos, grasp_rot, open_hand, holding, placed,
        *, angle_fn=imagined_grasp_angle, clearance=0.08, closing=None,
    ):
        """Lift before traversing or turning, then descend as the grasp aligns."""
        xy_err = (tcp_pos[:, :2] - grasp_pos[:, :2]).norm(dim=-1)
        ang_err = angle_fn(tcp_rot, grasp_rot)
        misalign = 1 - torch.exp(-((xy_err / 0.04).square() + (ang_err / 0.35).square()))
        lift = clearance * misalign
        zero = torch.zeros_like(lift)
        target = grasp_pos + torch.stack((zero, zero, lift), -1)
        pos_rew = distance_reward((tcp_pos - target).norm(dim=-1))
        ori_rew = distance_reward(0.15 * ang_err)
        ready = open_hand.detach()
        if closing is not None:
            ready = torch.maximum(ready, closing.detach().to(ready.dtype))
        hand_weight = 0.25 + 0.75 * ready
        empty_reach = 0.5 * (pos_rew + ori_rew) * hand_weight
        # Reach scores the arm. Carry and release supply the grasp gradients.
        holding = holding.detach()
        return (holding + (1 - holding) * empty_reach) * (1 - placed)

    def _gripper_command_cost(self, a, pre_held, pre_placed, pre_distance):
        """Cost per second, gated by the grasp before the command takes effect."""
        early = pre_held * (1 - pre_placed)
        approach = (1 - pre_held) * (1 - pre_placed) * (pre_distance > 0.04)
        open_cost = self.early_release_penalty * early
        closed_cost = self.hold_cost * pre_placed + 0.2 * approach
        raw = a[..., 6] / self.gripper_margin
        # Charge the binary decision forward. Each hinge pushes even a saturated
        # wrong decision, and stops at the margin on the desired side.
        cost = torch.where(raw >= 0, open_cost, closed_cost)
        hinge = 0.5 * (open_cost * (1 + raw).relu() + closed_cost * (1 - raw).relu())
        return cost + (hinge - hinge.detach())


class FreeObjectMDP(GraspReleaseMDP):
    """Fields, costs and success hold come from KukaMDP; each task owns its geometry."""

    placed_weight = 0.2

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
        return self._grasp_from_hand(pose, self._hand(s))[:2]

    def _grasp_from_hand(self, pose, hand):
        opening = self.gripper.opening(hand)
        pads = self._pads(hand)
        centres, rotations, half_sizes = pads
        jaws = centres.reshape(-1, 2, 2, 3).mean(dim=2)
        # Pad1 is distal. Local +z runs along the face from pad2 to pad1.
        distal = (centres[:, ::2] + rotations[:, ::2, :, 2] * half_sizes[::2, 2, None]).mean(1)
        proximal = (centres[:, 1::2] - rotations[:, 1::2, :, 2] * half_sizes[1::2, 2, None]).mean(1)
        obj, quat = pose[:2]
        gaps = pad_gaps(pads, obj, quat, part_boxes_on(self.task, self.grasp_part, obj))
        gap = gaps.reshape(-1, 2, 2).amin(-1).amax(-1)
        between = self._between(jaws, proximal, distal, pose)
        closed = self._closed_on_object(opening, self.held_band[1])
        holding = between * self._gate(0.004 - gap, 0.002) * closed
        return holding, opening, between

    @staticmethod
    def _transport_distance(pose, goal, tcp):
        return (pose[0] - goal).norm(dim=-1)

    def _release_progress(self, opening, placed):
        """Forward progress begins beyond the held band; its gradient starts at a loaded grasp."""
        low, high = self.held_band
        # Two millimetres of additional opening gives one millimetre of travel per jaw.
        end = high + 0.002
        progress = ((opening - high) / 0.002).clamp(0, 1)
        soft = torch.where(opening < end, (opening - low).clamp_min(0) / (end - low), 1.0)
        return placed * (progress.detach() + (soft - soft.detach()))

    def _command_cost_before(self, s, a, c):
        with torch.no_grad():
            pose = self._pose(s, c)
            (tcp, _), hand = self._tcp_and_hand(s)
            held, _, _ = self._grasp_from_hand(pose, hand)
            placed = self._landing(pose, self._goal(pose)[0])
            grasp, _ = self._grasp_target(pose)
            distance = (tcp - grasp).norm(dim=-1)
        return self._gripper_command_cost(a, held, placed, distance)

    def _task_reward(self, s, a, s1, c):
        pose = self._pose(s1, c)
        (tcp, tcp_R), hand = self._tcp_and_hand(s1)
        grasp, grasp_R = self._grasp_target(pose)
        goal, _ = self._goal(pose)
        placed_grad = self._landing(pose, goal)
        placed = placed_grad.detach()
        holding, opening, between = self._grasp_from_hand(pose, hand)
        open_hand = self._gate(opening - self.held_band[1], 0.002)
        closing = ((tcp - grasp).norm(dim=-1) < 0.025) & (between > 0.5)
        reach = self._approach_reaching(
            tcp, tcp_R, grasp, grasp_R, open_hand, holding, placed, closing=closing
        )
        carry = (placed + (1 - placed) * holding) * distance_reward(
            self._transport_distance(pose, goal, tcp)
        )
        release = self._release_progress(opening, placed)

        return POLICY_DT * (
            0.2 * (reach + carry + release)
            + self.placed_weight * placed_grad
            - self._command_cost_before(s, a, c)
        )
