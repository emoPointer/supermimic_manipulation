"""Imagine a KUKA handle grasp, transport to the peg and release of the square nut.

Use `SquareMDP(gripper, context_fields).reward(s, a, s1, c)` on captured states.
Positions and pad gaps are metres in iiwa_link_0, angles radians, quaternions wxyz.
Real contact forces, native reward and success remain in the simulator.
"""

from dataclasses import asdict, dataclass

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from clab.cell.control import POLICY_DT
from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.kinematics import IiwaKinematics
from clab.rl.task_geometry import distance_reward, grasp_angle, quat_matrix, straight_through_gate
from clab.rl.tasks.square.geometry import (
    square_contact_margins,
    square_goal,
    square_grasp_pose,
    square_material_margin,
    square_success_geometry,
    square_success_margins,
    square_threaded,
)
from clab.tasks.square.geometry import (
    NUT_BOXES,
    NUT_HALF_HEIGHT,
    NUT_SEATED_OFFSET,
    PEG_HALF_HEIGHT,
)
from clab.tasks.square.task import CRITERIA

_ABOVE = PEG_HALF_HEIGHT + NUT_HALF_HEIGHT + 0.025
_DROP_LOW = PEG_HALF_HEIGHT + NUT_HALF_HEIGHT + 0.005
_DROP_HIGH = _ABOVE + 0.040


@dataclass(frozen=True)
class SquareShaping:
    """Imagination-only coefficients. Release costs and bonuses use a raw-command hinge."""

    rest_linear: float = FreeObjectMDP.rest_linear
    rest_angular: float = FreeObjectMDP.rest_angular
    carry_weight: float = 0.2
    centring_weight: float = 0.1
    release_radius: float = 0.01
    early_release_penalty: float = 2.0
    peg_hold_cost: float = 2.0
    drop_release_bonus: float = 2.0
    gripper_margin: float = 1.0
    action_bound_weight: float = 0.05


class SquareMDP(FreeObjectMDP):
    """A held nut can be released in flight over the peg or once the rod is threaded."""

    task = "square"
    strict_margins = ("thread_axis", "thread_hole", "released")
    gate_widths = {"tilt": 0.004, "linear_slow": 0.01, "angular_slow": 0.1}
    # A ring wall spans 21 mm, the handle 31.75 mm. Either can bear a grasp.
    held_band = (
        2 * NUT_BOXES[0][1][0] - CRITERIA.contact_tolerance,
        2 * NUT_BOXES[-1][1][1] + CRITERIA.contact_tolerance,
    )

    def __init__(
        self,
        gripper,
        context_fields,
        *,
        max_steps=400,
        required_steps=10,
        action_cfg=None,
        **shaping,
    ):
        super().__init__(
            gripper,
            context_fields,
            max_steps=max_steps,
            required_steps=required_steps,
            action_cfg=action_cfg,
        )
        self.shaping = SquareShaping(**shaping)

    def contract(self):
        return {
            **super().contract(),
            "square_shaping": asdict(self.shaping),
            "held_pad_gap_m": list(self.held_band),
            "success_gradient_scale": 0.02,
        }

    def action_bound_cost(self, a):
        # The shared cost already includes the default weight per second and policy dt.
        return super().action_bound_cost(a) * (
            self.shaping.action_bound_weight / SquareShaping.action_bound_weight
        )

    @staticmethod
    def _grasp_target(pose):
        return square_grasp_pose(*pose)

    @staticmethod
    def _goal(pose):
        return square_goal(pose[2])

    @staticmethod
    def _landing(pose, goal):
        terms = square_success_geometry(*pose)
        return terms["threaded"] & terms["height"] & terms["tilt"]

    def _grasp(self, s, pose):
        return self._grasp_from_hand(pose, self._hand(s))

    def _grasp_from_hand(self, pose, hand):
        pads = self._pads(hand)[0].reshape(-1, 2, 2, 3)
        # A handle near the fingertips is below the mean of all four pads.
        # Test opposing pads at the same depth on their two contact faces.
        material = square_material_margin(pads.mean(dim=1), *pose[:2]).amax(dim=-1)
        opening = self.gripper.opening(hand)
        return self._gate(material, 0.002) * self._band(opening, *self.held_band, 0.002), opening

    def candidate_margins(self, s, c):
        return self._margins_at_pose(s, self._pose(s, c), self._hand(s))

    def _margins_at_pose(self, s, pose, hand):
        velocity = self.state.get(s, "object_velocity")
        return {
            **square_success_margins(*pose),
            **square_contact_margins(*pose, hand),
            "linear_slow": self.shaping.rest_linear - velocity[:, :3].norm(dim=-1),
            "angular_slow": self.shaping.rest_angular - velocity[:, 3:].norm(dim=-1),
        }

    def _candidate(self, s, c):
        return self._candidate_from_margins(self.candidate_margins(s, c))

    def _candidate_from_margins(self, margins):
        candidate = 1.0
        for name, margin in margins.items():
            passed = margin > 0 if name in self.strict_margins else margin >= 0
            width = self.gate_widths.get(name, 0.002)
            candidate = candidate * straight_through_gate(passed, margin, width)
        return candidate

    def _drop_zone(self, relative):
        return (
            (relative[:, :2].norm(dim=-1) < self.shaping.release_radius)
            & (relative[:, 2] > _DROP_LOW)
            & (relative[:, 2] < _DROP_HIGH)
        )

    def _release_command_reward(self, s, a, c):
        # Test the pre-action grasp: dropping the nut on this step cannot erase the cost.
        with torch.no_grad():
            pose = self._pose(s, c)
            held, _ = self._grasp(s, pose)
            threaded = square_threaded(square_success_margins(*pose))
            relative = quat_apply_inverse(pose[3], pose[0] - pose[2])
            over_peg = relative[:, :2].norm(dim=-1) < self.shaping.release_radius
            early = held * (~threaded & ~over_peg)
            drop = held * self._drop_zone(relative)
        command = a / self.shaping.gripper_margin
        closed = self._commands_closed(command)
        # The opening bonus uses the complement of the closed-command cost: its gradient
        # still corrects a saturated closed decision and stops past the open margin.
        return (
            -self.shaping.early_release_penalty * early * self._commands_open(command)
            - POLICY_DT * self.shaping.peg_hold_cost * threaded * closed
            + POLICY_DT * self.shaping.drop_release_bonus * drop * (1 - closed)
        )

    def _task_reward(self, s, a, s1, c):
        pose = self._pose(s1, c)
        tcp = IiwaKinematics.tcp_pose(self.state.get(s1, "arm_q"))
        threaded = square_threaded(square_success_margins(*pose))
        return self._reward_at_pose(s, a, c, pose, tcp, self._hand(s1), threaded)

    def _imagined_terms(self, s, a, s1, c, frames, tcp):
        # Candidate and dense reward see the same post-action hand and peg intersections.
        pose = self._pose(s1, c)
        hand = self.gripper.from_flange(
            *IiwaKinematics.flange_from_frames(frames), self.state.get(s1, "gripper_q")
        )
        margins = self._margins_at_pose(s1, pose, hand)
        candidate = self._candidate_from_margins(margins)
        reward = self._reward_at_pose(s, a, c, pose, tcp, hand, square_threaded(margins))
        return candidate, reward

    def _reward_at_pose(self, s, a, c, pose, tcp_pose, hand, threaded):
        tcp, tcp_rot = tcp_pose
        obj, obj_quat, peg, peg_quat = pose
        grasp, grasp_rot = self._grasp_target(pose)
        distance = (tcp - grasp).norm(dim=-1) + 0.05 * grasp_angle(tcp_rot, grasp_rot)
        held, opening = self._grasp_from_hand(pose, hand)
        open_hand = self._gate(opening - self.held_band[1], 0.002)
        reach = distance_reward(distance) * torch.maximum(open_hand, held) * ~threaded

        relative = quat_apply_inverse(peg_quat, obj - peg)
        axis = relative[:, :2].norm(dim=-1)
        # The peg has fourfold yaw symmetry and either nut face may point upwards.
        normal = quat_apply_inverse(peg_quat, quat_matrix(obj_quat)[..., 2])
        tilt = torch.atan2(normal[:, :2].norm(dim=-1), normal[:, 2].abs())
        alignment = torch.exp(-(axis / 0.03).square() - (tilt / 0.25).square())
        centring = torch.exp(-(axis / self.shaping.release_radius).square())
        seat = (relative - relative.new_tensor((0, 0, NUT_SEATED_OFFSET))).norm(dim=-1)
        above = (relative - relative.new_tensor((0, 0, _ABOVE))).norm(dim=-1)
        carry = torch.exp(-torch.minimum(above, seat))  # 1 m length scale
        insertion = torch.exp(-(seat / 0.03).square())
        drop = self._drop_zone(relative)
        # A falling nut keeps transport and alignment credit after letting go over the peg.
        kept = torch.where(drop, 1.0, held) * ~threaded
        carried = kept + threaded
        goal, _ = self._goal(pose)
        return (
            POLICY_DT
            * (
                0.2 * (reach + carried * distance_reward((obj - goal).norm(dim=-1)))
                + self.shaping.carry_weight * carry * carried
                + kept * (0.1 + 0.1 * alignment + self.shaping.centring_weight * centring)
                + 0.2 * (threaded * insertion + self._release_progress(opening, threaded))
            )
            + self._release_command_reward(s, a, c)
        )
