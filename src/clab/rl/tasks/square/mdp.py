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
from clab.rl.task_geometry import distance_reward, quat_matrix, straight_through_gate
from clab.rl.tasks.square.geometry import (
    square_contact_margins,
    square_goal,
    square_grasp_pose,
    square_pad_grasp,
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
    imagined_axial_tolerance: float = 0.008
    imagined_height_tolerance: float = 0.008
    imagined_penetration_tolerance: float = 0.008
    imagined_tilt_degrees: float = 10.0
    carry_weight: float = 0.2
    release_radius: float = 0.01
    early_release_penalty: float = 0.5
    peg_hold_cost: float = 0.2
    drop_release_bonus: float = 0.25
    threaded_weight: float = 0.5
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
        # Native measurements use this gate to retire reaching at seating.
        terms = square_success_geometry(*pose)
        return terms["threaded"] & terms["height"] & terms["tilt"]

    def _grasp(self, s, pose):
        return self._grasp_from_hand(pose, self._hand(s))[:2]

    def _grasp_from_hand(self, pose, hand):
        opening = self.gripper.opening(hand)
        material = square_pad_grasp(self._pads(hand), *pose[:2])
        return material * self._closed_on_object(opening, self.held_band[1]), opening, material

    def candidate_margins(self, s, c):
        return self._margins_at_pose(s, self._pose(s, c), self._hand(s))

    def _success_margins(self, *pose):
        return square_success_margins(
            *pose,
            lower_axial_tolerance=self.shaping.imagined_axial_tolerance,
            height_tolerance=self.shaping.imagined_height_tolerance,
            max_tilt_degrees=self.shaping.imagined_tilt_degrees,
        )

    def _margins_at_pose(self, s, pose, hand):
        velocity = self.state.get(s, "object_velocity")
        return {
            **self._success_margins(*pose),
            **square_contact_margins(
                *pose, hand, max_penetration=self.shaping.imagined_penetration_tolerance
            ),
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
            (tcp, _), hand = self._tcp_and_hand(s)
            held, _, _ = self._grasp_from_hand(pose, hand)
            threaded = square_threaded(self._success_margins(*pose))
            relative = quat_apply_inverse(pose[3], pose[0] - pose[2])
            over_peg = relative[:, :2].norm(dim=-1) < self.shaping.release_radius
            early = held * (~threaded & ~over_peg)
            drop = held * self._drop_zone(relative)
            grasp, _ = self._grasp_target(pose)
            approach = (held == 0) & ~threaded & ((tcp - grasp).norm(dim=-1) > 0.04)
        command = a / self.shaping.gripper_margin
        closed = self._commands_closed(command)
        # The opening bonus uses the complement of the closed-command cost: its gradient
        # still corrects a saturated closed decision and stops past the open margin.
        return (
            -POLICY_DT * self.shaping.early_release_penalty * early * self._commands_open(command)
            - POLICY_DT * 0.2 * approach * self._commands_closed(a)
            - POLICY_DT * self.shaping.peg_hold_cost * threaded * closed
            + POLICY_DT * self.shaping.drop_release_bonus * drop * (1 - closed)
        )

    def _task_reward(self, s, a, s1, c):
        pose = self._pose(s1, c)
        tcp = IiwaKinematics.tcp_pose(self.state.get(s1, "arm_q"))
        margins = self._success_margins(*pose)
        return self._reward_at_pose(s, a, c, pose, tcp, self._hand(s1), margins)

    def _imagined_terms(self, s, a, s1, c, frames, tcp):
        # Candidate and dense reward see the same post-action hand and peg intersections.
        pose = self._pose(s1, c)
        hand = self.gripper.from_flange(
            *IiwaKinematics.flange_from_frames(frames), self.state.get(s1, "gripper_q")
        )
        margins = self._margins_at_pose(s1, pose, hand)
        candidate = self._candidate_from_margins(margins)
        reward = self._reward_at_pose(s, a, c, pose, tcp, hand, margins)
        return candidate, reward

    def _reward_at_pose(self, s, a, c, pose, tcp_pose, hand, margins):
        tcp, tcp_rot = tcp_pose
        obj, obj_quat, peg, peg_quat = pose
        grasp, grasp_rot = self._grasp_target(pose)
        threaded = square_threaded(margins).to(tcp.dtype)
        held, opening, material = self._grasp_from_hand(pose, hand)
        open_hand = self._gate(opening - self.held_band[1], 0.002)
        closing = ((tcp - grasp).norm(dim=-1) < 0.025) & (material > 0.5)
        reach = self._approach_reaching(
            tcp, tcp_rot, grasp, grasp_rot, open_hand, held, threaded, closing=closing
        )

        relative = quat_apply_inverse(peg_quat, obj - peg)
        axis = relative[:, :2].norm(dim=-1)
        # The peg has fourfold yaw symmetry and either nut face may point upwards.
        nut_rot = quat_matrix(obj_quat)
        normal = quat_apply_inverse(peg_quat, nut_rot[..., 2])
        tilt = torch.atan2(normal[:, :2].norm(dim=-1), normal[:, 2].abs())
        nut_x = quat_apply_inverse(peg_quat, nut_rot[..., 0])
        yaw_sin2 = (
            2 * nut_x[:, 0] * nut_x[:, 1] / nut_x[:, :2].square().sum(-1).clamp_min(1e-8)
        ).square()
        alignment = torch.exp(-(axis / 0.03).square() - (tilt / 0.25).square() - yaw_sin2 / 0.15)

        # The two-ended axial margin pulls back up near the seat and down even
        # when skewed. Use its gradient only for entry, scaled by alignment.
        soft = (
            torch.sigmoid(margins["thread_axis"] / 0.002)
            * torch.sigmoid(margins["thread_axial"] / 0.01)
            * torch.sigmoid(margins["thread_hole"] / 0.01)
        )
        threaded_grad = threaded + (1 - threaded) * alignment.detach() * (soft - soft.detach())

        # Lower a single target from clearance to the seat as the bore lines up.
        seated = relative.new_tensor((0, 0, NUT_SEATED_OFFSET))
        lift = (_ABOVE - NUT_SEATED_OFFSET) * (1 - alignment)
        zero = torch.zeros_like(lift)
        guided_goal = seated + torch.stack((zero, zero, lift), -1)
        transport = distance_reward((relative - guided_goal).norm(dim=-1))
        seat = (relative - seated).norm(dim=-1)
        insertion = torch.exp(-(seat / 0.03).square())
        # The released nut crosses the space between the drop window and the
        # threading boundary while falling. Preserve its transport credit there.
        falling = (
            (axis < self.shaping.release_radius)
            & (relative[:, 2] > NUT_SEATED_OFFSET)
            & (relative[:, 2] < _DROP_HIGH)
        )
        carried = torch.where(falling, 1.0, held) * (1 - threaded) + threaded
        return (
            POLICY_DT
            * (
                0.2 * (reach + carried * transport)
                + self.shaping.carry_weight * carried * alignment
                + self.shaping.threaded_weight * threaded_grad
                + 0.2 * (threaded * insertion + self._release_progress(opening, threaded))
            )
            + self._release_command_reward(s, a, c)
        )
