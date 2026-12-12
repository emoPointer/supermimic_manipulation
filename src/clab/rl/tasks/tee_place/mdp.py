"""Imagine lifting, turning and releasing the T onto its taped outline.

Use TeePlaceMDP(gripper, fields).candidate_margins(s, c) on captured states.
Poses use iiwa_link_0, metres, radians and wxyz. Native success is unchanged.
"""

import math

import torch

from clab.cell.control import POLICY_DT
from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.task_geometry import distance_reward, pad_gaps_at_pose, part_boxes_on, quat_matrix
from clab.rl.tasks.tee_place.geometry import pose_errors, tee_goal, tee_grasp_pose, tee_pad_grasp
from clab.tasks.tee_place import task


class TeePlaceMDP(FreeObjectMDP):
    task = "tee_place"
    early_release_penalty = 0.5
    hold_cost = 0.2
    placed_weight = 0.5
    # A +10 event plus dense credit. Outliers also occur with no release streak.
    bootstrap_limit = 12.0
    # 40 mm stem, with 2 mm tolerance for each pad.
    held_band = (0.036, 0.044)
    strict_margins = ("tilt", "released")
    gate_widths = {"xy": 0.01, "yaw": 0.05, "tilt": 0.05, "linear_slow": 0.01, "angular_slow": 0.1}

    def __init__(self, gripper, context_fields, *, max_steps=500, **settings):
        super().__init__(gripper, context_fields, max_steps=max_steps, **settings)
        # Rare partial releases otherwise reach 84 standard deviations. Keep each
        # tick distinct and preserve the raw counter in replay and the success test.
        # The critic omits the clock immediately before the count.
        count = self.state.slices["success_count"].start - self.state.widths["clock"]
        self.critic_std_floor = torch.zeros(self.critic_dim)
        self.critic_std_floor[count] = 1.0

    @staticmethod
    def _grasp_target(pose):
        return tee_grasp_pose(*pose)

    @staticmethod
    def _goal(pose):
        return tee_goal(pose[2])

    def _grasp_from_hand(self, pose, hand):
        opening = self.gripper.opening(hand)
        material = tee_pad_grasp(self._pads(hand), *pose[:2])
        return material * self._closed_on_object(opening, self.held_band[1]), opening, material

    def candidate_margins(self, s, c):
        pose = self._pose(s, c)
        xy, yaw, tilt, _ = pose_errors(*pose)
        velocity = self.state.get(s, "object_velocity")
        tee, quat = pose[:2]
        hand = self._hand(s)
        rotation = quat_matrix(quat)
        boxes = part_boxes_on(self.task, "tee", tee)
        centre, half, _ = boxes
        # Loose finger mesh boxes still overlap the stem after release. Both
        # T pieces share axes, so one hull projection tightens both SAT tests.
        lower, upper = hand.mesh_bounds_on_axes(tee, rotation)
        hull_gaps = (
            torch.maximum(lower.unsqueeze(-2) - centre, centre - upper.unsqueeze(-2)) - half
        ).amax(-1)
        gaps = pad_gaps_at_pose(
            hand.collision_boxes(), (tee, rotation), boxes, hull_gaps, aligned=True
        )
        return {
            "xy": task.POSITION_TOL - xy,
            "yaw": task.YAW_TOL - yaw,
            "tilt": math.radians(5) - tilt,
            "linear_slow": self.rest_linear - velocity[:, :3].norm(dim=-1),
            "angular_slow": self.rest_angular - velocity[:, 3:].norm(dim=-1),
            "released": gaps.amin(-1) - 0.001,
        }

    @staticmethod
    def _placed(xy, yaw, tilt, height):
        x, y = task.POSITION_TOL - xy, task.YAW_TOL - yaw
        t, z = math.radians(5) - tilt, 0.015 - height.abs()
        hard = (x >= 0) & (y >= 0) & (t > 0) & (z >= 0)
        soft = (
            torch.sigmoid(x / 0.01)
            * torch.sigmoid(y / 0.05)
            * torch.sigmoid(t / 0.05)
            * torch.sigmoid(z / 0.01)
        )
        return hard.to(xy.dtype) + (soft - soft.detach())

    @classmethod
    def _landing(cls, pose, goal):
        return cls._placed(*pose_errors(*pose))

    @staticmethod
    def _carry(xy, yaw, tilt, height):
        # One height target, falling to the table as alignment enters tolerance.
        # Charge the remaining descent too, so turning toward the target never
        # loses credit as the waypoint moves down. Arc length works even near pi.
        mismatch = (
            ((xy - task.POSITION_TOL).relu() / 0.035).square()
            + ((yaw - task.YAW_TOL).relu() / 0.25).square()
            + ((tilt - math.radians(5)).relu() / 0.2).square()
        )
        lift = 0.06 * (1 - torch.exp(-mismatch))
        return distance_reward(xy + 0.05 * yaw + 0.05 * tilt + (height - lift).abs() + lift)

    def _task_reward(self, s, a, s1, c):
        pose = self._pose(s1, c)
        (tcp, rotation), hand = self._tcp_and_hand(s1)
        grasp, wrist = self._grasp_target(pose)
        errors = pose_errors(*pose)
        placed_grad = self._placed(*errors)
        placed = placed_grad.detach()
        held, opening, material = self._grasp_from_hand(pose, hand)
        closing = ((tcp - grasp).norm(dim=-1) < 0.025) & (material > 0.5)
        reach = self._approach_reaching(
            tcp,
            rotation,
            grasp,
            wrist,
            self._gate(opening - self.held_band[1], 0.002),
            held,
            placed,
            closing=closing,
        )
        carry = (placed + (1 - placed) * held) * self._carry(*errors)
        return POLICY_DT * (
            0.2 * (reach + carry + self._release_progress(opening, placed))
            + self.placed_weight * placed_grad
            - self._command_cost_before(s, a, c)
        )
