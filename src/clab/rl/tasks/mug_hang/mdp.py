"""Imagine hanging the KUKA mug by its handle, including the carry and release decision.

Use `MugHangMDP(gripper, fields).reward(state, action, next_state, context)`.
Poses use metres and wxyz in iiwa_link_0. The extra actor feature is a displacement
in tree axes. The live task owns its contact sensors and success predicate.
"""

import torch

from clab.cell.control import POLICY_DT
from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.kinematics import IiwaKinematics
from clab.rl.task_geometry import distance_reward, grasp_angle
from clab.rl.tasks.mug_hang.geometry import (
    handle_to_hang_target,
    mug_contact_margins,
    mug_goal,
    mug_grasp_pose,
    mug_landed,
    mug_pad_grasp,
    mug_placement_margins,
)


class MugHangMDP(FreeObjectMDP):
    task = "mug_hang"
    frame_dim = 54
    obs_dim = 5 * frame_dim
    # Native expert widths at loaded phase entries span 4.210–4.306 mm on seeds 0 and 3.
    held_band = (0.002, 0.007)
    strict_margins = ("x", "y", "height", "released")
    gate_widths = {
        "x": 0.01,
        "y": 0.01,
        "alignment": 0.05,
        "linear_slow": 0.01,
        "angular_slow": 0.1,
    }

    def __init__(
        self,
        gripper,
        context_fields,
        *,
        max_steps=480,
        carry_weight=0.2,
        release_weight=0.2,
        early_release_penalty=2.0,
        gripper_margin=1.0,
        action_bound_weight=0.05,
        **settings,
    ):
        super().__init__(gripper, context_fields, max_steps=max_steps, **settings)
        self.carry_weight = carry_weight
        self.release_weight = release_weight
        self.early_release_penalty = early_release_penalty
        self.gripper_margin = gripper_margin
        self.action_bound_weight = action_bound_weight

    def _observe_at_tcp(self, s, c, tcp):
        frame = super()._observe_at_tcp(s, c, tcp)
        return torch.cat((frame, handle_to_hang_target(*self._pose(s, c))), -1)

    @staticmethod
    def _grasp_target(pose):
        mug, mug_quat, _, tree_quat = pose
        return mug_grasp_pose(mug, mug_quat, tree_quat)

    @staticmethod
    def _goal(pose):
        return mug_goal(*pose[2:])

    @staticmethod
    def _landing(pose, goal):
        return mug_landed(*pose).to(pose[0].dtype)

    def _grasp(self, s, pose):
        hand = self._hand(s)
        opening = self.gripper.opening(hand)
        low, high = self.held_band
        # Recover a fully squeezed hand from below the band. Once it holds material,
        # only the upper edge supplies a width derivative: opening can lose the grip.
        above_low = torch.where(opening < low, self._gate(opening - low, 0.002), 1.0)
        closed = above_low * self._gate(high - opening, 0.002)
        return closed * mug_pad_grasp(self._pads(hand), *pose[:2]), opening

    def candidate_margins(self, s, c):
        pose = self._pose(s, c)
        velocity = self.state.get(s, "object_velocity")
        return {
            **mug_placement_margins(*pose),
            "linear_slow": self.rest_linear - velocity[:, :3].norm(dim=-1),
            "angular_slow": self.rest_angular - velocity[:, 3:].norm(dim=-1),
            **mug_contact_margins(*pose, self._hand(s).collision_boxes()),
        }

    def _commands_open(self, a):
        raw = a[..., 6]
        hinge = (raw + self.gripper_margin).relu() / (2 * self.gripper_margin)
        return (raw >= 0).to(raw.dtype) + (hinge - hinge.detach())

    def _task_reward(self, s, a, s1, c):
        pose = self._pose(s1, c)
        tcp, tcp_rotation = IiwaKinematics.tcp_pose(self.state.get(s1, "arm_q"))
        grasp, grasp_rotation = self._grasp_target(pose)
        d = (tcp - grasp).norm(dim=-1) + 0.05 * grasp_angle(tcp_rotation, grasp_rotation)
        goal, _ = self._goal(pose)
        placed = self._landing(pose, goal)
        holding, opening = self._grasp(s1, pose)
        open_hand = self._gate(opening - self.held_band[1], 0.002)
        reaching = (1 - placed) * torch.maximum(open_hand, holding) * distance_reward(d)
        # Threading preserves transport and carry credit through the release. Only the
        # opening term should depend on the fingers once the branch is through the handle.
        carried = placed + (1 - placed) * holding
        transport = carried * distance_reward(self._transport_distance(pose, goal, tcp))
        handle_distance = handle_to_hang_target(*pose).norm(dim=-1)
        carry = placed + (1 - placed) * holding * torch.exp(-handle_distance)
        release = self._release_progress(opening, placed)

        # Charge the decision on the pre-action grasp, even if the model immediately
        # drops the mug and no longer recognizes a grasp at the endpoint.
        with torch.no_grad():
            before = self._pose(s, c)
            early = self._grasp(s, before)[0] * (~mug_landed(*before))
        return (
            POLICY_DT
            * (
                0.2 * (reaching + transport)
                + self.carry_weight * carry
                + self.release_weight * release
            )
            - self.early_release_penalty * early * self._commands_open(a)
        )

    def action_bound_cost(self, a):
        pose = (a[..., :6].abs() - 1).relu().square().sum(-1)
        gripper = (a[..., 6].abs() - 3).relu().square()
        return (self.action_bound_weight * POLICY_DT) * (pose + gripper)

    def contract(self):
        return {
            **super().contract(),
            "carry_weight": self.carry_weight,
            "release_weight": self.release_weight,
            "early_release_penalty": self.early_release_penalty,
            "gripper_margin": self.gripper_margin,
            "action_bound_weight": self.action_bound_weight,
        }
