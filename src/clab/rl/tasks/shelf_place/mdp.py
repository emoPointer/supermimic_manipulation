"""Imagination for a rim-grasped bowl carried onto the top board of CLab's shelf.

Use `ShelfPlaceMDP(gripper, context_fields).candidate_margins(state, context)`.
All poses use iiwa_link_0, metres, radians and wxyz quaternions. The opening
region follows the foot height while held; the final bonus requires an upright bowl.
"""

import torch

from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.task_geometry import quat_matrix
from clab.rl.tasks.shelf_place.geometry import (
    shelf_contact_margins,
    shelf_goal,
    shelf_grasp_pose,
    shelf_success_margins,
)
from clab.tasks.shelf_place import task as shelf


class ShelfPlaceMDP(FreeObjectMDP):
    task = "shelf_place"
    grasp_part = "bowl"
    contacts = staticmethod(shelf_contact_margins)
    strict_margins = ("x", "y", "released")
    gate_widths = {"x": 0.01, "y": 0.01, "upright": 0.01, "linear_slow": 0.01, "angular_slow": 0.1}
    early_release_penalty = 0.5
    hold_cost = 0.2
    placed_weight = 0.5
    # Thin wall gripped between tilted pads: the observed openings were
    # 9.35–10.87 mm on the table and 6.25–7.85 mm during carry.
    held_band = (0.004, 0.014)

    @staticmethod
    def _native_margins(pose, velocity):
        return shelf_success_margins(*pose, velocity[:, :3], velocity[:, 3:])

    @staticmethod
    def _grasp_target(pose):
        return shelf_grasp_pose(pose[0], pose[2])

    @staticmethod
    def _goal(pose):
        return shelf_goal(*pose[1:])

    def _between(self, jaws, proximal, distal, pose):
        obj, quat = pose[:2]
        # A round bowl permits any azimuth once held. Test the wall in its
        # moving frame so tilting the bowl does not move the pinch material.
        local = (quat_matrix(quat).mT[:, None] @ (jaws - obj[:, None]).unsqueeze(-1)).squeeze(-1)
        radial = local[..., :2].norm(dim=-1)
        wall = shelf.RIM_R - shelf.WALL / 2
        straddled = self._gate(wall - radial.amin(-1), 0.002) * self._gate(
            radial.amax(-1) - wall, 0.002
        )
        axis_z = quat_matrix(quat)[:, :, 2]
        z = ((torch.stack((proximal, distal), 1) - obj[:, None]) * axis_z[:, None]).sum(-1)
        top = z.amax(-1).clamp_max(shelf.BOWL_H)
        bottom = z.amin(-1).clamp_min(shelf.BOWL_H - 2 * shelf.GRASP_DEPTH)
        return straddled * self._gate(top - bottom - 0.001, 0.002)

    @staticmethod
    def _board_margins(pose):
        obj, _, fixture, fixture_quat = pose
        local = (quat_matrix(fixture_quat).mT @ (obj - fixture).unsqueeze(-1)).squeeze(-1)
        x = shelf.TOP_SIZE[0] / 2 - (local[:, 0] - shelf.TOP_X).abs()
        y = shelf.TOP_SIZE[1] / 2 - local[:, 1].abs()
        return x, y

    @classmethod
    def _transport_distance(cls, pose, goal, tcp):
        obj = pose[0]
        # place_object travels at CARRY_Z, then lowers the held bowl. Include
        # the remaining descent in the off-board distance so entering the
        # footprint cannot lose carry reward by switching to a lower target.
        goal_tcp_z = goal[:, 2] + tcp[:, 2] - obj[:, 2]
        approach = (
            (obj[:, :2] - goal[:, :2]).norm(dim=-1)
            + (tcp[:, 2] - shelf.CARRY_Z).abs()
            + (shelf.CARRY_Z - goal_tcp_z).abs()
        )
        x, y = cls._board_margins(pose)
        return torch.where((x > 0) & (y > 0), (obj - goal).norm(dim=-1), approach)

    @classmethod
    def _landing(cls, pose, goal):
        obj, quat = pose[:2]
        # goal's vertical position already compensates tilt at the 24 foot samples.
        foot_gap = obj[:, 2] - goal[:, 2] + shelf.PLACE_GAP
        x, y = cls._board_margins(pose)
        above, below = foot_gap + shelf.HEIGHT_TOL, 0.015 - foot_gap
        upright = quat_matrix(quat)[:, 2, 2]
        margins = torch.stack((x, y, above, below), -1)
        soft = torch.sigmoid(margins / 0.01).prod(-1) * torch.sigmoid(upright / 0.01)
        hard = (x > 0) & (y > 0) & (above >= 0) & (below >= 0) & (upright > 0)
        return hard.to(obj.dtype) + (soft - soft.detach())
