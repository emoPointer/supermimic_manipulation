"""Imagined reaching, carrying, release and success for CLab's box_in_bin task.

Use `mdp = BoxInBinMDP(gripper, context_fields)` and `mdp.reward(s, a, s1, c)`.
Positions are metres in iiwa_link_0, angles radians, pad openings metres.
Real success belongs to the task's contact sensors and its native rest test.
"""

import torch
from mjlab.utils.lab_api.math import quat_from_matrix

from clab.cell.control import POLICY_DT
from clab.rl.free_object_mdp import GraspReleaseMDP
from clab.rl.kinematics import IiwaKinematics
from clab.rl.kuka_mdp import six_to_matrix
from clab.rl.task_geometry import (
    distance_reward,
    pad_gaps_at_pose,
    part_boxes,
    part_boxes_on,
    straight_through_gate,
)
from clab.rl.tasks.box_in_bin.geometry import (
    box_contact_margins_at_pose,
    box_grasp_pose,
    box_imagined_grasp_angle,
    box_success_margins,
)
from clab.tasks.box_in_bin.task import BOX_HALF_HEIGHT, FLOOR

_BOX_HALF = tuple(part_boxes("box_in_bin", "box")[1][0].tolist())
_BOX_WIDTH = 2 * _BOX_HALF[1]


class BoxInBinMDP(GraspReleaseMDP):
    """Native bin footprint and height band with imagined gripper clearance and rest."""

    task = "box_in_bin"
    release_clearance = 0.001
    # A rigid box spans 45 mm. Compliance and finite pad tilt move the measured
    # opening slightly either side while held. Two millimetres give a narrow band.
    grip_tolerance = 0.002
    release_weight = 0.2

    def _placed(self, s, c):
        get = self.context.get
        velocity = self.state.get(s, "object_velocity")
        native = box_success_margins(
            self.state.get(s, "object_position"),
            get(c, "fixture_position"),
            quat_from_matrix(six_to_matrix(get(c, "fixture_rotation"))),
            velocity[:, :3],
            velocity[:, 3:],
        )
        margins = torch.stack((native["x"], native["y"], native["height"]), -1)
        # All three comparisons in the native predicate are strict.
        soft = torch.sigmoid(margins / 0.01).prod(-1)
        return (margins > 0).all(-1).to(s.dtype) + (soft - soft.detach())

    def _geometry(self, s):
        return self.gripper(self.state.get(s, "arm_q"), self.state.get(s, "gripper_q"))

    def _grasp_pose(self, s):
        return box_grasp_pose(
            self.state.get(s, "object_position"),
            quat_from_matrix(six_to_matrix(self.state.get(s, "object_rotation"))),
        )

    def _pads(self, geometry):
        ids = list(self.gripper.pad_box_indices)
        return (
            geometry.geom_position[:, ids],
            geometry.geom_rotation[:, ids],
            geometry.geom_half_size[ids],
        )

    def _candidate(self, s, c):
        return self._contact_candidate(s, c, self._geometry(s), self._placed(s, c))

    def _contact_candidate(self, s, c, hand, placed):
        g = self.state.get
        box = g(s, "object_position"), six_to_matrix(g(s, "object_rotation"))
        fixture = (
            self.context.get(c, "fixture_position"),
            six_to_matrix(self.context.get(c, "fixture_rotation")),
        )
        # The printed box's sole collider is centred and aligned in its root.
        mesh_gaps = hand.mesh_gaps_on_box_axes(*box, s.new_tensor(_BOX_HALF))
        contacts = box_contact_margins_at_pose(box, fixture, hand.collision_boxes(), mesh_gaps)
        clear = contacts["released"]
        released = straight_through_gate(clear > 0, clear, 0.002)
        supported = self._gate(contacts["supported"], 0.002)
        return placed * self._stable(s) * supported * released

    def _grasp(self, s, geom=None):
        """Grasp proxy: a pinch across the box, at the box width, with material between the pads."""
        g = self.state.get
        if geom is None:
            geom = self._geometry(s)
        opening = self.gripper.opening(geom)
        pads = self._pads(geom)
        centres, rotations, half_sizes = pads
        # Pad1 is distal. Local +z runs along the face from pad2 to pad1.
        distal = (centres[:, ::2] + rotations[:, ::2, :, 2] * half_sizes[::2, 2, None]).mean(1)
        proximal = (centres[:, 1::2] - rotations[:, 1::2, :, 2] * half_sizes[1::2, 2, None]).mean(1)
        obj = g(s, "object_position")
        box_R = six_to_matrix(g(s, "object_rotation"))
        start = (box_R.mT @ (proximal - obj).unsqueeze(-1)).squeeze(-1)
        span = (box_R.mT @ (distal - proximal).unsqueeze(-1)).squeeze(-1)
        half = obj.new_tensor(_BOX_HALF)

        # The midpoint of the clipped interval is interior even when the
        # closest point to the box centre would lie on a slab boundary.
        parallel = span.abs() < 1e-8
        divisor = torch.where(parallel, 1.0, span)
        lo, hi = (-half - start) / divisor, (half - start) / divisor
        entry = torch.where(parallel, -torch.inf, torch.minimum(lo, hi)).amax(-1).clamp(0, 1)
        exit = torch.where(parallel, torch.inf, torch.maximum(lo, hi)).amin(-1).clamp(0, 1)
        t = 0.5 * (entry + exit)
        local = start + t[:, None] * span
        margin = half - local.abs()
        inside = straight_through_gate(margin > 0, margin, 0.002).prod(-1)
        # A shallow tip contact can enter the top face under compliance.
        overlap = self._gate((exit - entry) * span.norm(dim=-1) - 0.001, 0.002)

        # Both jaws must straddle the faces that are 45 mm apart.
        # Proximity alone accepts both jaws pressing on the same face.
        pad_y = ((centres - obj[:, None]) * box_R[:, None, :, 1]).sum(-1)
        jaw_y = pad_y.reshape(-1, 2, 2).mean(-1)
        opposed = self._gate(
            torch.minimum(jaw_y.amax(-1), -jaw_y.amin(-1)) - half[1], 0.002
        )
        gaps = pad_gaps_at_pose(pads, (obj, box_R), part_boxes_on(self.task, "box", obj))
        right_gap, left_gap = gaps.reshape(-1, 2, 2).amin(-1).unbind(-1)
        holding = (
            inside
            * overlap
            * opposed
            * self._gate(0.004 - left_gap, 0.002)
            * self._gate(0.004 - right_gap, 0.002)
            * self._band(
                opening, _BOX_WIDTH - self.grip_tolerance, _BOX_WIDTH + self.grip_tolerance, 0.002
            )
        )
        return holding, opening

    def _task_reward(self, s, a, s1, c):
        tcp, hand = self._tcp_and_hand(s1)
        return self._reward_at_pose(s, a, s1, c, tcp, hand, self._placed(s1, c))

    def _imagined_terms(self, s, a, s1, c, frames, tcp):
        hand = self.gripper.from_flange(
            *IiwaKinematics.flange_from_frames(frames), self.state.get(s1, "gripper_q")
        )
        placed = self._placed(s1, c)
        candidate = self._contact_candidate(s1, c, hand, placed)
        reward = self._reward_at_pose(s, a, s1, c, tcp, hand, placed)
        return candidate, reward

    def _release_progress(self, opening):
        low = _BOX_WIDTH - self.grip_tolerance
        end = _BOX_WIDTH + 2 * self.release_clearance
        progress = ((opening - _BOX_WIDTH) / (2 * self.release_clearance)).clamp(0, 1)
        # Compliance can squeeze the pads inside the nominal box width while held.
        soft = torch.where(opening < end, (opening - low).clamp_min(0) / (end - low), 1.0)
        return progress.detach() + (soft - soft.detach())

    def _reward_at_pose(self, s, a, s1, c, tcp_pose, hand, placed):
        g = self.state.get
        tcp, tcp_R = tcp_pose
        obj = g(s1, "object_position")
        grasp, grasp_R = self._grasp_pose(s1)
        xy_err = (tcp[:, :2] - grasp[:, :2]).norm(dim=-1)
        ang_err = box_imagined_grasp_angle(tcp_R, grasp_R)
        misalign = 1 - torch.exp(-((xy_err / 0.04).square() + (ang_err / 0.35).square()))
        clearance = 0.08 * misalign
        zero = torch.zeros_like(clearance)
        target = grasp + torch.stack((zero, zero, clearance), -1)
        pos_rew = distance_reward((tcp - target).norm(dim=-1))
        ori_rew = distance_reward(0.15 * ang_err)
        holding, opening = self._grasp(s1, hand)
        open_hand = self._gate(opening - (_BOX_WIDTH + self.grip_tolerance), 0.002)
        placed = placed.detach()
        hand_weight = 0.25 + 0.75 * torch.maximum(open_hand, holding)
        reaching = 0.5 * (pos_rew + ori_rew) * hand_weight * (1 - placed)

        fixture = self.context.get(c, "fixture_position")
        # The expert lets go 4 mm above the floor. Transport aims at the resting centre.
        goal = fixture + obj.new_tensor((0, 0, FLOOR + BOX_HALF_HEIGHT))
        # On placement the transport credit survives release. Even its derivative
        # is independent of the hand, so it cannot oppose the opening reward.
        transport = distance_reward((obj - goal).norm(dim=-1)) * (placed + (1 - placed) * holding)
        progress = self._release_progress(opening)
        with torch.no_grad():
            (pre_tcp, _), pre_hand = self._tcp_and_hand(s)
            pre_held, _ = self._grasp(s, pre_hand)
            pre_placed = self._placed(s, c)
            pre_grasp, _ = self._grasp_pose(s)
            pre_distance = (pre_tcp - pre_grasp).norm(dim=-1)
        return POLICY_DT * (
            0.2 * (reaching + transport)
            + 0.1 * holding * (1 - placed)
            + self.release_weight * placed * progress
            - self._gripper_command_cost(a, pre_held, pre_placed, pre_distance)
        )
