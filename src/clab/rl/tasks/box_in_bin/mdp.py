"""Imagined reaching, carrying, release and success for CLab's box_in_bin task.

Use `mdp = BoxInBinMDP(gripper, context_fields)` and `mdp.reward(s, a, s1, c)`.
Positions are metres in iiwa_link_0, angles radians, pad openings metres.
Real success belongs to the task's contact sensors and its native rest test.
"""

import torch
from mjlab.utils.lab_api.math import quat_from_matrix

from clab.cell.control import POLICY_DT
from clab.rl.kinematics import IiwaKinematics
from clab.rl.kuka_mdp import KukaMDP, six_to_matrix
from clab.rl.task_geometry import distance_reward, grasp_angle, part_boxes, straight_through_gate
from clab.rl.tasks.box_in_bin.geometry import (
    box_contact_margins_at_pose,
    box_goal,
    box_grasp_pose,
    box_success_margins,
)

_BOX_HALF = tuple(part_boxes("box_in_bin", "box")[1][0].tolist())
_BOX_WIDTH = 2 * _BOX_HALF[1]


class BoxInBinMDP(KukaMDP):
    """Native bin footprint and height band with imagined gripper clearance and rest."""

    task = "box_in_bin"
    release_clearance = 0.001
    # A rigid box spans 45 mm. Compliance and finite pad tilt move the measured
    # opening slightly either side while held. Two millimetres give a narrow band.
    grip_tolerance = 0.002
    release_weight = 0.2
    early_release_penalty = 2.0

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
        # For a symmetric box, the midpoint between both pad centres must be inside
        # its finite collider. The width band rejects an open or fully closed hand.
        pad_centres = self._pads(geom)[0].reshape(-1, 2, 2, 3).mean(dim=2)
        span = pad_centres[:, 1] - pad_centres[:, 0]
        axis = torch.nn.functional.normalize(span, dim=-1)
        midpoint = pad_centres.mean(dim=1)
        obj = g(s, "object_position")
        lateral = ((obj - midpoint) * axis).sum(-1).abs()
        between = self._gate(0.5 * span.norm(dim=-1) - lateral, 0.002)
        box_R = six_to_matrix(g(s, "object_rotation"))
        local = (box_R.mT @ (midpoint - obj).unsqueeze(-1)).squeeze(-1)
        inside = self._gate(local.new_tensor(_BOX_HALF) - local.abs(), 0.002).prod(-1)
        holding = (
            between
            * inside
            * self._band(
                opening, _BOX_WIDTH - self.grip_tolerance, _BOX_WIDTH + self.grip_tolerance, 0.002
            )
        )
        return holding, opening

    def _task_reward(self, s, a, s1, c):
        tcp = IiwaKinematics.tcp_pose(self.state.get(s1, "arm_q"))
        return self._reward_at_pose(s, a, s1, c, tcp, self._geometry(s1), self._placed(s1, c))

    def _imagined_terms(self, s, a, s1, c, frames, tcp):
        hand = self.gripper.from_flange(
            *IiwaKinematics.flange_from_frames(frames), self.state.get(s1, "gripper_q")
        )
        placed = self._placed(s1, c)
        candidate = self._contact_candidate(s1, c, hand, placed)
        reward = self._reward_at_pose(s, a, s1, c, tcp, hand, placed)
        return candidate, reward

    def _reward_at_pose(self, s, a, s1, c, tcp_pose, hand, placed):
        g = self.state.get
        tcp, tcp_R = tcp_pose
        obj = g(s1, "object_position")
        grasp, grasp_R = box_grasp_pose(
            obj, quat_from_matrix(six_to_matrix(g(s1, "object_rotation")))
        )
        distance = (tcp - grasp).norm(dim=-1) + 0.05 * grasp_angle(tcp_R, grasp_R)
        holding, opening = self._grasp(s1, hand)
        open_hand = self._gate(opening - (_BOX_WIDTH + self.grip_tolerance), 0.002)
        placed = placed.detach()
        reaching = distance_reward(distance) * torch.maximum(open_hand, holding) * (1 - placed)

        fixture = self.context.get(c, "fixture_position")
        goal, _ = box_goal(fixture)
        # On placement the transport credit survives release. Even its derivative
        # is independent of the hand, so it cannot oppose the opening reward.
        transport = distance_reward((obj - goal).norm(dim=-1)) * (placed + (1 - placed) * holding)
        progress = ((opening - _BOX_WIDTH) / (2 * self.release_clearance)).clamp(0, 1)
        # Gate the command penalty on PRE: dropping the object in this transition
        # cannot erase the cost. At the expert's placement height opening is free.
        with torch.no_grad():
            held_before, _ = self._grasp(s)
            early_gate = held_before * (1 - self._placed(s, c))
        early = early_gate * self._commands_open(a)
        return (
            POLICY_DT
            * (0.2 * reaching + 0.2 * transport + self.release_weight * placed * progress)
            - self.early_release_penalty * early
        )
