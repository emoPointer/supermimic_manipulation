"""World-model MDP for CLab's knob, whose stripe must point toward the robot base.

Use `KnobTurnMDP(gripper, context_fields)` with captured states. The episode
fixture is fixed in iiwa_link_0; positive hinge travel turns about its +z axis.
Distances are metres, angles radians. Native contact sensing stays in CLab.
"""

import torch

from clab.rl.articulated_mdp import ArticulatedMDP
from clab.rl.kuka_mdp import rotation_vector
from clab.rl.tasks.knob_turn.geometry import (
    knob_goal,
    knob_grasp_pose,
    knob_grip_gaps,
    knob_key_frame,
    knob_release_margin,
    knob_success_margins,
    knob_transport,
)
from clab.tasks.knob_turn import task as knob


class KnobTurnMDP(ArticulatedMDP):
    """Reach with the pre-wound wrist and drive the stripe through its shortest turn."""

    task = "knob_turn"
    angle_condition = "on_mark"
    # The pads span the skirt. The manifest's nominal radius describes the narrower upper grip.
    grip_width = knob.PARTS["knob"]["extents_mm"][0] * 0.001
    key_frame = staticmethod(knob_key_frame)
    grasp_pose = staticmethod(knob_grasp_pose)

    @staticmethod
    def goal_pose(position, quaternion, hinge):
        goal, _ = knob_goal(position, quaternion, hinge)
        return knob_key_frame(position, quaternion, goal)

    @staticmethod
    def wrist_angle(tcp, grasp):
        # Jaw exchange is physically possible but loses the expert's pre-wind and wrist travel.
        return rotation_vector(tcp.mT @ grasp).norm(dim=-1)

    @staticmethod
    def grip_gaps(fixture, key, pads):
        return knob_grip_gaps(key, pads)

    @staticmethod
    def hinge_margins(fixture, velocity):
        return knob_success_margins(*fixture, velocity)

    @staticmethod
    def transport(fixture):
        return knob_transport(*fixture)

    def release_margin(self, fixture, hand):
        # The empty corners of the follower enclosures pass through the knob during
        # retreat. Project the actual finger hulls onto the jaw, tangent and hinge
        # axes, on which the circumscribing cylinder has known support distances.
        axis_pos, axis_rot = knob_key_frame(*fixture)
        z = axis_rot[..., 2]
        pads = hand.geom_position[:, self.gripper.pad_box_indices]
        left, right = pads.reshape(-1, 2, 2, 3).mean(2).unbind(1)
        span = right - left
        x = torch.nn.functional.normalize(span - z * (span * z).sum(-1, keepdim=True), dim=-1)
        frame = torch.stack((x, torch.linalg.cross(z, x), z), -1)
        radius, height = self.grip_width * 0.5, knob.KNOB_HEIGHT * 0.5
        gap = hand.mesh_gaps_on_box_axes(
            axis_pos + height * z, frame, axis_pos.new_tensor((radius, radius, height))
        )
        return knob_release_margin(*fixture, hand.collision_boxes(), gap)
