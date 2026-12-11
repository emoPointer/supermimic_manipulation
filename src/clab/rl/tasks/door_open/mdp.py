"""World-model MDP for CLab's clamped microwave cabinet and hinged pull bar.

Use `DoorOpenMDP(gripper, context_fields)` with captured states. Poses are in
iiwa_link_0, distances metres, angles radians; opening rotates about fixture −z.
The measured release signal and native success event belong to the environment.
"""

from clab.rl.articulated_mdp import ArticulatedMDP
from clab.rl.task_geometry import imagined_grasp_angle, pad_gaps_at_pose, part_boxes_on
from clab.rl.tasks.door_open.geometry import (
    door_body_pose,
    door_contact_margins,
    door_goal,
    door_grasp_pose,
    door_key_frame,
    door_success_margins,
    door_transport,
)
from clab.tasks.door_open import task as door


class DoorOpenMDP(ArticulatedMDP):
    """Pinch the moving pull and track the expert's 45° endpoint through the swing."""

    task = "door_open"
    angle_condition = "open"
    grip_width = 2 * door.PARTS["handle"]["colliders"][0]["size"][1]
    key_frame = staticmethod(door_key_frame)
    goal_pose = staticmethod(door_goal)
    grasp_pose = staticmethod(door_grasp_pose)
    wrist_angle = staticmethod(imagined_grasp_angle)

    @staticmethod
    def grip_gaps(fixture, key, pads):
        # Only the vertical bar is pinched; touching an upper/lower return is insufficient.
        boxes = part_boxes_on("door_open", "handle", fixture[0])
        return pad_gaps_at_pose(pads, door_body_pose(*fixture), tuple(t[:1] for t in boxes))

    @staticmethod
    def hinge_margins(fixture, velocity):
        return door_success_margins(fixture[2], velocity)

    @staticmethod
    def transport(fixture):
        return door_transport(fixture[2])

    @staticmethod
    def release_margin(fixture, hand):
        bounds = hand.mesh_bounds_on_axes(*door_body_pose(*fixture))
        return door_contact_margins(*fixture, hand.collision_boxes(), bounds)["released"]
