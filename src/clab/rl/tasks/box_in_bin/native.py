"""Measured box_in_bin actor frame, open-hand reaching and grasp-gated transport.

Pair `BoxMeasurements(env)` with its two fingertip contact sensors. Poses use
metres and wxyz quaternions in iiwa_link_0; rotations and joints use radians.
"""

from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.task_geometry import distance_reward, grasp_angle, part_boxes
from clab.rl.tasks.box_in_bin.geometry import box_goal, box_grasp_pose, box_success_margins
from clab.rl.tasks.box_in_bin.mdp import BoxInBinMDP


class BoxMeasurements(FreeObjectMeasurements):
    """Direct box/bin actor poses, both pads contacting the box and placed-region kernels."""

    entities = ("box", "bin")
    grasp_contact = ("box", "subtree", "box")

    def __init__(self, env):
        super().__init__(env)
        self.open_width = (
            2 * float(part_boxes("box_in_bin", "box")[1][0, 1]) + BoxInBinMDP.grip_tolerance
        )

    def targets(self, env, p, r):
        box, fixture = env.scene["box"].data, env.scene["bin"].data
        grasp, target_r = box_grasp_pose(box.root_link_pos_w, box.root_link_quat_w)
        goal, _ = box_goal(fixture.root_link_pos_w)
        geometry = box_success_margins(
            box.root_link_pos_w,
            fixture.root_link_pos_w,
            fixture.root_link_quat_w,
            box.root_link_lin_vel_w,
            box.root_link_ang_vel_w,
        )
        placed = (geometry["x"] > 0) & (geometry["y"] > 0) & (geometry["height"] > 0)
        reaching = (p - grasp).norm(dim=-1) + 0.05 * grasp_angle(r, target_r)
        transport = (box.root_link_pos_w - goal).norm(dim=-1)
        return distance_reward(reaching), distance_reward(transport), placed
