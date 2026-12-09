"""Measured box_in_bin actor frame, open-hand reaching and grasp-gated transport.

Pair `BoxMeasurements(env)` with its two fingertip contact sensors. Poses use
metres and wxyz quaternions in iiwa_link_0; rotations and joints use radians.
"""

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.cell import names
from clab.control.actions import arm_term
from clab.env.task import contact_sensor
from clab.rl.kinematics import IiwaKinematics, pad_opening
from clab.rl.kuka_mdp import actor_frame, matrix_to_six, six_to_matrix
from clab.rl.task_geometry import distance_reward, grasp_angle, part_boxes
from clab.rl.tasks.box_in_bin.geometry import box_goal, box_grasp_pose, box_success_margins
from clab.rl.tasks.box_in_bin.mdp import BoxInBinMDP


def _actor_rotation(quat):
    return six_to_matrix(matrix_to_six(matrix_from_quat(quat)))


class BoxMeasurements:
    """Compiled addresses for measured TCP, gripper and native box manipulation signals."""

    pose_noise = (0.001,) * 3 + (0.005,) * 3
    noise = pose_noise + (0.0,) * 7 + (0.001,) * 8 + pose_noise * 3

    @staticmethod
    def sensors():
        return tuple(
            contact_sensor(f"{side}_grasp", ("robot", f"gripper_{side}_pad"), ("box", "box"))
            for side in ("left", "right")
        )

    def __init__(self, env):
        m = env.sim.mj_model
        self.site = m.site("robot/" + names.TCP_SITE).id
        self.tendon = m.tendon("robot/" + names.GRIPPER_TENDON).id
        pads = [
            m.geom(f"robot/gripper_{side}_pad{i}").id for side in ("right", "left") for i in (1, 2)
        ]
        self.pads = torch.tensor(pads, device=env.device)
        self.pad_sizes = torch.as_tensor(m.geom_size[pads], device=env.device, dtype=torch.float32)
        self.width = 2 * float(part_boxes("box_in_bin", "box")[1][0, 1])
        self.step = -1
        self.dense = None

    def measured_tcp(self, env):
        return env.sim.data.site_xpos[:, self.site], env.sim.data.site_xmat[:, self.site].reshape(
            -1, 3, 3
        )

    def opening(self, env):
        data = env.sim.data
        return pad_opening(
            data.geom_xpos[:, self.pads],
            data.geom_xmat[:, self.pads].reshape(-1, 4, 3, 3),
            self.pad_sizes,
        )

    def observation(self, env):
        box, fixture = env.scene["box"].data, env.scene["bin"].data
        arm = arm_term(env)
        q = arm.joint_state()[0]
        # At a half turn tiny roundoff changes the sign of the principal rotation vector.
        # Use measured-joint FK and the same two measured object/fixture axes stored in replay.
        box_quat = env.sim.data.qpos[:, box.indexing.free_joint_q_adr[3:7]]
        return actor_frame(
            box.root_link_pos_w,
            _actor_rotation(box_quat),
            fixture.root_link_pos_w,
            _actor_rotation(fixture.root_link_quat_w),
            arm.raw_action,
            q,
            env.sim.data.ten_length[:, self.tendon, None],
            env.sim.data.site_xpos[:, self.site],
            IiwaKinematics.tcp_pose(q)[1],
        )

    def manipulation(self, env):
        if self.step == env.common_step_counter:
            return self.dense
        box, fixture = env.scene["box"].data, env.scene["bin"].data
        p, r = self.measured_tcp(env)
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
        grasped = env.scene["left_grasp"].data.found.flatten(1).any(1) & env.scene[
            "right_grasp"
        ].data.found.flatten(1).any(1)
        open_hand = self.opening(env) >= self.width + BoxInBinMDP.grip_tolerance
        reaching = (p - grasp).norm(dim=-1) + 0.05 * grasp_angle(r, target_r)
        transport = (box.root_link_pos_w - goal).norm(dim=-1)
        self.dense = (
            distance_reward(reaching) * (open_hand | grasped) * ~placed,
            distance_reward(transport) * (grasped | placed),
        )
        self.step = env.common_step_counter
        return self.dense
