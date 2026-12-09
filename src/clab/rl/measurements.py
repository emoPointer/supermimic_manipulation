"""Read the native TCP, gripper contacts and task poses used by the KUKA training env.

A task's measurements.observation(env) is one clean actor frame. Its
manipulation(env) returns measured reaching and transport. Positions are
metres in iiwa_link_0, angles are radians, and entity quaternions are wxyz.
"""

import torch
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.cell import names
from clab.control.actions import arm_term
from clab.rl.kinematics import pad_opening
from clab.rl.kuka_mdp import actor_frame
from clab.rl.task_geometry import distance_reward, grasp_angle


class NativeMeasurements:
    pose_noise = (0.001,) * 3 + (0.005,) * 6
    noise = pose_noise + (0.0,) * 7 + (0.001,) * 8 + pose_noise * 3

    @classmethod
    def sensors(cls):
        entity, mode, target = cls.grasp_contact
        return tuple(
            ContactSensorCfg(
                name=f"{side}_grasp",
                primary=ContactMatch(mode="subtree", pattern=f"gripper_{side}_pad", entity="robot"),
                secondary=ContactMatch(mode=mode, pattern=target, entity=entity),
                fields=("found",),
                reduce="none",
                num_slots=1,
            )
            for side in ("left", "right")
        )

    def __init__(self, env):
        model = env.sim.mj_model
        self.site = model.site("robot/" + names.TCP_SITE).id
        self.tendon = model.tendon("robot/" + names.GRIPPER_TENDON).id
        pads = [
            model.geom(f"robot/gripper_{side}_pad{i}").id
            for side in ("right", "left")
            for i in (1, 2)
        ]
        self.pads = torch.tensor(pads, device=env.device)
        self.pad_sizes = torch.as_tensor(
            model.geom_size[pads], device=env.device, dtype=torch.float32
        )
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
        arm = arm_term(env)
        return actor_frame(
            *self.actor_poses(env),
            arm.raw_action,
            arm.joint_state()[0],
            env.sim.data.ten_length[:, self.tendon, None],
            *self.measured_tcp(env),
        )

    def manipulation(self, env):
        if self.step != env.common_step_counter:
            reach, carry, placed = self.targets(env, *self.measured_tcp(env))
            grasped = env.scene["left_grasp"].data.found.flatten(1).any(1) & env.scene[
                "right_grasp"
            ].data.found.flatten(1).any(1)
            open_hand = self.opening(env) >= self.open_width
            self.dense = reach * (open_hand | grasped) * ~placed, carry * (grasped | placed)
            self.step = env.common_step_counter
        return self.dense


class FreeObjectMeasurements(NativeMeasurements):
    def pose(self, env):
        obj, fixture = (env.scene[name].data for name in self.entities)
        return (
            obj.root_link_pos_w,
            obj.root_link_quat_w,
            fixture.root_link_pos_w,
            fixture.root_link_quat_w,
        )

    def actor_poses(self, env):
        obj, quat, fixture, fixture_quat = self.pose(env)
        return obj, matrix_from_quat(quat), fixture, matrix_from_quat(fixture_quat)

    def targets(self, env, tcp, tcp_rotation):
        pose = self.pose(env)
        grasp, grasp_rotation = self.mdp._grasp_target(pose)
        goal, _ = self.mdp._goal(pose)
        distance = (tcp - grasp).norm(dim=-1) + 0.05 * grasp_angle(tcp_rotation, grasp_rotation)
        transport = self.mdp._transport_distance(pose, goal, tcp)
        return (
            distance_reward(distance),
            distance_reward(transport),
            self.mdp._landing(pose, goal).bool(),
        )


class HingeMeasurements(NativeMeasurements):
    def targets(self, env, tcp, tcp_rotation):
        body = env.scene[self.entity].data
        fixture = body.root_link_pos_w, body.root_link_quat_w, body.joint_pos[:, 0]
        grasp, rotation = self.mdp.grasp_pose(*fixture)
        distance = (tcp - grasp).norm(dim=-1) + 0.05 * self.mdp.wrist_angle(tcp_rotation, rotation)
        placed = (
            self.mdp.hinge_margins(fixture, body.joint_vel[:, 0])[self.mdp.angle_condition] >= 0
        )
        return distance_reward(distance), self.mdp.transport(fixture), placed
