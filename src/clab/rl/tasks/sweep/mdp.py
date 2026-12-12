"""Predict four free bodies and imagine grasping a broom and sweeping three cubes.

Use SweepMDP(gripper, fields).reward(s, a, s1, c) for imagination only.
Positions and left rotation increments are in iiwa_link_0, metres and radians.
"""

import torch

from clab.cell.control import POLICY_DT
from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.kinematics import _rotation_from_vector
from clab.rl.kuka_mdp import (
    _ANALYTIC_FIELDS,
    _BOOKKEEPING,
    _CONTROLLER_FIELDS,
    _OBJECT_FIELDS,
    _ROBOT_FIELDS,
    Fields,
    matrix_to_six,
    rotation_vector,
    six_to_matrix,
)
from clab.rl.tasks.sweep import geometry as geo
from clab.tasks.sweep.task import CUBES, TASK

_HORIZON = round(TASK.horizon_s / POLICY_DT)
_BODIES = ("object", *CUBES)
_FREE = tuple(
    (key.replace("object", body), width) for body in _BODIES for key, width in _OBJECT_FIELDS
)
_PREDICTED = _ROBOT_FIELDS + _FREE + _CONTROLLER_FIELDS


class SweepMDP(FreeObjectMDP):
    task = "sweep"
    frame_dim = 105
    obs_dim = 5 * frame_dim
    state = Fields(_PREDICTED + _ANALYTIC_FIELDS + _BOOKKEEPING)
    delta = Fields((k, 3 if k.endswith("_rotation") else w) for k, w in _PREDICTED)
    state_dim = state.size
    delta_dim = delta.size
    strict_margins = ("broom_clear", "hand_clear")
    gate_widths = {"linear_slow": 0.01, "angular_slow": 0.1}
    early_release_penalty = 0.5
    hold_cost = 0.0
    placed_weight = 0.5
    held_band = (0.023, 0.027)  # 25 mm square handle plus pad compression tolerance

    def __init__(self, gripper, context_fields, *, max_steps=_HORIZON, **settings):
        super().__init__(gripper, context_fields, max_steps=max_steps, **settings)
        for name in CUBES:
            for field in ("position", "rotation"):
                self.error_floor[self.delta.slices[f"{name}_{field}"]] = 1e-3

    @staticmethod
    def _split(x, layout):
        start = layout.slices["object_position"].start
        end = layout.slices["q_des"].start
        bodies = x[..., start:end].unflatten(-1, (len(_BODIES), -1))
        return x[..., :start], bodies, x[..., end : layout.slices["command_velocity"].stop]

    def targets(self, s, s1):
        robot, bodies, ctrl = self._split(s, self.state)
        robot1, bodies1, ctrl1 = self._split(s1, self.state)
        p, r, v = bodies.split((3, 6, 6), -1)
        p1, r1, v1 = bodies1.split((3, 6, 6), -1)
        turn = rotation_vector(six_to_matrix(r1) @ six_to_matrix(r).mT)
        delta = torch.cat((p1 - p, turn, v1 - v), -1)
        return torch.cat((robot1 - robot, delta.flatten(-2), ctrl1 - ctrl), -1)

    def _integrate_plant(self, s, delta):
        robot, bodies, ctrl = self._split(s, self.state)
        dq, increments, dc = self._split(delta, self.delta)
        p, r, v = bodies.split((3, 6, 6), -1)
        dp, turn, dv = increments.split((3, 3, 6), -1)
        rotation = _rotation_from_vector(turn) @ six_to_matrix(r)
        post = torch.cat((p + dp, matrix_to_six(rotation), v + dv), -1)
        return torch.cat((robot + dq, post.flatten(-2), ctrl + dc), -1)

    def _cubes(self, s):
        cubes = self._split(s, self.state)[1][:, 1:]
        p, r, v = cubes.split((3, 6, 6), -1)
        return p, six_to_matrix(r), v

    def _observe_at_tcp(self, s, c, tcp):
        frame = super()._observe_at_tcp(s, c, tcp)
        relative = geo.cube_frame(*self._cubes(s)[:2], *self._actor_poses(s, c))
        return torch.cat((frame, relative), -1)

    def candidate_margins(self, s, c):
        broom, rotation, square, axes = self._actor_poses(s, c)
        cubes, rotations, v = self._cubes(s)
        inside, table = geo.placement(cubes, rotations, square, axes)
        tool, hand = geo.clearance(self._hand(s), broom, rotation, cubes, rotations)
        return dict(
            inside=inside.amin(-1),
            on_table=table.amin(-1),
            linear_slow=self.rest_linear - v[..., :3].norm(dim=-1).amax(-1),
            angular_slow=self.rest_angular - v[..., 3:].norm(dim=-1).amax(-1),
            broom_clear=tool,
            hand_clear=hand,
        )

    def _pose(self, s, c):
        return self._actor_poses(s, c)

    def _grasp_from_hand(self, pose, hand):
        opening = self.gripper.opening(hand)
        material, between = geo.handle_grasp(self._pads(hand), *pose[:2])
        return material * self._closed_on_object(opening, self.held_band[1]), opening, between

    @staticmethod
    def _aligned(tcp, grasp, between):
        return ((tcp - grasp).norm(dim=-1) < 0.025) & (between > 0.5)

    def _command_cost_before(self, s, a, c):
        with torch.no_grad():
            pose = self._pose(s, c)
            (tcp, _), hand = self._tcp_and_hand(s)
            held, _, between = self._grasp_from_hand(pose, hand)
            aligned = self._aligned(tcp, geo.grasp_pose(*pose[:2])[0], between)
        # The expert keeps the tool in hand even after the last stroke.
        return self.early_release_penalty * held * self._commands_open(a) + (
            0.2 * (1 - held) * ~aligned * self._commands_closed(a)
        )

    def _task_reward(self, s, a, s1, c):
        pose = self._pose(s1, c)
        broom, rotation, square, axes = pose
        (tcp, wrist), hand = self._tcp_and_hand(s1)
        grasp, target = geo.grasp_pose(broom, rotation)
        held, opening, between = self._grasp_from_hand(pose, hand)
        reach = self._approach_reaching(
            tcp,
            wrist,
            grasp,
            target,
            self._gate(opening - self.held_band[1], 0.002),
            held,
            torch.zeros_like(held),
            closing=self._aligned(tcp, grasp, between),
        )
        cubes, rotations, _ = self._cubes(s1)
        inside, table = geo.placement(cubes, rotations, square, axes)
        swept = self._gate(inside, 0.005) * self._gate(table, 0.003)
        # A change of target can lose at most half of one cube's entry bonus.
        transport = geo.progress(cubes, square) + swept.sum(-1)
        guide = geo.guidance(broom, cubes, square, inside)
        return POLICY_DT * (
            0.2 * (reach + held * (transport + 0.5 * guide))
            + self.placed_weight * swept.prod(-1)
            - self._command_cost_before(s, a, c)
        )
