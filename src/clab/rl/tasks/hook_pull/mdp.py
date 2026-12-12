"""Imagine grasping the L hook and pulling the cube clear of the arch.

Use HookPullMDP(gripper, fields).observe(s, c) for one 78-value frame.
Rotations use matrix columns, increments are base-frame rotation vectors
in radians. Positions are in iiwa_link_0, metres. Real success is native.
"""

import torch

from clab.cell.control import POLICY_DT
from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.kinematics import _rotation_from_vector
from clab.rl.kuka_mdp import (
    _ANALYTIC_FIELDS,
    _BOOKKEEPING,
    PREDICTED_FIELDS,
    Fields,
    KukaMDP,
    matrix_to_six,
    rotation_vector,
    six_to_matrix,
)
from clab.rl.task_geometry import straight_through_gate
from clab.rl.tasks.hook_pull import geometry as geo
from clab.tasks.hook_pull import task as native

_CUBE = (("cube_position", 3), ("cube_rotation", 6), ("cube_velocity", 6))
_PREDICTED = PREDICTED_FIELDS + _CUBE
_HORIZON = round(native.TASK.horizon_s / POLICY_DT)


class HookPullMDP(FreeObjectMDP):
    task = "hook_pull"
    frame_dim = 78
    obs_dim = 5 * frame_dim
    state = Fields(_PREDICTED + _ANALYTIC_FIELDS + _BOOKKEEPING)
    delta = Fields((name, 3 if name.endswith("_rotation") else width) for name, width in _PREDICTED)
    state_dim = state.size
    delta_dim = delta.size
    early_release_penalty = 0.5
    hold_cost = 0.0
    placed_weight = 0.5
    held_band = (0.021, 0.029)
    strict_margins = ("outside", "target", "on_table", "released")
    gate_widths = {"linear_slow": 0.01, "angular_slow": 0.1}

    def __init__(self, gripper, context_fields, *, max_steps=_HORIZON, **settings):
        super().__init__(gripper, context_fields, max_steps=max_steps, **settings)
        for name in ("cube_position", "cube_rotation"):
            self.error_floor[self.delta.slices[name]] = 1e-3

    def targets(self, s, s1):
        g = self.state.get
        old = six_to_matrix(g(s, "cube_rotation"))
        new = six_to_matrix(g(s1, "cube_rotation"))
        return torch.cat(
            (
                super().targets(s, s1),
                g(s1, "cube_position") - g(s, "cube_position"),
                rotation_vector(new @ old.mT),
                g(s1, "cube_velocity") - g(s, "cube_velocity"),
            ),
            -1,
        )

    def _integrate_plant(self, s, delta):
        g, d = self.state.get, self.delta.get
        rotation = _rotation_from_vector(d(delta, "cube_rotation")) @ six_to_matrix(
            g(s, "cube_rotation")
        )
        return torch.cat(
            (
                super()._integrate_plant(s, delta[..., : KukaMDP.delta_dim]),
                g(s, "cube_position") + d(delta, "cube_position"),
                matrix_to_six(rotation),
                g(s, "cube_velocity") + d(delta, "cube_velocity"),
            ),
            -1,
        )

    def _cube(self, s):
        return self.state.get(s, "cube_position"), six_to_matrix(self.state.get(s, "cube_rotation"))

    def _observe_at_tcp(self, s, c, tcp):
        frame = super()._observe_at_tcp(s, c, tcp)
        return geo.cube_frame(frame, self._actor_poses(s, c), tcp, *self._cube(s))

    def candidate_margins(self, s, c):
        cube, rotation = self._cube(s)
        local = geo.arch_xy(cube, *self._actor_poses(s, c)[2:])
        outside, target, table = geo.placement(cube, local).unbind(-1)
        velocity = self.state.get(s, "cube_velocity")
        return {
            "outside": outside,
            "target": target,
            "on_table": table,
            "linear_slow": self.rest_linear - velocity[:, :3].norm(dim=-1),
            "angular_slow": self.rest_angular - velocity[:, 3:].norm(dim=-1),
            "released": geo.cube_clearance(self._hand(s), cube, rotation),
        }

    def _pose(self, s, c):
        # Keep the shaft and the grip collider in matrix coordinates throughout.
        return self._actor_poses(s, c)

    def _grasp_from_hand(self, pose, hand):
        opening = self.gripper.opening(hand)
        contact, between = geo.grip_contact(self._pads(hand), *pose[:2])
        return contact * self._closed_on_object(opening, self.held_band[1]), opening, between

    @staticmethod
    def _ready(tcp, grasp, between):
        return ((tcp - grasp).norm(dim=-1) < 0.025) & (between > 0.5)

    def _command_cost_before(self, s, a, c):
        with torch.no_grad():
            poses = self._actor_poses(s, c)
            (tcp, _), hand = self._tcp_and_hand(s)
            held, _, between = self._grasp_from_hand(poses, hand)
            cube = self.state.get(s, "cube_position")
            placed = (geo.placement(cube, geo.arch_xy(cube, *poses[2:])) > 0).all(-1)
            grasp, _ = geo.grasp_pose(*poses[:2])
            approach = ~self._ready(tcp, grasp, between) & (held < 0.5) & ~placed
        # Only the cube must be released. A continued pinch is free after pulling.
        return (
            self.early_release_penalty * held * ~placed * self._commands_open(a)
            + 0.2 * approach * self._commands_closed(a)
        )

    def _task_reward(self, s, a, s1, c):
        poses = self._actor_poses(s1, c)
        cube, rotation = self._cube(s1)
        local = geo.arch_xy(cube, *poses[2:])
        margins = geo.placement(cube, local)
        placed = straight_through_gate(margins > 0, margins, 0.005).prod(-1)
        pulled = placed.detach()
        (tcp, wrist), hand = self._tcp_and_hand(s1)
        held, opening, between = self._grasp_from_hand(poses, hand)
        grasp, target = geo.grasp_pose(*poses[:2])
        reach = self._approach_reaching(
            tcp,
            wrist,
            grasp,
            target,
            self._gate(opening - self.held_band[1], 0.002),
            held,
            pulled,
            closing=self._ready(tcp, grasp, between),
        )
        guide = geo.tool_progress(poses, rotation, local, pulled.bool())
        carry = (pulled + (1 - pulled) * held) * (guide + geo.cube_progress(cube, local))
        return POLICY_DT * (
            0.2 * (reach + carry) + self.placed_weight * placed - self._command_cost_before(s, a, c)
        )
