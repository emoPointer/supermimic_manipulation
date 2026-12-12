"""Three free cups, two ordered picks and one native-style success streak.

Use CupStackMDP(gripper, fields).reward(s, a, s1, c) for imagination.
Left rotation increments and twists use iiwa_link_0, SI, wxyz source poses.
"""

from typing import NamedTuple

import torch

from clab.cell.control import POLICY_DT
from clab.expert import top_down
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
from clab.rl.task_geometry import _radial_face_gaps, distance_reward
from clab.rl.tasks.cup_stack import geometry as geo
from clab.tasks.cup_stack import task as cups
from clab.tasks.cup_stack.task import CUPS, TASK

_HORIZON = round(TASK.horizon_s / POLICY_DT)
_FREE = tuple(
    (key.replace("object", body), width) for body in CUPS for key, width in _OBJECT_FIELDS
)
_PREDICTED = _ROBOT_FIELDS + _FREE + _CONTROLLER_FIELDS


class Pick(NamedTuple):
    held: torch.Tensor
    placed: torch.Tensor
    distance: torch.Tensor
    second: torch.Tensor
    score: torch.Tensor


class CupStackMDP(FreeObjectMDP):
    task = "cup_stack"
    frame_dim = 78
    obs_dim = 5 * frame_dim
    state = Fields(_PREDICTED + _ANALYTIC_FIELDS + _BOOKKEEPING)
    delta = Fields((k, 3 if k.endswith("_rotation") else w) for k, w in _PREDICTED)
    state_dim = state.size
    delta_dim = delta.size
    strict_margins = ("inside", "released")
    gate_widths = {"linear_slow": 0.01, "angular_slow": 0.1}
    early_release_penalty = 0.5
    hold_cost = 0.2
    # Lift, hover and lower on seeds 0..3: 65.12–65.46 and 56.12–56.31 mm.
    held_band = {"middle": (0.063, 0.067), "small": (0.054, 0.058)}

    def __init__(self, gripper, context_fields, *, max_steps=_HORIZON, **settings):
        super().__init__(gripper, context_fields, max_steps=max_steps, **settings)
        for name in CUPS:
            for field in ("position", "rotation"):
                self.error_floor[self.delta.slices[f"{name}_{field}"]] = 1e-3

    @staticmethod
    def _split(x, layout):
        start = layout.slices["large_position"].start
        end = layout.slices["q_des"].start
        bodies = x[..., start:end].unflatten(-1, (len(CUPS), -1))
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

    def _cups(self, s):
        p, r, v = self._split(s, self.state)[1].split((3, 6, 6), -1)
        return p, six_to_matrix(r), v

    def _actor_poses(self, s, c):
        p, r, _ = self._cups(s)
        return p[:, 1], r[:, 1], p[:, 0], r[:, 0]

    def _observe_at_tcp(self, s, c, tcp):
        frame = super()._observe_at_tcp(s, c, tcp)
        p, r, _ = self._cups(s)
        extra = geo.small_frame(p[:, 2], r[:, 2], p[:, 1], r[:, 1], p[:, 0], r[:, 0], *tcp)
        return torch.cat((frame, extra), -1)

    def _margins(self, p, r, v):
        offset = p[:, 1:] - p[:, :-1]
        depth = offset[..., 2] - cups.NEST_DEPTH
        return dict(
            inside=cups.INSIDE_XY - offset[..., :2].norm(dim=-1),
            depth=torch.minimum(cups.DEPTH_TOL - depth, depth + cups.MAX_PENETRATION),
            upright=r[..., 2, 2] - geo.UPRIGHT,
            linear_slow=self.rest_linear - v[..., :3].norm(dim=-1),
            angular_slow=self.rest_angular - v[..., 3:].norm(dim=-1),
        )

    def candidate_margins(self, s, c):
        p, r, v = self._cups(s)
        margins = self._margins(p, r, v)
        margins["released"] = geo.clearance(self._hand(s), p, r) - 0.001
        return {name: values.amin(-1) for name, values in margins.items()}

    @torch.no_grad()
    def _second(self, p, r, v, pads):
        margins = self._margins(p, r, v)
        settled = (margins["inside"][:, 0] > 0) & (margins["depth"][:, 0] >= 0)
        for key in ("upright", "linear_slow", "angular_slow"):
            settled &= margins[key][:, :2].amin(-1) >= 0
        # Opening alone is ambiguous once the fingers close around the small cup.
        gap = _radial_face_gaps(pads, (p[:, 1], r[:, 1]), geo.profile(1, p))
        return settled & (gap.amin(-1) > 0.001)

    def _pick(self, s):
        p, r, v = self._cups(s)
        (tcp, wrist), hand = self._tcp_and_hand(s)
        pads = self._pads(hand)
        second = self._second(p, r, v, pads)
        cup = torch.where(second[:, None], p[:, 2], p[:, 1])
        receiver = torch.where(second[:, None], p[:, 1], p[:, 0])
        rotation = torch.where(second[:, None, None], r[:, 2], r[:, 1])
        height = torch.where(second, cups.HEIGHT["small"], cups.HEIGHT["middle"])
        grasp = geo.grasp(cup, height)
        opening = self.gripper.opening(hand)
        low, high = (
            torch.where(second, b, a)
            for a, b in zip(self.held_band["middle"], self.held_band["small"], strict=True)
        )
        # Each jaw must reach the opposite side of the upper wall. Reject a
        # tangential pinch and a deep grip that would trap the fingers at release.
        rim = torch.where(second, geo.RADIUS[2], geo.RADIUS[1])
        profile = (
            torch.stack((height - cups.GRIP_DEPTH, height), -1),
            torch.stack((rim - 0.001, rim), -1),
        )
        gaps = _radial_face_gaps(pads, (cup, rotation), tuple(x[:, None, None] for x in profile))
        gap = gaps.reshape(-1, 2, 2).amin(-1).amax(-1)
        distance = (tcp - grasp).norm(dim=-1)
        centred = self._gate(0.007 - distance, 0.002) * self._gate(-wrist[:, 2, 2] - geo.UPRIGHT)
        held = centred * self._gate(0.002 - gap, 0.002) * self._closed_on_object(opening, high)
        held = held * self._gate(opening - low, 0.002)

        xy = (cup[:, :2] - receiver[:, :2]).norm(dim=-1)
        depth = cup[:, 2] - receiver[:, 2] - cups.NEST_DEPTH
        # goal_in uses the measured grip offset. Once released, do not let
        # wrist withdrawal take the falling cup back out of the scoring band.
        release = geo.release_z(cup, receiver, p[:, 0], tcp)
        nominal = p[:, 0, 2] + geo.RIM - (grasp[:, 2] - cup[:, 2])
        target = torch.where(held.bool(), release, nominal).detach()
        dz = target - cup[:, 2]
        upright = torch.minimum(rotation[:, 2, 2], r[:, 0, 2, 2])
        placed = (
            self._gate(
                torch.where(depth > cups.DEPTH_TOL, cups.RELEASE_TOL, cups.INSIDE_XY) - xy, 0.002
            )
            * self._gate(upright - geo.UPRIGHT)
            * torch.where(
                depth < -cups.MAX_PENETRATION, self._gate(depth + cups.MAX_PENETRATION, 0.002), 1.0
            )
            * self._gate(dz + cups.RELEASE_TOL, 0.002)
        )

        reach = self._approach_reaching(
            tcp,
            wrist,
            grasp,
            top_down(torch.zeros_like(xy)),
            self._gate(opening - high, 0.002),
            held,
            placed.detach(),
            clearance=0.10,
            angle_fn=geo.axial_angle,
            closing=distance < 0.025,
        )
        # Carry 80 mm above release until centred. Include the descent still
        # to come so reaching the hover cannot beat lowering into the cup.
        travel = xy + (dz + 0.08).abs() + 0.08
        carry = distance_reward(torch.where(xy > 0.008, travel, xy + dz.abs()))
        progress = ((opening - high) / 0.002).clamp(0, 1)
        soft = ((opening - low) / (high + 0.002 - low)).clamp(0, 1)
        opened = progress.detach() + (soft - soft.detach())
        # A completed round banks 0.90/s. Even a closed release (0.62 - 0.20)
        # beats a perfect carry (0.40), and descent keeps paying after contact loss.
        landing = 0.62 + 0.2 * opened + 0.08 * (1 - depth.abs() / 0.025).clamp(0, 1)
        score = (
            0.90 * second + 0.2 * (reach + held * (1 - placed.detach()) * carry) + placed * landing
        )
        return Pick(held, placed, distance, second, score)

    def _task_reward(self, s, a, s1, c):
        with torch.no_grad():
            before = self._pick(s)
        cost = self._gripper_command_cost(a, before.held, before.placed, before.distance)
        return POLICY_DT * (self._pick(s1).score - cost)
