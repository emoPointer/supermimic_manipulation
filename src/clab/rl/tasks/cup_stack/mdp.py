"""Three free cups, two ordered picks and one native-style success streak.

Use CupStackMDP(gripper, fields).reward(s, a, s1, c) for imagination.
Left rotation increments and twists use iiwa_link_0, SI, wxyz source poses.
"""

from typing import NamedTuple

import torch

from clab.cell.control import POLICY_DT
from clab.env.task import REST_ANGULAR, REST_LINEAR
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
# Radial play at release height (cup_stack.task). The expert's tighter
# arrival criterion does not include the overshoot while the pads unload.
_RELEASE_XY = 0.003
_CLOSE_WEIGHT = 0.15
_APPROACH_HEIGHT = 0.10


class Pick(NamedTuple):
    held: torch.Tensor
    placed: torch.Tensor
    distance: torch.Tensor
    second: torch.Tensor
    score: torch.Tensor
    aligned: torch.Tensor
    closure: torch.Tensor
    waypoint_error: torch.Tensor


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
    rest_linear = REST_LINEAR
    rest_angular = REST_ANGULAR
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
    def _second(self, p, r, v, pads, tcp):
        margins = self._margins(p, r, v)
        gap = _radial_face_gaps(pads, (p[:, 1], r[:, 1]), geo.profile(1, p))
        settled = (
            (margins["inside"][:, 0] > 0)
            & (margins["depth"][:, 0] >= 0)
            & (gap.amin(-1) > 0.001)
        )
        for key in ("upright", "linear_slow", "angular_slow"):
            settled &= margins[key][:, :2].amin(-1) >= 0

        # The WM can move the passive cup during lift. Insertion also rocks
        # both cups together and grazes the middle rim. While at the small
        # cup, select by containment in the taper. Only the active pick
        # uses this allowance, never the success test.
        small = geo.grasp(p[:, 2], p.new_full((p.shape[0],), cups.HEIGHT["small"]))
        axis = r[:, 0, :, 2]
        height = p[:, 1, 2] - p[:, 0, 2]
        play = (height - cups.NEST_DEPTH).relu() * geo.TAPER
        large_height = cups.HEIGHT["large"]
        contained = (
            ((tcp - small).norm(dim=-1) < _APPROACH_HEIGHT)
            & (height > 0)
            & (height < large_height)
            & (margins["inside"][:, 0] + play > 0)
            & ((axis * r[:, 1, :, 2]).sum(-1) >= geo.UPRIGHT)
            & (axis[:, 2] > 0)
            & (axis[:, :2].norm(dim=-1) * large_height < geo.RADIUS[0] - large_height * geo.TAPER)
        )
        return settled | contained

    def _pick(self, s):
        p, r, v = self._cups(s)
        (tcp, wrist), hand = self._tcp_and_hand(s)
        pads = self._pads(hand)
        second = self._second(p, r, v, pads, tcp)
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
        # Eligibility only. Optimizing pad overlap during transport can pull
        # the cup up against the fingers instead of down toward the stack.
        vertical = -wrist[:, 2, 2] >= geo.UPRIGHT
        held = (
            vertical & (distance <= 0.007) & (gap <= 0.002) & (opening >= low) & (opening <= high)
        ).to(s.dtype)

        xy = (cup[:, :2] - receiver[:, :2]).norm(dim=-1)
        depth = cup[:, 2] - receiver[:, 2] - cups.NEST_DEPTH
        release = geo.release_z(cup, receiver, p[:, 0], tcp)
        nominal = p[:, 0, 2] + geo.RIM - (grasp[:, 2] - cup[:, 2])
        dz = cup[:, 2] - torch.where(held.bool(), release, nominal).detach()
        upright = torch.minimum(rotation[:, 2, 2], r[:, 0, 2, 2])
        # Stop pushing down at the release plane. Seat depth earns credit
        # once the fingers let go, not by driving them into the large rim.
        placed = (
            self._gate(torch.where(depth > cups.DEPTH_TOL, _RELEASE_XY, cups.INSIDE_XY) - xy, 0.002)
            * self._gate(upright - geo.UPRIGHT)
            * torch.where(
                depth < -cups.MAX_PENETRATION, self._gate(depth + cups.MAX_PENETRATION, 0.002), 1.0
            )
            * self._gate(cups.RELEASE_TOL - dz.relu(), 0.002)
        )

        # Include the descent after both moving waypoints. Otherwise a
        # lateral detour can raise the waypoint toward the hand and earn credit.
        offset = tcp - grasp
        lateral = offset[:, :2].norm(dim=-1)
        angle = geo.axial_angle(wrist, top_down(torch.zeros_like(xy)))
        mismatch = (lateral / 0.04).square() + (angle / 0.35).square()
        lift = _APPROACH_HEIGHT * (1 - torch.exp(-mismatch))
        approach = lateral + (offset[:, 2] - lift).abs() + lift
        # Use the pad half-width and the grippable strip below the lip.
        # A TCP 16 mm above the grasp can already close on empty space.
        aligned = vertical & (lateral < pads[2][0, 0]) & (offset[:, 2].abs() < cups.GRIP_DEPTH)
        ready = (opening >= high) | aligned
        reach = distance_reward(approach + 0.15 * angle) * (0.25 + 0.75 * ready)
        pad = distance_reward(0.5 * (opening - high).relu())

        # The measured grip offset makes both height errors agree on a
        # rigid grasp. Split the derivative between the cup and the TCP.
        hover = 0.08 * (1 - torch.exp(-((xy - _RELEASE_XY).relu() / 0.04).square()))
        tilt = rotation[:, :2, 2].norm(dim=-1)
        rim_error = tcp[:, 2] - p[:, 0, 2] - geo.RIM
        z = 0.5 * (dz + rim_error)
        travel = xy + (z - hover).abs() + hover + height * tilt
        carry = distance_reward(travel)
        progress = ((opening - high) / 0.002).clamp(0, 1)
        soft = ((opening - low) / (high + 0.002 - low)).clamp(0, 1)
        opened = progress.detach() + (soft - soft.detach())
        seated = (1 - held) * (1 - depth.abs() / 0.025).clamp(0, 1)
        landing = 0.62 + 0.2 * opened + 0.08 * seated
        reach = held + (1 - held) * reach
        pick = (0.2 - _CLOSE_WEIGHT) * reach + held * (_CLOSE_WEIGHT + 0.2 * carry)
        score = 0.90 * second + (1 - placed.detach()) * pick + placed * landing

        # A predicted pad gap can briefly lose contact on a lifted cup.
        # Keep aiming the closed hand at the receiver in that case. This
        # grants neither a grasp nor placement nor a success witness.
        lifted = (
            (cup[:, 2] - p[:, 0, 2] > cups.DEPTH_TOL)
            & (distance < 0.025)
            & (self.state.get(s, "previous_action")[:, 6] < 0)
        )
        carrying = held.bool() | lifted
        planar = torch.where(carrying[:, None], (cup - receiver)[:, :2], offset[:, :2])
        # Lift before crossing. Otherwise a distant receiver rewards dragging
        # across the table more than lifting straight up.
        planar = torch.where((carrying & (rim_error < hover))[:, None], 0.0, planar)
        vertical_error = torch.where(carrying, rim_error - hover, offset[:, 2] - lift)
        error = torch.cat((planar, vertical_error[:, None]), -1)
        return Pick(held, placed, distance, second, score, aligned, pad * reach, error)

    def _task_reward(self, s, a, s1, c):
        with torch.no_grad():
            before = self._pick(s)
        after = self._pick(s1)
        cost = self._gripper_command_cost(a, before.held, before.placed, before.distance)
        # On the first contact step replace the endpoint's full closure
        # credit with the command-dependent one. The hold cost starts next.
        acquiring = (1 - before.held) * (1 - before.placed) * before.aligned
        grip = (1 - self._commands_open(a)) * after.closure
        close = _CLOSE_WEIGHT * acquiring * (grip - after.held)

        # Score the relative target as well as the predicted endpoint. One
        # clipped command can point down even when a 16-step rollout cannot
        # see release. Overshooting or moving away loses credit.
        offset = before.waypoint_error / self.cfg.position_scale
        step = a[:, :3].clamp(-1, 1)
        progress = offset.norm(dim=-1) - (offset + step).norm(dim=-1)
        advance = 0.2 * (1 - before.placed) * progress.clamp(-1, 1)
        return POLICY_DT * (after.score + close + advance - cost)
