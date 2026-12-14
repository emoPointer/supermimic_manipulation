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
from clab.rl.kinematics import _rotation_from_vector, spring_load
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
_GRASP_TOL = 0.007


class Pick(NamedTuple):
    held: torch.Tensor
    placed: torch.Tensor
    distance: torch.Tensor
    second: torch.Tensor
    score: torch.Tensor
    aligned: torch.Tensor
    closure: torch.Tensor
    waypoint_error: torch.Tensor
    carrying: torch.Tensor
    opening: torch.Tensor
    tcp: torch.Tensor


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

    def integrate_command(self, s, delta, a, new, tendon):
        """Enforce the pinch constraints on the predicted increment."""
        post = super().integrate_command(s, delta, a, new, tendon)
        g = self.state.get
        pose0, hand0 = self._tcp_and_hand(s)
        tcp0, wrist0 = pose0
        (tcp, wrist), hand = self._tcp_and_hand(post)
        with torch.no_grad():
            pre = self._pick_at(s, pose0, hand0)
            width = pre.opening
            predicted = self.gripper.opening(hand)
            # Only project a crossing. An already empty closed hand, a
            # tilted cup or a missed approach must not turn into a grasp.
            closing = (tendon[:, 0] > 0) & (tendon[:, 0] >= g(s, "gripper_target")[:, 0])
            low, high = self._band_limits(pre.second)
            stop = (low + high) / 2
            contact = closing & (width >= low) & (predicted <= high)
            contact &= (pre.held.bool() | pre.aligned) & (-wrist[:, 2, 2] >= geo.UPRIGHT)
            impact = contact & (predicted < low)
            fraction = ((width - stop) / (width - predicted).clamp_min(1e-6)).clamp(0, 1)
        # Inelastic impact. Interpolate all linkage angles together and
        # keep the commanded tendon target, including the remaining preload.
        q = g(s, "gripper_q") + fraction[:, None] * self.delta.get(delta, "gripper_q")
        fingers = torch.cat((q, torch.zeros_like(q)), -1)
        i = self.state.slices["gripper_q"].start
        j = self.state.slices["gripper_dq"].stop
        result = post.clone()
        result[:, i:j] = torch.where(impact[:, None], fingers, post[:, i:j])

        # On a centred flying grasp the strip slips less than 0.1 mm
        # per policy step. Leave eccentric grips free to slide and rock.
        stable = contact & pre.held.bool() & (pre.distance <= _GRASP_TOL)
        turn = wrist @ wrist0.mT
        for index, name in enumerate(CUPS[1:], 1):
            centre = cups.HEIGHT[name] - 0.5 * cups.GRIP_DEPTH
            p = g(s, name + "_position")
            axis = six_to_matrix(g(s, name + "_rotation"))[:, :, 2]
            axis1 = six_to_matrix(g(post, name + "_rotation"))[:, :, 2]
            relative = p + centre * axis - tcp0
            target = tcp + (turn @ relative.unsqueeze(-1)).squeeze(-1) - centre * axis1
            error = g(post, name + "_position") - target
            carried = stable & (pre.second == (name == "small"))
            # Near the stack a rim strike can slide even a centred grip.
            # Keep a pad's clearance above the rim for the impact and rebound.
            offset = p - g(s, "large_position")
            outside = offset[:, :2].norm(dim=-1) > geo.RADIUS[0] + geo.RADIUS[index]
            carried &= (offset[:, 2] > cups.DEPTH_TOL) & (outside | (offset[:, 2] > geo.RIM))
            carried &= (axis1[:, 2] >= geo.UPRIGHT) & (error.norm(dim=-1) < _GRASP_TOL)
            slip = error - error.clamp(-0.0001, 0.0001)
            g(result, name + "_position").sub_(carried[:, None] * slip)
        return result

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

    def _band_limits(self, second):
        return tuple(
            torch.where(second, b, a)
            for a, b in zip(self.held_band["middle"], self.held_band["small"], strict=True)
        )

    def _pick(self, s):
        return self._pick_at(s, *self._tcp_and_hand(s))

    def _pick_at(self, s, pose, hand):
        p, r, v = self._cups(s)
        tcp, wrist = pose
        pads = self._pads(hand)
        second = self._second(p, r, v, pads, tcp)
        cup = torch.where(second[:, None], p[:, 2], p[:, 1])
        receiver = torch.where(second[:, None], p[:, 1], p[:, 0])
        rotation = torch.where(second[:, None, None], r[:, 2], r[:, 1])
        height = torch.where(second, cups.HEIGHT["small"], cups.HEIGHT["middle"])
        grasp = geo.grasp(cup, height)
        opening = self.gripper.opening(hand)
        low, high = self._band_limits(second)
        # Each jaw must reach the opposite side of the upper wall.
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
        # A tilted cup swings about its pinched rim, not its base. Away
        # from the nominal grasp require preload and both faces at the
        # wall, with the strip still within the finite pad width.
        centre = cup + (height - 0.5 * cups.GRIP_DEPTH)[:, None] * rotation[:, :, 2]
        local = (wrist.mT @ (centre - tcp).unsqueeze(-1)).squeeze(-1)
        loaded = self.state.get(s, "gripper_target") > self.gripper.driver_angle(
            self.state.get(s, "gripper_q")
        )
        # A sub-millimetre graze at the pad bottom can be single-sided.
        overlap = cups.PAD_BELOW_TCP + 0.5 * cups.GRIP_DEPTH - local[:, 2]
        pinched = (
            loaded[:, 0] & (gap <= 0.0005) & (local[:, 0].abs() < pads[2][0, 0])
            & (local[:, 2] > 0) & (overlap > 0.001)
        )
        near = (distance <= _GRASP_TOL) & (gap <= 0.002)
        held = (vertical & (near | pinched) & (opening >= low) & (opening <= high)).to(s.dtype)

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
        # Start centred. Servo oscillation can briefly take the wrist
        # outside the radial play during closure, before either pad hits.
        closing = loaded[:, 0] & (opening > high) & (self.state.get(s, "previous_action")[:, 6] < 0)
        centred = (lateral < _RELEASE_XY) | (closing & (distance <= _GRASP_TOL))
        aligned = (
            vertical & centred & (offset[:, 2].abs() < _GRASP_TOL)
            & (opening >= low) & (rotation[:, 2, 2] >= geo.UPRIGHT)
        )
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
            & (opening >= low)
            & (opening <= high)
            & (self.state.get(s, "previous_action")[:, 6] < 0)
        )
        carrying = held.bool() | lifted
        planar = torch.where(carrying[:, None], (cup - receiver)[:, :2], offset[:, :2])
        # Lift before crossing, blending over the last command length.
        # The servo may stop just short of the nominal hover plane.
        clear = (1 + (rim_error - hover) / self.cfg.position_scale).clamp(0, 1)
        planar = planar * torch.where(carrying, clear, 1.0)[:, None]
        descent = torch.where(aligned, offset[:, 2], offset[:, 2] - lift)
        # Descending diagonally can hit the outer rim. Centre a pinched
        # cup first. A lost contact makes the predicted axis unreliable,
        # so keep the height target without using that axis as a veto.
        down = (rim_error - hover).relu()
        lower = down / (1 + held * (xy / _RELEASE_XY).pow(4)) - (hover - rim_error).relu()
        vertical_error = torch.where(carrying, lower, descent)
        error = torch.cat((planar, vertical_error[:, None]), -1)
        return Pick(
            held, placed, distance, second, score, aligned, pad * reach, error, carrying, opening, tcp
        )

    def _task_reward(self, s, a, s1, c):
        pose, hand = self._tcp_and_hand(s)
        with torch.no_grad():
            before = self._pick_at(s, pose, hand)
            load = spring_load(
                self.state.get(s, "arm_q"), self.state.get(s, "q_des"), self.state.get(s, "qdot_des")
            ).amax(-1)
        after = self._pick(s1)
        carrying = before.carrying.to(s.dtype)
        cost = self._gripper_command_cost(a, carrying, before.placed, before.distance)
        # On the first contact step replace the endpoint's full closure
        # credit with the command-dependent one. The hold cost starts next.
        acquiring = (1 - carrying) * (1 - before.placed) * before.aligned
        opened = self._commands_open(a)
        grip = (1 - opened) * after.closure
        close = _CLOSE_WEIGHT * acquiring * (grip - after.held)
        cost = cost + 0.2 * acquiring * opened

        # Score the relative target as well as the predicted endpoint. One
        # clipped command can point down even when a 16-step rollout cannot
        # see release. Overshooting or moving away loses credit.
        error = before.waypoint_error
        offset = error / self.cfg.position_scale
        offset = torch.where(
            before.carrying[:, None], offset / offset.norm(dim=-1, keepdim=True).clamp_min(1), offset
        )
        step = a[:, :3].clamp(-1, 1)
        residual = (offset + step).norm(dim=-1)
        progress = (offset.norm(dim=-1) - residual).clamp(-1, 1)
        # A perfectly aimed command can still stall or reverse under load.
        # Measure the TCP movement toward the same fixed waypoint, in
        # units of one nominal policy step, without paying for a grip change.
        travel = error.norm(dim=-1) - (error + (after.tcp - pose[0])).norm(dim=-1)
        motion = (travel / (self.cfg.setpoint_speed * POLICY_DT)).clamp(-1, 1)
        advance = (1 - before.placed) * (load <= 0.6) * (
            0.2 * progress + 0.25 * motion - 0.2 * carrying * residual
        )
        cost = cost + 0.5 * acquiring * residual
        # Keep the pinch upright and the pose still while the walls unload.
        cost = cost + 0.2 * (
            (carrying + acquiring) * a[:, 3:6].square().sum(-1)
            + before.placed * a[:, :3].square().sum(-1)
        )
        return POLICY_DT * (after.score + close + advance - cost)
