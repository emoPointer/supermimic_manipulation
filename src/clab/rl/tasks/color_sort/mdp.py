"""Imagine three sequential color matches without a privileged round counter.

Use ColorSortMDP(gripper, fields).reward(s, a, s1, c). Positions and twists
use iiwa_link_0 (SI), rotations use two matrix columns from wxyz poses.
Real success and pad contacts belong to the native simulation.
"""

from typing import NamedTuple

import torch

from clab.cell.control import POLICY_DT
from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.kinematics import IiwaKinematics, _rotation_from_vector, spring_load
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
from clab.rl.task_geometry import distance_reward, straight_through_gate
from clab.rl.tasks.color_sort import geometry as geo
from clab.tasks.color_sort import task as native

# Red occupies the standard object/fixture slots.
EXTRA = native.COLORS[1:]
_HORIZON = round(native.TASK.horizon_s / POLICY_DT)
_PREDICTED = PREDICTED_FIELDS + tuple(
    (f"cube_{color}_{field}", width)
    for color in EXTRA
    for field, width in (("position", 3), ("rotation", 6), ("velocity", 6))
)


class _Target(NamedTuple):
    landed: torch.Tensor
    active: torch.Tensor
    holding: torch.Tensor
    releasing: torch.Tensor
    distance: torch.Tensor
    opening: torch.Tensor
    approach: torch.Tensor
    descent: torch.Tensor
    angle: torch.Tensor
    carry: torch.Tensor
    lower: torch.Tensor


class ColorSortMDP(FreeObjectMDP):
    task = "color_sort"
    frame_dim = 51 + 2 * 27
    obs_dim = 5 * frame_dim
    state = Fields(_PREDICTED + _ANALYTIC_FIELDS + _BOOKKEEPING)
    delta = Fields((name, 3 if name.endswith("_rotation") else width) for name, width in _PREDICTED)
    state_dim = state.size
    delta_dim = delta.size
    held_band = (0.041, 0.049)
    early_release_penalty = 0.5
    hold_cost = 0.2

    def __init__(
        self,
        gripper,
        context_fields,
        *,
        max_steps=_HORIZON,
        **settings,
    ):
        super().__init__(gripper, context_fields, max_steps=max_steps, **settings)
        for color in EXTRA:
            for field in ("position", "rotation"):
                self.error_floor[self.delta.slices[f"cube_{color}_{field}"]] = 1e-3

    def targets(self, s, s1):
        g = self.state.get
        values = [super().targets(s, s1)]
        for color in EXTRA:
            p, r, v = (f"cube_{color}_{key}" for key in ("position", "rotation", "velocity"))
            turn = rotation_vector(six_to_matrix(g(s1, r)) @ six_to_matrix(g(s, r)).mT)
            values.extend((g(s1, p) - g(s, p), turn, g(s1, v) - g(s, v)))
        return torch.cat(values, -1)

    def _integrate_plant(self, s, delta):
        g, d = self.state.get, self.delta.get
        values = [super()._integrate_plant(s, delta[..., : KukaMDP.delta_dim])]
        for color in EXTRA:
            p, r, v = (f"cube_{color}_{key}" for key in ("position", "rotation", "velocity"))
            rotation = _rotation_from_vector(d(delta, r)) @ six_to_matrix(g(s, r))
            values.extend((g(s, p) + d(delta, p), matrix_to_six(rotation), g(s, v) + d(delta, v)))
        return torch.cat(values, -1)

    def _extra_pairs(self, s, c):
        g, h = self.state.get, self.context.get
        return tuple(
            (
                g(s, f"cube_{color}_position"),
                six_to_matrix(g(s, f"cube_{color}_rotation")),
                h(c, f"tray_{color}_position"),
                six_to_matrix(h(c, f"tray_{color}_rotation")),
            )
            for color in EXTRA
        )

    def _pairs(self, s, c):
        return (self._actor_poses(s, c), *self._extra_pairs(s, c))

    def _observe_at_tcp(self, s, c, tcp):
        frame = super()._observe_at_tcp(s, c, tcp)
        return torch.cat(
            [frame, *(geo.pair_frame(pair, tcp) for pair in self._extra_pairs(s, c))], -1
        )

    def _placement_terms(self, s, pairs, hand, landed):
        velocities = ("object_velocity", *(f"cube_{color}_velocity" for color in EXTRA))
        result, clearance = [], []
        for pair, key in zip(pairs, velocities, strict=True):
            v = self.state.get(s, key)
            support, clear = geo.contact_margins(hand, pair)
            free = straight_through_gate(clear > 0, clear, 0.002)
            clearance.append(free)
            result.append(
                self._gate(self.rest_linear - v[:, :3].norm(dim=-1))
                * self._gate(self.rest_angular - v[:, 3:].norm(dim=-1), 0.1)
                * self._gate(support, 0.002)
                * free
            )
        return landed * torch.stack(result, 1), landed * torch.stack(clearance, 1)

    def _candidate(self, s, c):
        pairs = self._pairs(s, c)
        landed = torch.stack([geo.placed(geo.offset(pair)) for pair in pairs], 1)
        sorted_cubes, _ = self._placement_terms(s, pairs, self._hand(s), landed)
        return sorted_cubes.prod(1)

    def _pinches(self, hand, pairs):
        pads = self._pads(hand)
        contact, between = zip(*(geo.pinch(pads, pair[:2]) for pair in pairs), strict=True)
        opening = self.gripper.opening(hand)
        low, high = self.held_band
        width = self._gate(opening - low, 0.002) * self._closed_on_object(opening, high)
        return torch.stack(contact, 1) * width[:, None], torch.stack(between, 1), opening

    def _transport_grip(self, held, opening, distance, error):
        # Predicted pads drift from a carried cube. Keep partial guidance only
        # above the landing band at a loaded width. Never certify a new grasp.
        low, high = self.held_band
        loaded = (opening >= low) & (opening <= high)
        near = loaded[:, None] & (distance < 0.025) & (error[..., 2] > 0.01)
        return torch.maximum(held, near * distance_reward(distance))

    def _target(self, pairs, hand, tcp):
        held, between, opening = self._pinches(hand, pairs)
        error = torch.stack([geo.offset(pair) for pair in pairs], 1)
        landed = geo.placed(error)
        cube = torch.stack([pair[0] for pair in pairs], 1)
        grasp = cube + cube.new_tensor((0, 0, native.GRASP_HEIGHT))
        distance = (tcp[0][:, None] - grasp).norm(dim=-1)
        grip = self._transport_grip(held, opening, distance, error)
        releasing = (held * landed).amax(1)
        active = geo.active(pairs, tcp[0], grip, landed) & ~releasing.bool()[:, None]
        # Only the selected cube contributes pose gradients. Hold at the tray
        # until the pinch opens, then immediately aim at the nearest unfinished cube.
        index = torch.arange(len(cube), device=cube.device), active.int().argmax(1)
        rotation = torch.stack([pair[1] for pair in pairs], 1)[index]
        pick, descent, angle = geo.approach(*tcp, *geo.grasp_pose(cube[index], rotation))
        carry, lower = geo.carry(error[index])
        basis = torch.stack([pair[3] for pair in pairs], 1)[index]
        return _Target(
            landed,
            active.any(1),
            (active * grip).sum(1),
            releasing,
            torch.where(active & between.bool(), distance, torch.inf).amin(1),
            opening,
            pick,
            descent,
            angle,
            (basis @ carry[..., None]).squeeze(-1),
            lower,
        )

    def _command_terms(self, s, a, c, end):
        with torch.no_grad():
            tcp, hand = self._tcp_and_hand(s)
            pre = self._target(self._pairs(s, c), hand, tcp)
            carrying = pre.holding.bool()
            aligned = (pre.distance < 0.008) & (pre.opening >= self.held_band[0])
            offset = torch.where(carrying[:, None], pre.carry, pre.approach)
            # Lift a low grasp clear of the table before translating.
            low = carrying & (offset[:, 2] < -self.cfg.position_scale)
            offset = torch.cat((offset[:, :2] * ~low[:, None], offset[:, 2:]), 1)
            offset = offset / offset.norm(dim=1, keepdim=True).clamp_min(self.cfg.position_scale)
            load = spring_load(
                self.state.get(s, "arm_q"), self.state.get(s, "q_des"), self.state.get(s, "qdot_des")
            ).amax(1)
            moving = pre.active & (load <= 0.6)
        cost = self._gripper_command_cost(a, carrying.to(s.dtype), pre.releasing, pre.distance)
        # Split reach credit between approach and closing through first contact.
        # Each pad travels half the gap. Do not reward squeezing past a loaded width.
        travel = 0.5 * (end.opening - self.held_band[1]).relu()
        close = aligned * (1 - self._commands_open(a)) * distance_reward(travel)
        weight = torch.where(carrying, 1.0, 0.5 + 0.5 * close)
        # Keep the carried orientation and stop moving once the cube lands.
        cost = cost + self.hold_cost * (
            carrying * a[:, 3:6].square().mean(1) + pre.releasing * a[:, :6].square().mean(1)
        )
        # Score displacement towards the fixed pre-command waypoint, before
        # the controller responds. An aligned empty hand should stay centred.
        step = a[:, :3].clamp(-1, 1)
        advance = offset.norm(dim=1) - (offset + step).norm(dim=1)
        gain = torch.where(carrying | end.holding.bool(), 0.05, 0.15)
        credit = gain * advance
        return cost - moving * credit, weight

    def _imagined_terms(self, s, a, s1, c, frames, tcp):
        hand = self.gripper.from_flange(
            *IiwaKinematics.flange_from_frames(frames), self.state.get(s1, "gripper_q")
        )
        pairs = self._pairs(s1, c)
        end = self._target(pairs, hand, tcp)
        sorted_cubes, released = self._placement_terms(s1, pairs, hand, end.landed)
        # Include the descent in both path lengths. Raising the waypoint by
        # moving sideways cannot shorten the path to the grasp or the tray.
        opened = self._gate(end.opening - self.held_band[1], 0.002).detach()
        ready = torch.where(end.distance < 0.025, 1.0, opened)
        position = distance_reward(end.approach.norm(dim=1) + end.descent)
        empty = 0.5 * (position + distance_reward(0.15 * end.angle)) * (0.25 + 0.75 * ready)
        held = end.holding.detach()
        reach = (held + (1 - held) * empty) * end.active
        carry = end.holding * distance_reward(end.carry.norm(dim=1) + end.lower)
        cost, weight = self._command_terms(s, a, c, end)
        # Geometric progress survives brief settling motion. Support and rest
        # still gate success. Removing a cube from its tray loses both credits.
        # Both approach (0.12 + 0.15) and transport (0.22 + 0.05) stay
        # below a closed landing (0.48 - 0.20) per second.
        score = (
            0.12 * reach * weight
            + 0.10 * carry
            + 0.48 * end.landed.detach().sum(1)
            + 0.15 * released.detach().sum(1)
        )
        return sorted_cubes.prod(1), POLICY_DT * (score - cost)

    def _task_reward(self, s, a, s1, c):
        frames = IiwaKinematics.frames(self.state.get(s1, "arm_q"))
        return self._imagined_terms(s, a, s1, c, frames, IiwaKinematics.tcp_from_frames(frames))[1]
