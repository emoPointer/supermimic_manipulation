"""Imagine three sequential color matches without a privileged round counter.

Use ColorSortMDP(gripper, fields).reward(s, a, s1, c). Positions and twists
use iiwa_link_0 (SI), rotations use two matrix columns from wxyz poses.
Real success and pad contacts belong to the native simulation.
"""

import torch

from clab.cell.control import POLICY_DT
from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.kinematics import IiwaKinematics, _rotation_from_vector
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

    def _sorted(self, s, pairs, hand, landed):
        velocities = ("object_velocity", *(f"cube_{color}_velocity" for color in EXTRA))
        result = []
        for pair, key in zip(pairs, velocities, strict=True):
            v = self.state.get(s, key)
            support, clear = geo.contact_margins(hand, pair)
            result.append(
                self._gate(self.rest_linear - v[:, :3].norm(dim=-1))
                * self._gate(self.rest_angular - v[:, 3:].norm(dim=-1), 0.1)
                * self._gate(support, 0.002)
                * straight_through_gate(clear > 0, clear, 0.002)
            )
        return landed * torch.stack(result, 1)

    def _candidate(self, s, c):
        pairs = self._pairs(s, c)
        landed = torch.stack([geo.placed(geo.offset(pair)) for pair in pairs], 1)
        return self._sorted(s, pairs, self._hand(s), landed).prod(1)

    def _pinches(self, hand, pairs):
        pads = self._pads(hand)
        contact, between = zip(*(geo.pinch(pads, pair[:2]) for pair in pairs), strict=True)
        opening = self.gripper.opening(hand)
        low, high = self.held_band
        width = self._gate(opening - low, 0.002) * self._closed_on_object(opening, high)
        return torch.stack(contact, 1) * width[:, None], torch.stack(between, 1), opening

    def _command_cost_before(self, s, a, c):
        with torch.no_grad():
            pairs = self._pairs(s, c)
            (tcp, _), hand = self._tcp_and_hand(s)
            held, between, _ = self._pinches(hand, pairs)
            landed = torch.stack([geo.placed(geo.offset(pair)) for pair in pairs], 1)
            active = geo.active(pairs, tcp, held, landed)
            grasp = torch.stack([geo.grasp_pose(*pair[:2])[0] for pair in pairs], 1)
            distance = (tcp[:, None] - grasp).norm(dim=-1)
            # A nearby cube outside the pinch segment is not ready for closing.
            distance = torch.where(active & between.bool(), distance, torch.inf).amin(1)
            carrying = (held * active).sum(1)
            releasing = (held * landed).amax(1)
        return self._gripper_command_cost(a, carrying, releasing, distance)

    def _imagined_terms(self, s, a, s1, c, frames, tcp):
        hand = self.gripper.from_flange(
            *IiwaKinematics.flange_from_frames(frames), self.state.get(s1, "gripper_q")
        )
        pairs = self._pairs(s1, c)
        held, between, opening = self._pinches(hand, pairs)
        error = torch.stack([geo.offset(pair) for pair in pairs], 1)
        landed = geo.placed(error)
        active = geo.active(pairs, tcp[0], held, landed)
        active = active & ~(held.bool() & landed.bool()).any(1, keepdim=True)
        landed = torch.where(active | landed.bool(), landed, landed.detach())
        released = self._sorted(s1, pairs, hand, landed)
        # Select a single pose before scoring. No gradients pull toward idle cubes.
        cube, rotation = (torch.stack([pair[i] for pair in pairs], 1) for i in (0, 1))
        row = torch.arange(len(s1), device=s1.device)
        index = active.int().argmax(1)
        grasp, target = geo.grasp_pose(cube[row, index], rotation[row, index])
        holding = (active * held).sum(1)
        ready = ((tcp[0] - grasp).norm(dim=-1) < 0.025) & between[row, index].bool()
        reach = self._approach_reaching(
            *tcp,
            grasp,
            target,
            self._gate(opening - self.held_band[1], 0.002),
            holding,
            (~active.any(1)).to(s.dtype),
            closing=ready,
        )
        offset = error[row, index]
        lift = 0.08 * (1 - torch.exp(-offset[:, :2].square().sum(1) / 0.04**2))
        travel = offset - torch.stack((0 * lift, 0 * lift, lift), -1)
        carry = holding * distance_reward(travel.norm(dim=-1))
        # At most 0.22/s for an active pick, below 0.48 - 0.20 on landing.
        # Recompute each milestone so knocking a cube out removes its credit.
        score = 0.12 * reach + 0.10 * carry + 0.48 * landed.sum(1) + 0.15 * released.sum(1)
        return released.prod(1), POLICY_DT * (score - self._command_cost_before(s, a, c))

    def _task_reward(self, s, a, s1, c):
        frames = IiwaKinematics.frames(self.state.get(s1, "arm_q"))
        return self._imagined_terms(s, a, s1, c, frames, IiwaKinematics.tcp_from_frames(frames))[1]
