"""Imagine four pinches, keyed insertions and releases without a round counter.

Use ShapeSorterMDP(gripper, fields).reward(s, a, s1, c) on replay. SI in
iiwa_link_0, wxyz stored as rotation columns, increments in base axes.
Only the simulator measures native contact, support and task success.
"""

import torch

from clab.cell.control import POLICY_DT
from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.kinematics import IiwaKinematics, _rotation_from_vector
from clab.rl.kuka_mdp import Fields, KukaMDP, matrix_to_six, rotation_vector, six_to_matrix
from clab.rl.task_geometry import distance_reward, pad_pinch_segment, straight_through_gate
from clab.rl.tasks.shape_sorter import geometry as geo
from clab.rl.tasks.shape_sorter.capture import BLOCKS, EXTRA, PREDICTED, ShapeSorterCapture
from clab.rl.tasks.shape_sorter.release import clearance, piece_gaps
from clab.tasks.shape_sorter.task import SHAPES, TASK

_HORIZON = round(TASK.horizon_s / POLICY_DT)


class ShapeSorterMDP(FreeObjectMDP):
    task = TASK.name
    frame_dim = 33 + 18 * len(SHAPES)
    obs_dim = 5 * frame_dim
    state = ShapeSorterCapture.layout
    delta = Fields((key, 3 if key.endswith("_rotation") else width) for key, width in PREDICTED)
    state_dim = state.size
    delta_dim = delta.size
    early_release_penalty = 0.5
    hold_cost = 0.2
    # Triangle pinches run from the vertex to the opposite face.
    held_band = ((0.041, 0.049), (0.041, 0.049), (0.035, 0.043), (0.041, 0.049))

    def __init__(self, gripper, context_fields, *, max_steps=_HORIZON, **settings):
        super().__init__(gripper, context_fields, max_steps=max_steps, **settings)
        for name in EXTRA:
            for field in ("position", "rotation"):
                self.error_floor[self.delta.slices[f"{name}_{field}"]] = 1e-3

    def targets(self, s, s1):
        g = self.state.get
        values = [super().targets(s, s1)]
        for name in EXTRA:
            p, r, v = (f"{name}_{key}" for key in ("position", "rotation", "velocity"))
            turn = rotation_vector(six_to_matrix(g(s1, r)) @ six_to_matrix(g(s, r)).mT)
            values.extend((g(s1, p) - g(s, p), turn, g(s1, v) - g(s, v)))
        return torch.cat(values, -1)

    def _integrate_plant(self, s, delta):
        g, d = self.state.get, self.delta.get
        values = [super()._integrate_plant(s, delta[..., : KukaMDP.delta_dim])]
        for name in EXTRA:
            p, r, v = (f"{name}_{key}" for key in ("position", "rotation", "velocity"))
            rotation = _rotation_from_vector(d(delta, r)) @ six_to_matrix(g(s, r))
            values.extend((g(s, p) + d(delta, p), matrix_to_six(rotation), g(s, v) + d(delta, v)))
        return torch.cat(values, -1)

    def _blocks(self, s, field):
        return torch.stack([self.state.get(s, f"{name}_{field}") for name in BLOCKS], 1)

    def _poses(self, s, c):
        return (
            self._blocks(s, "position"),
            six_to_matrix(self._blocks(s, "rotation")),
            self.context.get(c, "fixture_position"),
            six_to_matrix(self.context.get(c, "fixture_rotation")),
        )

    def _observe_at_tcp(self, s, c, tcp):
        g = self.state.get
        return geo.frame(
            *self._poses(s, c),
            g(s, "previous_action"),
            g(s, "arm_q"),
            self.gripper.driver_angle(g(s, "gripper_q")),
            *tcp,
        )

    def _pinches(self, hand, positions, rotations, points):
        pads = self._pads(hand)
        # The expert pinch must lie near the midline along the pad faces,
        # including the triangle's offset from its centroid.
        start, end = pad_pinch_segment(pads)
        axis = (end - start)[:, None]
        relative = points - start[:, None]
        t = (relative * axis).sum(-1, keepdim=True) / axis.square().sum(-1, keepdim=True)
        miss = (relative - t.clamp(0, 1) * axis).norm(dim=-1)
        between = self._gate(0.008 - miss, 0.002)
        gaps = [
            piece_gaps(pads, name, positions[:, i], rotations[:, i])
            for i, name in enumerate(SHAPES)
        ]
        gap = torch.stack(gaps, 1).reshape(-1, len(SHAPES), 2, 2).amin(-1).amax(-1)
        opening = self.gripper.opening(hand)[:, None]
        low, high = opening.new_tensor(self.held_band).unbind(1)
        width = self._gate(opening - low, 0.002) * self._closed_on_object(opening, high)
        return between * self._gate(0.002 - gap, 0.002) * width, between, opening

    def _released(self, s, hand, poses, landed, offset):
        velocity = self._blocks(s, "velocity")
        clear = clearance(hand, *poses[:2])
        return (
            landed
            * self._gate(0.001 - offset[..., 2], 0.002)
            * self._gate(self.rest_linear - velocity[..., :3].norm(dim=-1))
            * self._gate(self.rest_angular - velocity[..., 3:].norm(dim=-1), 0.1)
            * straight_through_gate(clear > 0, clear, 0.002)
        )

    def _candidate(self, s, c):
        poses = self._poses(s, c)
        errors = geo.errors(*poses)
        return self._released(s, self._hand(s), poses, geo.seated(*errors), errors[0]).prod(1)

    def _command_cost_before(self, s, a, c):
        with torch.no_grad():
            poses = self._poses(s, c)
            (tcp, wrist), hand = self._tcp_and_hand(s)
            points, _ = geo.grasps(*poses[:2], wrist)
            held, between, _ = self._pinches(hand, *poses[:2], points)
            landed = geo.seated(*geo.errors(*poses))
            active = geo.active(poses[0], tcp, held, landed)
            distance = (tcp[:, None] - points).norm(dim=-1)
            distance = torch.where(active & between.bool(), distance, torch.inf).amin(1)
            carrying = (held * active).sum(1)
            releasing = (held * landed).amax(1)
        return self._gripper_command_cost(a, carrying, releasing, distance)

    def _imagined_terms(self, s, a, s1, c, frames, tcp):
        hand = self.gripper.from_flange(
            *IiwaKinematics.flange_from_frames(frames), self.state.get(s1, "gripper_q")
        )
        poses = self._poses(s1, c)
        errors = geo.errors(*poses)
        landed = geo.seated(*errors)
        points, targets = geo.grasps(*poses[:2], tcp[1])
        held, between, opening = self._pinches(hand, *poses[:2], points)
        active = geo.active(poses[0], tcp[0], held, landed)
        row = torch.arange(len(s1), device=s1.device)
        index = active.int().argmax(1)
        grasp = points[row, index]
        holding = (held * active).sum(1)
        ready = ((tcp[0] - grasp).norm(dim=-1) < 0.025) & between[row, index].bool()
        high = opening.new_tensor(self.held_band)[index, 1]
        reach = self._approach_reaching(
            *tcp,
            grasp,
            targets[row, index],
            self._gate(opening[:, 0] - high, 0.002),
            holding,
            (~active.any(1)).to(s.dtype),
            closing=ready,
        )
        distance, alignment = geo.guidance(*(e[row, index] for e in errors))
        carry = holding * (0.06 * distance_reward(distance) + 0.035 * alignment)
        released = self._released(s1, hand, poses, landed, errors[0])
        # Banked credit must not pull on an idle block through its support or speed.
        release = torch.where(held.bool(), released, released.detach())
        # A pick pays at most 0.175/s, less than a closed seat (0.40 - 0.20).
        # Recompute milestones so dislodging a block costs its credit. Four
        # released blocks pay 1.92/s, worth 9.6 at gamma 0.99.
        score = 0.08 * reach + carry + 0.40 * landed.sum(1) + 0.08 * release.sum(1)
        return released.prod(1), POLICY_DT * (score - self._command_cost_before(s, a, c))

    def _task_reward(self, s, a, s1, c):
        frames = IiwaKinematics.frames(self.state.get(s1, "arm_q"))
        return self._imagined_terms(s, a, s1, c, frames, IiwaKinematics.tcp_from_frames(frames))[1]
