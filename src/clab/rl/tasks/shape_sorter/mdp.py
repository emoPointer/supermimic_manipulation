"""Imagine four pinches, keyed insertions and releases without a round counter.

Use ShapeSorterMDP(gripper, fields).reward(s, a, s1, c) on replay. SI in
iiwa_link_0, wxyz stored as rotation columns, increments in base axes.
Only the simulator measures native contact, support and task success.
"""

import torch

from clab.cell.control import POLICY_DT
from clab.cell.workspace import TABLE_Z
from clab.env.task import REST_ANGULAR, REST_LINEAR
from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.kinematics import IiwaKinematics, _rotation_from_vector, spring_load
from clab.rl.kuka_mdp import Fields, KukaMDP, matrix_to_six, rotation_vector, six_to_matrix
from clab.rl.task_geometry import distance_reward, pad_pinch_segment, straight_through_gate
from clab.rl.tasks.shape_sorter import geometry as geo
from clab.rl.tasks.shape_sorter.capture import BLOCKS, EXTRA, PREDICTED, ShapeSorterCapture
from clab.rl.tasks.shape_sorter.release import clearance, piece_gaps
from clab.tasks.shape_sorter.task import CLEARANCE, HALF_HEIGHT, SHAPES, TASK

_HORIZON = round(TASK.horizon_s / POLICY_DT)
_CLOSE_DISTANCE = 0.025


class ShapeSorterMDP(FreeObjectMDP):
    task = TASK.name
    frame_dim = 33 + 18 * len(SHAPES)
    obs_dim = 5 * frame_dim
    state = ShapeSorterCapture.layout
    delta = Fields((key, 3 if key.endswith("_rotation") else width) for key, width in PREDICTED)
    state_dim = state.size
    delta_dim = delta.size
    strict_margins = ("lateral", "floor", "released")
    rest_linear = REST_LINEAR
    rest_angular = REST_ANGULAR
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

    def integrate_command(self, s, delta, a, new, tendon):
        """Limit predicted finger penetration and free-flight slip under preload."""
        post = super().integrate_command(s, delta, a, new, tendon)
        g = self.state.get
        (tcp, wrist), hand = self._tcp_and_hand(s)
        (end, rotation), after = self._tcp_and_hand(post)
        with torch.no_grad():
            p = self._blocks(s, "position")
            r = six_to_matrix(self._blocks(s, "rotation"))
            points, _ = geo.grasps(p, r, wrist)
            distance = (points - tcp[:, None]).norm(dim=-1)
            width = self.gripper.opening(hand)[:, None]
            predicted = self.gripper.opening(after)[:, None]
            low, high = width.new_tensor(self.held_band).unbind(1)
            closing = (tendon > 0) & (tendon >= g(s, "gripper_target"))
            contact = closing & (distance < 0.008) & (width >= low) & (width <= high + 0.005)
            contact &= (r[..., 2, 2] > 0.99) & (-wrist[:, None, 2, 2] > 0.99)
            impact = contact & (predicted < low)
            # Interpolate all linkage angles together. Do not discard the
            # remaining commanded stroke, which supplies the pad preload.
            stop = (low + high) / 2 - 0.0005
            fraction = ((width - stop) / (width - predicted).clamp_min(1e-6)).clamp(0, 1)
            scale = torch.where(impact, fraction, 1.0).amin(1, keepdim=True)
            # Leave rim collisions, tilted blocks and opening hands free.
            # The highest obstacle can be another block resting on the
            # sorter. Above a seated piece allow one control step to brake.
            flight = p[..., 2] > TABLE_Z + geo.SEAT + 2 * HALF_HEIGHT + POLICY_DT * self.cfg.setpoint_speed
            flight &= r[..., :2, 2].norm(dim=-1) < CLEARANCE / (2 * HALF_HEIGHT)
            loaded = contact & flight & (distance < 0.005) & (width <= high)
            loaded &= (tendon >= self.cfg.gripper_closed) & (predicted <= high)
        result = post.clone()
        q = g(s, "gripper_q") + scale * self.delta.get(delta, "gripper_q")
        g(result, "gripper_q").copy_(q)
        g(result, "gripper_dq").masked_fill_(impact.any(1, keepdim=True), 0)
        # Bound small increments only. Preserve real slip and loss of grasp.
        change = rotation @ wrist.mT
        expected = end[:, None] + (self._blocks(s, "position") - tcp[:, None]) @ change.mT
        error = self._blocks(post, "position") - expected
        small = loaded & (error.norm(dim=-1) < 0.002)
        slip = small[..., None] * (error - error.clamp(-0.00005, 0.00005))
        for i, name in enumerate(BLOCKS):
            g(result, name + "_position").sub_(slip[:, i])
        return result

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
        # Use the nominal pinch for acquisition. Once both pads touch,
        # a slipping grasp can be well off the original midline.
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
        # Ignore sub-micrometre roundoff at separation in the FP32 state.
        return self._gate(-gap - 1e-7, 0.002) * width, between, opening

    def _release_margins(self, s, hand, poses, offset):
        velocity = self._blocks(s, "velocity")
        return {
            "support": 1e-6 - geo.bottom_gap(offset, poses[1], poses[3]),
            "linear_slow": self.rest_linear - velocity[..., :3].norm(dim=-1),
            "angular_slow": self.rest_angular - velocity[..., 3:].norm(dim=-1),
            # Native release needs separation, even before a full mm of retreat.
            "released": clearance(hand, *poses[:2], margin=1e-6),
        }

    def candidate_margins(self, s, c):
        """Worst signed margin over all four blocks, with native centre and rest limits."""
        poses = self._poses(s, c)
        errors = geo.errors(*poses)
        margins = geo.seat_margins(*errors)
        margins.update(self._release_margins(s, self._hand(s), poses, errors[0]))
        return {name: value.amin(1) for name, value in margins.items()}

    def _released(self, s, hand, poses, landed, offset):
        margins = self._release_margins(s, hand, poses, offset)
        clear = margins["released"]
        return (
            landed
            * self._gate(margins["support"], 0.002)
            * self._gate(margins["linear_slow"])
            * self._gate(margins["angular_slow"], 0.1)
            * straight_through_gate(clear > 0, clear, 0.002)
        )

    def _candidate(self, s, c):
        poses = self._poses(s, c)
        errors = geo.errors(*poses)
        return self._released(s, self._hand(s), poses, geo.seated(*errors), errors[0]).prod(1)

    def _transport_grip(self, held, opening, distance, poses):
        # At a loaded width, model drift can lose a pad while the lifted block
        # still follows the TCP. Retain partial guidance, never release credit.
        low, high = opening.new_tensor(self.held_band).unbind(1)
        lifted = poses[0][..., 2] - poses[2][:, 2:3] > HALF_HEIGHT + CLEARANCE
        near = lifted & (distance < _CLOSE_DISTANCE) & (opening >= low) & (opening <= high)
        return torch.maximum(held, near * distance_reward(distance))

    def _waypoint(self, s, c):
        """One fixed pre-command target for the issued step and actual TCP motion."""
        with torch.no_grad():
            poses = self._poses(s, c)
            (tcp, wrist), hand = self._tcp_and_hand(s)
            points, _ = geo.grasps(*poses[:2], wrist)
            held, between, opening = self._pinches(hand, *poses[:2], points)
            errors = geo.errors(*poses)
            landed = geo.seated(*errors)
            distance = (tcp[:, None] - points).norm(dim=-1)
            grip = self._transport_grip(held, opening, distance, poses).bool()
            active = geo.active(poses[0], tcp, grip, landed)
            low, high = opening.new_tensor(self.held_band).unbind(1)
            row = torch.arange(len(s), device=s.device)
            i = active.int().argmax(1)
            p, r = poses[0][row, i], poses[1][row, i]
            approach, turn, _ = geo.approach(tcp, wrist, points[row, i], r, i)
            move, rotate = geo.transport(tcp, p, r, poses[3], *(e[row, i] for e in errors))
            carrying = (grip & active).any(1)
            releasing = (grip & landed).any(1)
            aligned_drop = (grip & active & geo.in_aperture(*errors)).any(1)
            tendon = self.state.get(s, "gripper_target")[:, 0]
            tolerance = torch.where(tendon > 0, 0.008, 0.004)
            near = between.bool() & (distance < tolerance[:, None]) & (opening >= low)
            aligned = (active & near).any(1) & (turn.norm(dim=-1) < 0.1)
            # Wait for preload before lifting, even if both pads just touched.
            loaded = carrying & (tendon >= self.cfg.gripper_closed - self.cfg.gripper_speed * POLICY_DT)
            acquire = aligned & ~carrying
            still = ~active.any(1) | acquire | (carrying & ~loaded) | aligned_drop
            move = torch.where(loaded[:, None], move, approach) * ~still[:, None]
            turn = torch.where(loaded[:, None], rotate, turn) * ~still[:, None]
            # Open in place, then rise clear of the seated block before
            # translating or turning for the next pick.
            above = tcp[:, None] - points
            retreat = landed & (above[..., :2].norm(dim=-1) < _CLOSE_DISTANCE)
            retreat &= (above[..., 2] < 2 * HALF_HEIGHT) & ~grip
            withdraw = retreat.any(1) & active.any(1) & ~carrying
            rise = (opening > high + CLEARANCE) & retreat
            up = move.new_tensor((0.0, 0.0, 0.10)) * rise.any(1, keepdim=True)
            move = torch.where(withdraw[:, None], up, move)
            turn = turn * ~withdraw[:, None]
            close_distance = torch.where(active & between.bool(), distance, torch.inf).amin(1)
            return move, turn, acquire, carrying, releasing, aligned_drop, high[i], close_distance

    def _command_terms(self, s, a, c, post_opening, post_tcp):
        move, turn, acquire, carry, release, aligned_drop, high, distance = self._waypoint(s, c)
        carrying, releasing = carry.to(s.dtype), release.to(s.dtype)
        cost = self._gripper_command_cost(a, carrying, releasing, distance)
        # At the aperture both a controlled descent and a stationary release
        # work. The opening credit stays below the closed-seat increment.
        # Use the hinge on the wrong decision, even for saturated commands.
        opened = 1 - self._commands_closed(a)
        cost = torch.where(aligned_drop, -0.02 * opened, cost)
        # Opening takes several ticks. Moving the loaded jaws pulls a seated
        # block back out. Penalize raw commands even beyond actuator saturation.
        steady = releasing + aligned_drop * opened.detach()
        cost = cost + self.hold_cost * steady * a[:, :6].square().mean(1)
        # Share empty-hand reach with closing, through the first contact tick
        # when the pre-command hold penalty is still inactive.
        travel = 0.5 * (post_opening[:, 0] - high).relu()
        close = acquire * distance_reward(travel) * (1 - self._commands_open(a))
        weight = torch.where(carry, 1.0, 0.5 + 0.5 * close)
        cost = cost + 0.7 * acquire * self._commands_open(a)
        step = a[:, :6].clamp(-1, 1)
        target = (move / self.cfg.position_scale).clamp(-1, 1)
        rotation = (turn / self.cfg.orientation_scale).clamp(-1, 1)
        advance = target.norm(dim=1) - (target - step[:, :3]).norm(dim=1)
        rotate = rotation.norm(dim=1) - (rotation - step[:, 3:6]).norm(dim=1)
        g = self.state.get
        before = IiwaKinematics.tcp_pose(g(s, "arm_q"))[0]
        load = spring_load(g(s, "arm_q"), g(s, "q_des"), g(s, "qdot_des")).amax(1)
        travel = move.norm(dim=1) - (move - (post_tcp - before)).norm(dim=1)
        motion = (travel / (self.cfg.setpoint_speed * POLICY_DT)).clamp(-1, 1)
        # A retreat from a loaded target can lose the whole insertion.
        # Charge moving away more than a good command earns, and never
        # reward continuing to push against a loaded spring.
        retreat = carry * ((-advance).relu() + 0.5 * (-rotate).relu())
        guide = (load <= 0.6) * ~release * (
            0.6 * advance + 0.3 * rotate + 0.4 * motion - 3.0 * retreat
        )
        return cost - guide, weight

    def _imagined_terms(self, s, a, s1, c, frames, tcp):
        hand = self.gripper.from_flange(
            *IiwaKinematics.flange_from_frames(frames), self.state.get(s1, "gripper_q")
        )
        poses = self._poses(s1, c)
        errors = geo.errors(*poses)
        landed = geo.seated(*errors)
        points, _ = geo.grasps(*poses[:2], tcp[1])
        held, between, opening = self._pinches(hand, *poses[:2], points)
        distances = (tcp[0][:, None] - points).norm(dim=-1)
        grip = self._transport_grip(held, opening, distances, poses)
        active = geo.active(poses[0], tcp[0], grip, landed)
        row = torch.arange(len(s1), device=s1.device)
        index = active.int().argmax(1)
        grasp = points[row, index]
        holding = (grip * active).sum(1)
        ready = (distances[row, index] < _CLOSE_DISTANCE) & between[row, index].bool()
        high = opening.new_tensor(self.held_band)[index, 1]
        move, turn, lift = geo.approach(*tcp, grasp, poses[1][row, index], index)
        path = move.norm(dim=1) + lift + 0.15 * turn.norm(dim=1)
        empty = distance_reward(path) * (0.25 + 0.75 * ((opening[:, 0] >= high) | ready))
        reach = torch.where(holding.bool(), 1.0, empty) * active.any(1)
        distance, alignment = geo.guidance(*(e[row, index] for e in errors))
        carry = holding * (0.06 * distance_reward(distance) + 0.035 * alignment)
        released = self._released(s1, hand, poses, landed, errors[0])
        # Banked credit must not pull on an idle block through its support or speed.
        release = torch.where(held.bool(), released, released.detach())
        # Inserting can briefly disturb all three resting neighbours. Even
        # losing their rest bonuses, seating with closed jaws must beat
        # hovering open: 0.46 - 0.20 - 3 * 0.02 > 0.175 + 0.02. Dislodging
        # a block still costs its seat. Four released blocks are worth 9.6.
        cost, weight = self._command_terms(s, a, c, opening, tcp[0])
        score = 0.08 * reach * weight + carry + 0.46 * landed.sum(1) + 0.02 * release.sum(1)
        return released.prod(1), POLICY_DT * (score - cost)

    def _task_reward(self, s, a, s1, c):
        frames = IiwaKinematics.frames(self.state.get(s1, "arm_q"))
        return self._imagined_terms(s, a, s1, c, frames, IiwaKinematics.tcp_from_frames(frames))[1]
