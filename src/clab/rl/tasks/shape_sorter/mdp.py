"""Imagine four pinches, keyed insertions and releases without a round counter.

Use ShapeSorterMDP(gripper, fields).reward(s, a, s1, c) on replay. SI in
iiwa_link_0, wxyz stored as rotation columns, increments in base axes.
Only the simulator measures native contact, support and task success.
"""

from dataclasses import dataclass

import torch

from clab.cell.control import POLICY_DT
from clab.cell.workspace import TABLE_Z
from clab.env.task import REST_ANGULAR, REST_LINEAR
from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.kinematics import IiwaKinematics, SetpointState, _rotation_from_vector, spring_load
from clab.rl.kuka_mdp import Fields, KukaMDP, matrix_to_six, rotation_vector, six_to_matrix
from clab.rl.task_geometry import distance_reward, pad_pinch_segment, straight_through_gate
from clab.rl.tasks.shape_sorter import geometry as geo
from clab.rl.tasks.shape_sorter.capture import BLOCKS, EXTRA, PREDICTED, ShapeSorterCapture
from clab.rl.tasks.shape_sorter.release import clearance, piece_gaps
from clab.tasks.shape_sorter.task import CLEARANCE, DEPTH_TOL, DESCENT, HALF_HEIGHT, SHAPES, TASK

_HORIZON = round(TASK.horizon_s / POLICY_DT)
_CLOSE_DISTANCE = 0.025
# Median loaded four-bar angles (rad) per jaw from 16,000 training carries.
# The circle compresses the pads more than the two flat 45 mm faces do.
_LOADED_Q = (
    (0.40915, 0.00051, 0.40663, -0.40288),
    (0.40661, 0.00051, 0.40409, -0.40053),
    (0.46118, 0.00053, 0.45850, -0.45317),
    (0.40657, 0.00051, 0.40405, -0.40050),
)


@dataclass(frozen=True, kw_only=True)
class _Command(SetpointState):
    seated: torch.Tensor
    gap: torch.Tensor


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
    hold_cost = 0.1
    # The 16-step dense return plus continuation remains below 5.61 at gamma=0.99.
    bootstrap_limit = 5.5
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

    def command_inputs(self, s, a, c):
        features, new, tendon = super().command_inputs(s, a, c)
        # The fixture is known both when fitting increments and in imagination.
        with torch.no_grad():
            poses = self._poses(s, c)
            errors = geo.errors(*poses)
            gap = geo.bottom_gap(errors[0], poses[1], poses[3])
        command = _Command(
            new.position, new.rotation, new.velocity, new.acceleration,
            seated=geo.seated(*errors), gap=gap,
        )
        return features, command, tendon

    def integrate(self, s, delta, a, c):
        _, new, tendon = self.command_inputs(s, a, c)
        post = self.integrate_command(s, delta, a, new, tendon)
        return self._count_success(post, self._candidate(post, c))

    def integrate_command(self, s, delta, a, new, tendon):
        """Constrain a centred pinch while the tendon still supplies preload."""
        post = super().integrate_command(s, delta, a, new, tendon)
        g = self.state.get
        (tcp, wrist), hand = self._tcp_and_hand(s)
        (end, rotation), after = self._tcp_and_hand(post)
        p = self._blocks(s, "position")
        r = six_to_matrix(self._blocks(s, "rotation"))
        positions = self._blocks(post, "position")
        rotations = six_to_matrix(self._blocks(post, "rotation"))
        with torch.no_grad():
            points, target = geo.grasps(p, r, wrist)
            held, _, width = self._pinches(hand, p, r, points)
            delta_p = points - tcp[:, None]
            lateral = (delta_p * wrist[:, None, :, 1]).sum(-1).abs()
            next_points, _ = geo.grasps(positions, rotations, rotation)
            pinched, _, predicted = self._pinches(after, positions, rotations, next_points)
            low, high = width.new_tensor(self.held_band).unbind(1)
            span = (low + high) / 2
            aligned = (wrist[:, None, :, 1] * target[..., 1]).sum(-1).abs() > 0.995
            aligned &= (r[..., 2, 2] > 0.99) & (-wrist[:, None, 2, 2] > 0.99)
            aligned &= (delta_p.norm(dim=-1) < 0.012) & (width >= low)
            # Acquiring requires a closing stroke from opposite sides. An
            # opening command cannot instantly unload an established grasp.
            closing = (tendon >= g(s, "gripper_target")) & (width >= span)
            # Preserve the actual impact transient whenever the predicted
            # pads are still touching, including the very first pinch.
            free = ~pinched.bool()
            # Allow 1 mm of one-sided pad compression. Project inside this
            # boundary so the next closing step cannot lose the contact
            # simply by landing on the previous step's clamp.
            sweep = free & aligned & closing & (lateral < (width - span) / 2 + 0.001)
            loaded = tendon > self.gripper.driver_angle(g(s, "gripper_q")) + 0.02
            # On reclosure the free linkage can stay wider than the piece
            # even after the tendon has passed its loaded angle by a step.
            angle = s.new_tensor(_LOADED_Q)[:, 0]
            closing_on_seat = new.seated & (tendon > angle + self.cfg.gripper_speed * POLICY_DT)
            acquire = sweep & ((predicted <= span) | closing_on_seat)
            contact = loaded & ((free & aligned & held.bool()) | acquire)

        # Transport the measured grasp, not the block centre. In particular
        # the triangle rotates about a pinch 6.5 mm off centre. Leave large
        # impacts free and allow small residual slip along the pads.
        change = rotation @ wrist.mT
        rigid = end[:, None] + (p - tcp[:, None]) @ change.mT
        error = positions - rigid
        local = error.norm(dim=-1) < 2 * self.cfg.setpoint_speed * POLICY_DT
        stable = contact & local
        with torch.no_grad():
            index = stable.int().argmax(1)
            q = s.new_tensor(_LOADED_Q)[index].repeat(1, 2)
            # The learned linkage can shear even at a plausible width.
            shear = (g(post, "gripper_q") - q).abs().amax(1, keepdim=True)
            distorted = (predicted > span - 0.0003) | (predicted < span - 0.001) | (shear > 0.003)
            impact = (stable & distorted).any(1, keepdim=True)
        result = post.clone()
        g(result, "gripper_q").copy_(torch.where(impact, q, g(post, "gripper_q")))
        g(result, "gripper_dq").masked_fill_(impact, 0)
        carried = change[:, None] @ r
        pose = torch.where(stable[..., None], rigid + error.clamp(-0.0001, 0.0001), positions)
        # A single pad can push a block into the narrowing gap before
        # bilateral contact. Do not lift it with the hand during that sweep.
        orientation = torch.where(stable[..., None, None], carried, rotations)
        points, _ = geo.grasps(pose, orientation, rotation)
        axis = rotation[:, None, :, 1]
        offset = ((points - end[:, None]) * axis).sum(-1)
        limit = torch.where(stable, 0.0001, 0.00075 + 0.5 * (predicted - span).relu())
        pose = pose - (offset - offset.clamp(-limit, limit))[..., None] * axis
        z = pose[..., 2].clamp_min(TABLE_Z + HALF_HEIGHT - 0.0005)
        pose = torch.cat((pose[..., :2], z[..., None]), -1)
        # The increment model drifts through the floor even on an idle
        # neighbour. Limit penetration while unloading. Only damp a free,
        # supported piece after the impact transient.
        with torch.no_grad():
            slip = positions - p
            turn = rotation_vector(rotations @ r.mT).norm(dim=-1)
            quiet = (slip[..., :2].norm(dim=-1) < CLEARANCE) & (turn * HALF_HEIGHT < DEPTH_TOL)
            quiet &= (slip[..., 2] > -2 * CLEARANCE) & (slip[..., 2] < DEPTH_TOL)
            free = clearance(hand, p, r, margin=1e-6) > 0
            clear = clearance(after, positions, rotations, margin=1e-6) > 0
            seat = new.seated & quiet & ~stable
            supported = new.gap <= 1e-6
            # From within the 2 mm seat, a free descending piece reaches
            # the bottom within a control step under gravity.
            rest = seat & free & clear & (supported | ((new.gap < DEPTH_TOL) & (slip[..., 2] < 0)))
            v = self._blocks(s, "velocity")
            slow = v[..., :3].norm(dim=-1) <= self.rest_linear
            slow &= v[..., 3:].norm(dim=-1) <= self.rest_angular
            # A high end speed with little net rotation indicates a late impact.
            velocity = self._blocks(post, "velocity")
            spin = velocity[..., 3:].norm(dim=-1)
            hit = (spin > self.rest_angular) & (2 * turn < POLICY_DT * spin)
            rising = velocity[..., 2] > self.rest_linear
            # Keep a genuine lift and the upward impulse of a rebound.
            rest &= ~(rising & (slip[..., 2] > POLICY_DT * self.rest_linear))
            bounce = rising & (slip[..., 2] < 0)
            settled = rest & slow & supported & ~hit & ~bounce
            floor = p[..., 2] - new.gap
        pos = torch.where((stable | (sweep & local))[..., None], pose, positions)
        z = torch.where(seat, pos[..., 2].clamp_min(floor - 0.0005), pos[..., 2])
        pos = torch.cat((pos[..., :2], z[..., None]), -1)
        resting = torch.cat((p[..., :2], floor[..., None]), -1)
        pos = torch.where(rest[..., None], resting, pos)
        for i, name in enumerate(BLOCKS):
            g(result, name + "_position").copy_(pos[:, i])
            rot = torch.where(stable[:, i:i + 1], matrix_to_six(carried[:, i]), g(post, name + "_rotation"))
            g(result, name + "_rotation").copy_(torch.where(rest[:, i:i + 1], g(s, name + "_rotation"), rot))
            g(result, name + "_velocity").masked_fill_(settled[:, i:i + 1], 0)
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
        # Each issued command feeds back directly through five successive
        # observations. Average those shortcut gradients in imagination,
        # keeping the observations and the physical feedback path intact.
        action = g(s, "previous_action")
        history = self.obs_dim // self.frame_dim
        feedback = action.detach() + (action - action.detach()) / history
        return geo.frame(
            *self._poses(s, c),
            feedback,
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
        sides = torch.stack(gaps, 1).reshape(-1, len(SHAPES), 2, 2).amin(-1)
        opening = self.gripper.opening(hand)[:, None]
        # A triangle pinched near a vertex can be much narrower than a
        # centred grasp. Test both actual contacts, rejecting deep overlap
        # and a closed empty hand. Keep nominal bands for guidance only.
        shallow = (sides.amin(-1) >= -0.002) & (opening >= 0.002)
        held = self._gate(-sides.amax(-1) - 1e-7, 0.002) * shallow
        return held, between, opening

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
            still = ~active.any(1) | acquire | (carrying & ~loaded)
            move = torch.where(loaded[:, None], move, approach) * ~still[:, None]
            turn = torch.where(loaded[:, None], rotate, turn) * ~still[:, None]
            # Open in place, then rise clear of the seated block before
            # translating or turning for the next pick.
            above = tcp[:, None] - points
            retreat = landed & (above[..., :2].norm(dim=-1) < _CLOSE_DISTANCE)
            # Finish the 10 cm retreat before crossing. A descending hand
            # already en route to the next pick must not be sent back up.
            rising = self.state.get(s, "setpoint_velocity")[:, 2:3] > 0
            retreat &= ((above[..., 2] < 2 * HALF_HEIGHT) | (rising & (above[..., 2] < 0.09))) & ~grip
            withdraw = retreat.any(1) & ~carrying
            rise = (opening > high + CLEARANCE) & retreat
            up = move.new_tensor((0.0, 0.0, 0.10)) * rise.any(1, keepdim=True)
            move = torch.where(withdraw[:, None], up, move)
            turn = turn * ~withdraw[:, None]
            close_distance = torch.where(active & between.bool(), distance, torch.inf).amin(1)
            return move, turn, acquire, carrying, releasing, aligned_drop, high[i], close_distance, withdraw

    def _command_terms(self, s, a, c, post_opening, post_tcp):
        move, turn, acquire, carry, release, aligned_drop, high, distance, withdraw = self._waypoint(s, c)
        carrying, releasing = carry.to(s.dtype), release.to(s.dtype)
        cost = self._gripper_command_cost(a, carrying, releasing, distance)
        # At the aperture both a controlled descent and a stationary release
        # work. The opening credit stays below the closed-seat increment.
        # Use the hinge on the wrong decision, even for saturated commands.
        opened = 1 - self._commands_closed(a)
        cost = torch.where(aligned_drop, -0.01 * opened, cost)
        # Opening takes several ticks. Moving the loaded jaws pulls a seated
        # block back out. Penalize raw commands even beyond actuator saturation.
        steady = release | (aligned_drop & (a[:, 6] >= 0))
        cost = cost + 1.5 * steady * a[:, :6].square().sum(dim=1)
        # Fit sign margins in units of the exploration noise. The four
        # lowering starts and one seated release compete with sixteen
        # carries and four acquisitions in each uniform reset batch.
        raw = a[:, 6].clamp(-1, 1) / 0.1
        unload = release | aligned_drop | withdraw
        empty = ~carry & ~acquire & (distance > 0.04)
        pinch = (carry & ~aligned_drop) * (0.5 + raw).relu().square()
        pinch = pinch + acquire * (1 + raw).relu().square()
        # After contact breaks the hand can reclose before the ten-frame
        # success hold finishes. Keep an extra margin until it clears the block.
        margin = torch.where(withdraw, 2.0, 1.0)
        spread = torch.where(unload, 4.0, 0.5 * empty) * (margin - raw).relu().square()
        switch = pinch + spread
        cost = cost + (switch - switch.detach())
        # Share empty-hand reach with closing, through the first contact tick
        # when the pre-command hold penalty is still inactive.
        travel = 0.5 * (post_opening[:, 0] - high).relu()
        close = acquire * distance_reward(travel) * (1 - self._commands_open(a))
        weight = torch.where(carry, 1.0, 0.5 + 0.5 * close)
        cost = cost + 1.5 * acquire * self._commands_open(a)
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
        guide = advance + 0.5 * rotate + 0.4 * motion - 3.0 * retreat
        # The block is stationary during closure. A full translation command
        # can miss it by several times the 3 mm descent tolerance.
        guide = guide + 5.0 * acquire * advance
        # Inside the hole, correct the measured residual instead of charging
        # every transverse servo correction as an alignment error.
        xy = target[:, :2]
        centre = xy.norm(dim=1) - (xy - step[:, :2]).norm(dim=1)
        guide = guide + 3 * carry * (move[:, 2] < 0) * centre.clamp_max(0)
        dz = DESCENT * POLICY_DT
        lower = -step[:, 2] * self.cfg.position_scale / dz
        progress = ((before[:, 2] - post_tcp[:, 2]) / dz).clamp(-1, 1)
        # Command alone cannot earn descent credit at a blocked hole.
        error = 2 * (xy - step[:, :2]).norm(dim=1) + (rotation - step[:, 3:6]).norm(dim=1)
        insert = 0.4 * progress - 0.3 * (1 - lower).abs() - error
        insert = torch.where(a[:, 6] < 0, insert, 0.0)
        guide = torch.where(aligned_drop, insert, guide)
        guide = (load <= 0.6) * ~release * guide
        # Resolve sub-stride motion in the same units as the switch above.
        # A closed descent already has its own target speed and centring law.
        # Keep this local servo gradient out of the critic's return.
        stride = self.cfg.setpoint_speed * POLICY_DT / self.cfg.position_scale
        aim = torch.cat((target, rotation), 1).clamp(-stride, stride)
        aim = torch.where(steady[:, None], 0.0, aim)
        track = (load <= 0.6) & ~aligned_drop
        # Loaded drift accumulates through ten opening commands. Penalize
        # a quarter-stride error here as much as a full stride in transit.
        gain = torch.where(steady | acquire, 8.0, 0.5 * track)
        servo = gain * ((step - aim) / 0.1).square().sum(1)
        cost = cost + (servo - servo.detach())
        return cost - torch.where(guide > 0, 0.1 * torch.tanh(guide / 0.1), guide), weight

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
        # Keep the near-grasp slope of distance_reward (-11/m) but use
        # an inverse-distance tail. At home the TCP is already in the
        # workspace cost band and a distant first pick needs reach credit.
        reach = (1 + path + 0.5 * torch.tanh(path / 0.05)).reciprocal()
        empty = reach * (0.25 + 0.75 * ((opening[:, 0] >= high) | ready))
        reach = torch.where(holding.bool(), 1.0, empty) * active.any(1)
        distance, alignment = geo.guidance(*(e[row, index] for e in errors))
        carry = holding * (0.06 * distance_reward(distance) + 0.035 * alignment)
        released = self._released(s1, hand, poses, landed, errors[0])
        # Banked credit must not pull on an idle block through its support or speed.
        release = torch.where(held.bool(), released, released.detach())
        # Even if all three neighbours lose their rest bonuses, seating
        # beats hovering open (0.27 - 0.10 - 3 * 0.01 > 0.1275 + 0.01).
        cost, weight = self._command_terms(s, a, c, opening, tcp[0])
        # Four seats pay at most 1.12/s. The guide adds at most 0.10/s,
        # and the low open command at most 0.01/s.
        score = 0.08 * reach * weight + 0.5 * carry + 0.27 * landed.sum(1) + 0.01 * release.sum(1)
        return released.prod(1), POLICY_DT * (score - cost)

    def _task_reward(self, s, a, s1, c):
        frames = IiwaKinematics.frames(self.state.get(s1, "arm_q"))
        return self._imagined_terms(s, a, s1, c, frames, IiwaKinematics.tcp_from_frames(frames))[1]
