"""Predict four free bodies and imagine grasping a broom and sweeping three cubes.

Use SweepMDP(gripper, fields).reward(s, a, s1, c) for imagination only.
Positions and left rotation increments are in iiwa_link_0, metres and radians.
"""

import torch

from clab.cell.control import POLICY_DT
from clab.cell.workspace import TABLE_Z
from clab.env.task import REST_ANGULAR, REST_LINEAR
from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.kinematics import IiwaKinematics, _rotation_from_vector, spring_load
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
from clab.rl.task_geometry import distance_reward
from clab.rl.tasks.sweep import geometry as geo
from clab.tasks.sweep.task import (
    CARRY,
    CUBE_HALF,
    CUBE_RADIUS,
    CUBES,
    GRASP_BELOW_TOP,
    HEAD_HALF,
    SWEEP_GAP,
    SWEEP_SPEED,
    TASK,
)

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
    strict_margins = ("on_table", "broom_clear", "hand_clear")
    gate_widths = {"linear_slow": 0.01, "angular_slow": 0.1}
    early_release_penalty = 0.5
    hold_cost = 0.0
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

    def _resting_cubes(self, s, predicted, tcp, broom):
        """An isolated block at rest cannot receive an impulse from a distant hand."""
        cubes, rotation, v = self._cubes(s)
        quiet = (v[..., :3].norm(dim=-1) < REST_LINEAR) & (v[..., 3:].norm(dim=-1) < REST_ANGULAR)
        supported = (rotation[..., 2, 2] > 0.999) & (
            (cubes[..., 2] - TABLE_Z - CUBE_HALF).abs() < 0.001
        )
        reach = 2 * self.cfg.setpoint_speed * POLICY_DT
        local = (predicted - cubes).norm(dim=-1) < reach
        neighbours = (cubes[:, :, None] - cubes[:, None]).norm(dim=-1) < 2 * CUBE_RADIUS + reach
        far = (cubes - tcp[:, None]).norm(dim=-1) > 0.10
        clear = (cubes - broom[:, None]).norm(dim=-1) > sum(HEAD_HALF) + CUBE_RADIUS + reach
        return quiet & supported & local & far & clear & (neighbours.sum(-1) == 1)

    def _opening_at(self, hinges):
        # The gap is invariant under rigid motion of the flange.
        origin = hinges.new_zeros(len(hinges), 3)
        axes = torch.eye(3, dtype=hinges.dtype, device=hinges.device).expand(len(hinges), 3, 3)
        return self.gripper.opening(self.gripper.from_flange(origin, axes, hinges))

    def _close_fingers(self, s, post, tendon):
        """Bound excess lag during free closure, up to first handle contact."""
        g = self.state.get
        q = g(post, "gripper_q")
        # At constant speed the split tendon's lag is kv/kp seconds (cell.robot).
        # Approximate both four-bars as parallelograms until contact.
        step = self.cfg.gripper_speed * POLICY_DT
        free = tendon - (10 / 100) * self.cfg.gripper_speed
        late = (free - self.gripper.driver_angle(q)).clamp(0, step)
        closing = tendon > g(s, "gripper_target")
        travel = (self._opening_at(q)[:, None] - 0.5 * sum(self.held_band)).relu()
        # Each 2F-85 spring link sweeps at most 67 mm/rad (55 by 37.5 mm).
        correction = torch.minimum(late, travel / (2 * 0.067))
        return q + closing * correction * q.new_tensor((1, 0, 1, -1) * 2)

    def integrate_command(self, s, delta, a, new, tendon):
        """Constrain the loaded handle and the advancing brush in learned rollouts."""
        post = super().integrate_command(s, delta, a, new, tendon)
        g = self.state.get
        p, R = g(s, "object_position"), six_to_matrix(g(s, "object_rotation"))
        predicted = g(post, "object_position")
        (tcp, wrist), hand = self._tcp_and_hand(s)
        q1 = self._close_fingers(s, post, tendon)
        frames = IiwaKinematics.frames(g(post, "arm_q"))
        tcp1, wrist1 = IiwaKinematics.tcp_from_frames(frames)
        hand1 = self.gripper.from_flange(*IiwaKinematics.flange_from_frames(frames), q1)
        turn = wrist1 @ wrist.mT
        carried = tcp1 + (turn @ (p - tcp).unsqueeze(-1)).squeeze(-1)
        # Do not create a pinch or prevent release. A centred, preloaded
        # handle moves with the fingers unless an impact breaks the grasp.
        with torch.no_grad():
            contact, _ = geo.handle_grasp(self._pads(hand), p, R)
            grip = geo.grasp_pose(p, R)[0]
            width = self.gripper.opening(hand)
            closing = tendon[:, 0] >= g(s, "gripper_target")[:, 0]
            nearby = (predicted - carried).norm(dim=1) < 2 * self.cfg.setpoint_speed * POLICY_DT
            stable = (
                contact.bool()
                & (width >= self.held_band[0])
                & (width <= self.held_band[1])
                & self._tight(s)
                & closing
                & ((tcp - grip).norm(dim=1) < 0.010)
                & nearby
            )
            # First contact precedes full preload. Resolve asymmetric squeeze
            # only during closure, without imposing a grasp on an open hand.
            opening = self.gripper.opening(hand1)
            seating = (
                (tendon[:, 0] > g(s, "gripper_target")[:, 0])
                & nearby
                & ((tcp - grip).norm(dim=1) < GRASP_BELOW_TOP)
                & (opening >= self.held_band[0])
                & (opening <= self.held_band[1])
            )
        result = post.clone()
        predicted_R = six_to_matrix(g(post, "object_rotation"))
        centred = geo.seat_handle(self._pads(hand1), predicted, predicted_R)
        predicted = torch.where(seating[:, None], centred, predicted)
        position = torch.where(stable[:, None], carried, predicted)
        rotation = torch.where(stable[:, None, None], turn @ R, predicted_R)
        # Blend the learned instantaneous velocity with the interval mean.
        # The free estimate alone lags a sustained push, while differencing
        # poses alone misses acceleration and amplifies endpoint errors.
        twist = torch.cat((carried - p, rotation_vector(turn)), dim=1) / POLICY_DT
        velocity = g(post, "object_velocity")
        g(result, "object_position").copy_(position)
        g(result, "object_rotation").copy_(matrix_to_six(rotation))
        head_velocity = torch.where(stable[:, None], 0.5 * (twist + velocity), velocity)
        g(result, "object_velocity").copy_(head_velocity)
        g(result, "gripper_q").copy_(torch.where(stable[:, None], g(s, "gripper_q"), q1))
        g(result, "gripper_dq").copy_(torch.where(stable[:, None], 0.0, g(post, "gripper_dq")))
        cubes, rotations, v = self._cubes(post)
        xy, v = geo.push_cubes(
            p, position, rotation, self._cubes(s)[0], cubes, rotations, v, head_velocity
        )
        with torch.no_grad():
            fixed = self._resting_cubes(s, cubes, tcp, p)
        for i, name in enumerate(CUBES):
            new_position = torch.cat((xy[:, i], cubes[:, i, 2:]), 1)
            for field, value in (
                ("position", new_position),
                ("rotation", g(post, name + "_rotation")),
                ("velocity", v[:, i]),
            ):
                key = f"{name}_{field}"
                g(result, key).copy_(torch.where(fixed[:, i : i + 1], g(s, key), value))
        return result

    def _count_success(self, provisional, candidate):
        # Hard run length is unchanged. Each successful contact-free tick
        # contributes one surrogate derivative, not 1, 2, ..., 10 copies.
        previous = self.state.get(provisional, "success_count")[:, 0]
        hard = candidate.detach()
        per_tick = hard + (candidate - hard) / (previous.detach() + 1)
        return super()._count_success(provisional, per_tick)

    def _observe_at_tcp(self, s, c, tcp):
        frame = super()._observe_at_tcp(s, c, tcp)
        relative = geo.cube_frame(*self._cubes(s)[:2], *self._actor_poses(s, c))
        return torch.cat((frame, relative), -1)

    def candidate_margins(self, s, c):
        broom, rotation, square, axes = self._actor_poses(s, c)
        cubes, rotations, v = self._cubes(s)
        inside, table = geo.placement(cubes, rotations, square, axes)
        tool, hand = geo.clearance(self._hand(s), broom, rotation, cubes, rotations)
        # At separation the reconstructed boxes can still overlap by a
        # micron. Keep the strict gap on approach and for stationary teeth.
        face = rotation[:, None, :, 1]
        side = ((cubes - broom[:, None]) * face).sum(-1).sign()
        relative = v[..., :3] - self.state.get(s, "object_velocity")[:, None, :3]
        departing = (relative * face).sum(-1) * side > REST_LINEAR
        tool = tool + departing * 2e-6
        return dict(
            inside=inside.amin(-1),
            on_table=table.amin(-1) - 0.005,
            linear_slow=REST_LINEAR - v[..., :3].norm(dim=-1).amax(-1),
            angular_slow=REST_ANGULAR - v[..., 3:].norm(dim=-1).amax(-1),
            broom_clear=tool.amin(-1),
            hand_clear=hand,
        )

    def _pose(self, s, c):
        return self._actor_poses(s, c)

    def _grasp_from_hand(self, pose, hand):
        opening = self.gripper.opening(hand)
        material, between = geo.handle_grasp(self._pads(hand), *pose[:2])
        # A tilted handle can touch both pads at a gap wider than 27 mm.
        # Bilateral box contact already bounds that gap. Keep the narrower
        # preload band for transporting the handle rigidly in imagination.
        held = material * self._gate(opening - self.held_band[0], 0.002)
        return held, opening, between

    def _loaded_grasp(self, s, pose, hand):
        held, width, between = self._grasp_from_hand(pose, hand)
        g = self.state.get
        with torch.no_grad():
            q, dq = g(s, "gripper_q"), g(s, "gripper_dq")
            angle, speed = self.gripper.driver_angle(q), self.gripper.driver_angle(dq)
            unloading = (g(s, "gripper_target") < angle) & (speed < 0)
            # The tendon can unwind while both pads are still compressed.
            # Extrapolate the hinges by half a tick at the current wrist
            # pose to test separation on the actual tilted handle.
            mid = self.gripper(g(s, "arm_q"), q + 0.5 * POLICY_DT * dq)
            compressed, _ = geo.handle_grasp(self._pads(mid), *pose[:2])
        return held * ~(unloading[:, 0] & ~compressed.bool()), width, between

    def _grasp(self, s, pose):
        return self._loaded_grasp(s, pose, self._hand(s))[:2]

    def _tight(self, s):
        # The 25 mm handle first touches both pads one tick beyond a
        # 16-step rollout. Allow two more ticks of preload before lifting.
        return self.state.get(s, "gripper_target")[:, 0] >= (
            self.cfg.gripper_closed - self.cfg.gripper_speed * POLICY_DT
        )

    def _transport_grip(self, s, held, opening, between, distance):
        # Predicted pads can drift a few mm off the handle during a push.
        # Keep partial guidance only at a loaded width with the tendon tight.
        low, high = self.held_band
        near = self._tight(s) & (opening >= low) & (opening <= high) & (distance < 0.015)
        return torch.maximum(held, near * between * distance_reward(distance))

    def _commands(self, s, a, c, opening, position, head):
        """Score the command at a fixed pre-step target, before contact can drift."""
        (tcp, wrist), hand = self._tcp_and_hand(s)
        with torch.no_grad():
            pose = self._pose(s, c)
            broom, rotation, square, axes = pose
            held, width, between = self._loaded_grasp(s, pose, hand)
            grasp, target = geo.grasp_pose(broom, rotation)
            _, approach, angle = geo.approach(tcp, wrist, grasp, target)
            distance = (tcp - grasp).norm(dim=1)
            # Require a precise first close. Predicted TCP drift during the
            # next 16 ticks must not penalize closing on a handle still between the pads.
            started = self.state.get(s, "gripper_target")[:, 0] > self.cfg.gripper_open
            tolerance = torch.where(started, GRASP_BELOW_TOP, 0.004)
            aligned = (distance < tolerance) & (angle < 0.15) & between.bool()
            carrying = self._transport_grip(s, held, width, between, distance).bool()
            cubes, rotations, _ = self._cubes(s)
            inside, _ = geo.placement(cubes, rotations, square, axes)
            move, turn, push, _ = geo.stroke(broom, rotation, cubes, square, inside)
            # Clear the 30 mm cubes before lateral travel or a wrist turn.
            lift = move[:, 2] > CARRY - 0.035
            move = torch.cat((move[:, :2] * ~lift[:, None], move[:, 2:]), 1)
            turn = turn * ~lift[:, None]
            # Build full tendon preload before starting the first lift.
            loaded = carrying & (self.state.get(s, "gripper_target")[:, 0] >= self.cfg.gripper_closed)
            move = torch.where(loaded[:, None], move, approach * ~aligned[:, None])
            closing = (aligned | carrying) & ~loaded
            move = move * ~closing[:, None]
            turn = torch.where(loaded[:, None], turn, geo.grasp_turn(wrist, target))
            turn = turn * ~closing[:, None]
            scale = self.cfg.position_scale
            # Two ticks of lead at the expert speed. Regulate the bristle
            # height independently even when the end of the stroke is far away.
            lead = 2 * POLICY_DT * SWEEP_SPEED
            along = move[:, :2] / move[:, :2].norm(dim=1, keepdim=True).clamp_min(lead)
            sweep = torch.cat((lead * along, move[:, 2:]), 1)
            pushing = loaded & push
            move = torch.where(pushing[:, None], sweep, move)
            move = (move / scale).clamp(-1, 1)
            turn = (turn / self.cfg.orientation_scale).clamp(-1, 1)
            load = spring_load(
                self.state.get(s, "arm_q"), self.state.get(s, "q_des"), self.state.get(s, "qdot_des")
            ).amax(1)
        step = a[:, :6].clamp(-1, 1)
        # Clip the targets per axis, but keep a vector error: taking signs
        # separately turns even a slight vertical correction into a diagonal
        # push. Regulate wrist rotation independently of translation.
        advance = move.norm(dim=1) - (move - step[:, :3]).norm(dim=1)
        rotate = turn.norm(dim=1) - (turn - step[:, 3:]).norm(dim=1)
        stride = POLICY_DT * torch.where(pushing, SWEEP_SPEED, self.cfg.setpoint_speed)
        error = scale * move - (position - tcp)
        travel = (scale * move.norm(dim=1) - error.norm(dim=1)) / stride
        motion = (load <= 0.6) * (advance + 0.6 * rotate + 0.2 * travel.clamp(-1, 1))
        # TCP travel misses the lever arm from wrist rotation. At contact,
        # measure the teeth themselves, in units of one expert push.
        shift = head - self.state.get(s, "object_position")
        lateral = (shift * rotation[:, :, 0]).sum(1).abs()
        fast = (shift[:, :2].norm(dim=1) - SWEEP_SPEED * POLICY_DT).relu()
        high = (head[:, 2] - TABLE_Z - SWEEP_GAP).relu()
        slip = (fast + lateral + high) / (SWEEP_SPEED * POLICY_DT)
        motion = motion - 0.5 * pushing * slip.clamp_max(2)
        # Finger travel takes most of an imagination horizon. Arrest lateral
        # drift and residual motion before the pads have secured the handle.
        motion = motion - closing * (step.abs().sum(1) + error.norm(dim=1) / stride)
        # Reward the first close and every millimetre of pad travel through
        # contact. The pre-step hold penalty takes over on the following tick.
        pad_travel = 0.5 * (opening - self.held_band[1]).relu()
        opened = self._commands_open(a)
        close = aligned * (1 - opened) * distance_reward(pad_travel)
        weight = torch.where(carrying, 1.0, 0.4 + 0.6 * close)
        cost = self.early_release_penalty * (carrying | closing) * opened
        cost = cost + 0.2 * (~carrying & ~aligned) * self._commands_closed(a)
        return weight, motion - cost

    def _task_reward(self, s, a, s1, c):
        pose = self._pose(s1, c)
        broom, rotation, square, axes = pose
        (tcp, wrist), hand = self._tcp_and_hand(s1)
        grasp, target = geo.grasp_pose(broom, rotation)
        held, opening, between = self._loaded_grasp(s1, pose, hand)
        held = self._transport_grip(s1, held, opening, between, (tcp - grasp).norm(dim=1))
        approach, _, _ = geo.approach(tcp, wrist, grasp, target)
        ready = (opening >= self.held_band[1]) | (
            ((tcp - grasp).norm(dim=1) < 0.025) & between.bool()
        )
        reach = torch.where(held.bool(), 1.0, approach * (0.25 + 0.75 * ready))
        weight, command = self._commands(s, a, c, opening, tcp, broom)
        cubes, rotations, _ = self._cubes(s1)
        inside, table = geo.placement(cubes, rotations, square, axes)
        _, _, _, guide = geo.stroke(broom, rotation, cubes, square, inside)
        # The entry gain exceeds the entire cost of aiming at the next cube.
        swept = geo.entry(inside) * self._gate(table, 0.003)
        # A second cube crossing cannot excuse dragging a seated one back out.
        before, _ = geo.placement(*self._cubes(s)[:2], square, axes)
        lost = (before >= 0) * (geo.entry(before).detach() - swept).relu()
        return POLICY_DT * (
            0.2 * reach * weight
            + held * (0.2 * geo.progress(cubes, square) + 0.15 * guide)
            + 0.36 * swept.sum(-1)
            - lost.sum(-1)
            + command
        )
