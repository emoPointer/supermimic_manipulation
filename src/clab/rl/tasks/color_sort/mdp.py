"""Imagine three sequential color matches without a privileged round counter.

Use ColorSortMDP(gripper, fields).reward(s, a, s1, c). Positions and twists
use iiwa_link_0 (SI), rotations use two matrix columns from wxyz poses.
Real success and pad contacts belong to the native simulation.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch

from clab.cell.control import GRIPPER_SPEED, POLICY_DT
from clab.cell.workspace import TABLE_Z
from clab.env.task import REST_ANGULAR, REST_LINEAR, rotation_z
from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.kinematics import IiwaKinematics, SetpointState, _rotation_from_vector, spring_load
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
_CUBES = ("object", *(f"cube_{color}" for color in EXTRA))
_WIDTH = 2 * native.CUBE_HALF
# A loaded 45 mm cube compresses each soft pad by about 0.275 mm.
_LOADED = _WIDTH - 0.00055
# Symmetric equilibrium in radians, rounded from the 16,000 loaded
# over-tray / lowered snapshots of the original training split.
_LOADED_Q = (0.40727, 0.00051, 0.40475, -0.40112) * 2
_HORIZON = round(native.TASK.horizon_s / POLICY_DT)
_PREDICTED = PREDICTED_FIELDS + tuple(
    (f"cube_{color}_{field}", width)
    for color in EXTRA
    for field, width in (("position", 3), ("rotation", 6), ("velocity", 6))
)


@dataclass(frozen=True, kw_only=True)
class _Command(SetpointState):
    floor: torch.Tensor
    centred: torch.Tensor


class _Target(NamedTuple):
    landed: torch.Tensor
    settling: torch.Tensor
    active: torch.Tensor
    holding: torch.Tensor
    releasing: torch.Tensor
    distance: torch.Tensor
    opening: torch.Tensor
    approach: torch.Tensor
    descent: torch.Tensor
    turn: torch.Tensor
    carry: torch.Tensor
    lower: torch.Tensor


def _hand_bottom(hand):
    """Lowest point across the gripper's oriented boxes, in base-frame metres."""
    centre, axes, half = hand.collision_boxes()
    bottom = centre[..., 2] - (axes[..., 2, :].abs() * half).sum(-1)
    return bottom.amin(1, keepdim=True)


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
    hold_cost = 0.05
    # Even an infinite sequence of maximal unfinished steps returns
    # at most 7.3625 at gamma=0.99. Success on tick 16 alone pays 8.60.
    progress_limit = 1.0
    bootstrap_limit = 6.0

    @staticmethod
    def action_bound_cost(a):
        # A binary decision has the same unit margin as the pose axes.
        # A larger logit adds no grip but makes reversal harder to learn.
        excess = (a.abs() - 1).relu()
        return POLICY_DT * (0.5 * excess[..., :6].sum(-1) + 0.35 * excess[..., 6])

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

    def command_inputs(self, s, a, c):
        features, new, tendon = super().command_inputs(s, a, c)
        # Carry known support planes into both WM fitting and imagination.
        # The inscribed disk is independent of tray yaw and colour.
        with torch.no_grad():
            pairs = self._pairs(s, c)
            cubes = torch.stack([pair[0] for pair in pairs], 1)
            trays = torch.stack([pair[2] for pair in pairs], 1)
            distance = (cubes[:, :, None, :2] - trays[:, None, :, :2]).norm(dim=-1)
            inside = distance < native.INNER_HALF
            top = torch.where(inside, trays[:, None, :, 2] + native.TRAY_FLOOR, TABLE_Z)
            floor = top.amax(-1) + native.CUBE_HALF
            centred = distance.amin(2) < geo.CLEARANCE
        command = _Command(
            new.position, new.rotation, new.velocity, new.acceleration, floor=floor, centred=centred
        )
        return features, command, tendon

    def integrate(self, s, delta, a, c):
        _, new, tendon = self.command_inputs(s, a, c)
        provisional = self.integrate_command(s, delta, a, new, tendon)
        return self._count_success(provisional, self._candidate(provisional, c))

    def integrate_command(self, s, delta, a, new, tendon):
        """Resolve predicted finger penetration and slip under tendon preload."""
        post = super().integrate_command(s, delta, a, new, tendon)
        g = self.state.get
        (tcp0, wrist0), hand0 = self._tcp_and_hand(s)
        (tcp, wrist), hand = self._tcp_and_hand(post)
        p = torch.stack([g(s, name + "_position") for name in _CUBES], 1)
        p1 = torch.stack([g(post, name + "_position") for name in _CUBES], 1)
        with torch.no_grad():
            width, predicted = self.gripper.opening(hand0), self.gripper.opening(hand)
            rotation = torch.stack([six_to_matrix(g(s, n + "_rotation")) for n in _CUBES], 1)
            stroke = wrist0[:, None, :, 1]
            face = (rotation[..., :2] * stroke[..., None]).sum(-2).abs().amax(-1)
            grasp = p + p.new_tensor((0, 0, native.GRASP_HEIGHT))
            # During a closing stroke the cube can slide along the pad face.
            # Check overlap along the face separately from centring across
            # the jaws. A spherical 12 mm gate loses these eccentric picks.
            gap = grasp - tcp0[:, None]
            index = torch.arange(len(s), device=s.device), gap.norm(dim=-1).argmin(1)
            # A tilted or compressed grasp can leave the nominal width band
            # while both opposing pads still touch.
            previous = geo.jaw_gaps(self._pads(hand0), (p[index], rotation[index]))
            pinched = ((width >= _LOADED - 0.0002) & (width < _WIDTH)) | (
                (previous.amin(1) >= -(_WIDTH - _LOADED)) & (previous.amax(1) <= 0)
            )
            along = (gap * wrist0[:, None, :, 0]).sum(-1).abs()
            near = (
                (along < native.CUBE_HALF)
                & (gap[..., 2] > -0.012)
                & (gap[..., 2] < native.CUBE_HALF)
            )
            aligned = near & (face > 0.98) & (wrist0[:, 2, 2:3] < -0.98)
            # Only a closing stroke can acquire a cube. A commanded opening
            # can still carry it until the tendon has unloaded.
            loaded = tendon > self.gripper.driver_angle(g(s, "gripper_q")) + 0.02
            closing = loaded & (tendon >= g(s, "gripper_target")) & (width[:, None] >= _WIDTH)
            lateral = ((p - tcp0[:, None]) * stroke).sum(-1).abs()
            # A single moving pad can centre the cube before the second
            # makes contact. Require it to start inside the open jaws.
            sweep = aligned & closing & (lateral < 0.5 * (width[:, None] - _WIDTH) + 0.0005)
            entry = sweep & (predicted[:, None] <= _WIDTH)
            contact = aligned & loaded & (entry | (pinched[:, None] & (lateral < 0.0005)))
            # A tilted cube can contact both soft pads off the midline.
            # Preserve a physical pinch and one-sided first touch instead
            # of snapping either to a symmetric hinge configuration.
            turns = torch.stack([g(post, n + "_rotation") for n in _CUBES], 1)
            jaws = geo.jaw_gaps(self._pads(hand), (p1[index], six_to_matrix(turns[index])))
            shallow = jaws.amin(1) >= -(_WIDTH - _LOADED)
            bilateral = shallow & (jaws.amax(1) <= 0)
            sweeping = shallow & (predicted > _WIDTH) & ~pinched
            # The learned joints can shear the four-bar linkage even at a
            # plausible width. Only project an inconsistent loaded stroke.
            q = s.new_tensor(_LOADED_Q)
            shear = (g(post, "gripper_q") - q).abs().amax(1)
            # The first impact still has nonzero hinge velocity. Preserve
            # that transient unless the learned fingers pass through the cube.
            inconsistent = (predicted > _LOADED + 0.0001) | (shear > 0.01)
            impact = contact.any(1) & ~bilateral & (
                (predicted < _LOADED - 0.0002) | (pinched & inconsistent)
            )

        # Keep the tendon state so opening still takes physical time.
        result = post.clone()
        g(result, "gripper_q").copy_(torch.where(impact[:, None], q, g(post, "gripper_q")))
        g(result, "gripper_dq").copy_(torch.where(impact[:, None], 0.0, g(post, "gripper_dq")))

        # Limit small spurious slips on an established pinch. Allow an
        # impact, eccentric grasp or loss of preload to break the constraint.
        rigid = tcp[:, None] + (p - tcp0[:, None]) @ (wrist0 @ wrist.mT)
        slip = p1 - rigid
        local = 2 * self.cfg.setpoint_speed * POLICY_DT
        # The closing pads can still slide over a supported cube. Preserve
        # that motion and submillimetre slip under a shallow bilateral load.
        travel = slip.norm(dim=-1)
        stable = contact & pinched[:, None] & (travel < local)
        stable &= ~bilateral[:, None] | (~closing & (travel > 0.001))
        corrected = torch.where(stable[..., None], rigid + slip.clamp(-0.0002, 0.0002), p1)
        axis = wrist[:, None, :, 1]
        offset = ((corrected - tcp[:, None]) * axis).sum(-1)
        margin = 0.0002 + 0.5 * (predicted[:, None] - _WIDTH).relu() * ~contact
        centre = (contact | sweep) & ~(bilateral | sweeping)[:, None]
        shift = centre * (offset - offset.clamp(-margin, margin))
        corrected = corrected - shift[..., None] * axis
        # Brake against the tray during descent. The TCP prediction can
        # overshoot by a centimetre here. During lift-off the cube's own
        # velocity lags the hand, so retain the rigid pinch instead.
        speed = torch.stack(
            [g(s, n + "_velocity")[:, 2] + g(post, n + "_velocity")[:, 2] for n in _CUBES], 1
        )
        estimate = (p[..., 2] + 0.5 * POLICY_DT * speed).clamp_min(new.floor - 0.0005)
        tray = new.floor > TABLE_Z + native.CUBE_HALF
        descending = tcp[:, 2:3] < tcp0[:, 2:3]
        braking = stable & tray & descending & (slip[..., 2].abs() > 0.0002)
        z = torch.where(braking, estimate, corrected[..., 2])
        corrected = torch.cat((corrected[..., :2], z[..., None]), -1)
        # Lifting one colour can induce a fictitious impulse on a distant
        # resting cube of another colour. Preserve the supported pose only
        # when neither the gripper nor a neighbouring cube can strike it.
        with torch.no_grad():
            v = torch.stack([g(s, n + "_velocity") for n in _CUBES], 1)
            quiet = (v[..., :3].norm(dim=-1) < REST_LINEAR) & (v[..., 3:].norm(dim=-1) < REST_ANGULAR)
            flat = (rotation[..., 2, 2] > 0.999) & ((p[..., 2] - new.floor).abs() < 0.001)
            far = (p - tcp0[:, None]).norm(dim=-1) > 0.10
            neighbours = ((p[:, :, None] - p[:, None]).norm(dim=-1) < 0.09).sum(-1)
            # Submillimetre predictions on either side of the support
            # plane can inject spin. Preserve a rebound or a large impulse.
            vz = torch.stack([g(post, n + "_velocity")[:, 2] for n in _CUBES], 1)
            rebound = (p1[..., 2] < new.floor) & (vz > 0.05)
            alone = (neighbours == 1) & ((p1 - p).norm(dim=-1) < local)
            # On the way to the next cube, the pads can already be well
            # above the previous landing while still inside the TCP radius.
            clear_above = torch.minimum(_hand_bottom(hand0), _hand_bottom(hand)) - p[..., 2]
            overhead = new.centred & (clear_above > native.CUBE_HALF + local)
            isolated = quiet & flat & (far | overhead) & alone & ~rebound

            # A short, nearly upright drop onto the interior of a tray
            # dissipates the residual motion. Never settle a pinch, a rim
            # strike or a cube still in flight. Keep the native rest tests.
            clear = (jaws.amin(1) > 0) & (predicted > self.held_band[1])
            released = clear[:, None] & (tendon <= g(s, "gripper_target")) & ~loaded
            slow = (v[..., :2].norm(dim=-1) < 0.05) & (v[..., 3:].norm(dim=-1) < 1.0)
            falling = (v[..., 2] > -0.25) & (v[..., 2] < 0.03)
            level = (rotation[..., 2, 2] > 0.99) & ((p[..., 2] - new.floor).abs() < 0.008)
            impact = (p1[..., 2] <= new.floor + 0.001) & (vz <= 0.05)
            nearest = torch.arange(len(_CUBES), device=s.device) == index[1][:, None]
            seat = nearest & new.centred & level & impact & slow & falling & released & ~far & alone
            yaw = torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])
            upright = matrix_to_six(rotation_z(yaw.flatten())).reshape_as(turns)
        seated = torch.cat((p[..., :2], new.floor[..., None]), -1)
        for i, name in enumerate(_CUBES):
            fixed = isolated[:, i:i + 1]
            for field, prediction, settled in (
                ("_position", corrected[:, i], seated[:, i]),
                ("_rotation", g(post, name + "_rotation"), upright[:, i]),
                ("_velocity", g(post, name + "_velocity"), 0.0),
            ):
                key = name + field
                value = torch.where(seat[:, i:i + 1], settled, prediction)
                g(result, key).copy_(torch.where(fixed, g(s, key), value))
        return result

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
        probes = geo.hand_boxes(hand)
        for pair, key in zip(pairs, velocities, strict=True):
            v = self.state.get(s, key)
            support, clear = geo.contact_margins(hand, pair, probes)
            free = straight_through_gate(clear > 0, clear, 0.002)
            clearance.append(free)
            result.append(
                self._gate(REST_LINEAR - v[:, :3].norm(dim=-1))
                * self._gate(REST_ANGULAR - v[:, 3:].norm(dim=-1), 0.1)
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

    def _settling(self, s, error, held):
        # A landing impact can briefly compress the contact below the
        # height band. A cube tilted up on the rim still needs recovery.
        v = torch.stack([self.state.get(s, n + "_velocity") for n in _CUBES], 1)
        moving = (v[..., :3].norm(dim=-1) > REST_LINEAR) | (v[..., 3:].norm(dim=-1) > REST_ANGULAR)
        inside = (error[..., :2].abs() < native.INNER_HALF).all(-1)
        impact = (error[..., 2] < -0.01) & (error[..., 2] > -native.CUBE_HALF)
        return ~held.bool() & moving & inside & impact

    def _target(self, s, pairs, hand, tcp):
        held, between, opening = self._pinches(hand, pairs)
        error = torch.stack([geo.offset(pair) for pair in pairs], 1)
        landed = geo.placed(error)
        cube = torch.stack([pair[0] for pair in pairs], 1)
        grasp = cube + cube.new_tensor((0, 0, native.GRASP_HEIGHT))
        distance = (tcp[0][:, None] - grasp).norm(dim=-1)
        grip = self._transport_grip(held, opening, distance, error)
        releasing = (held * landed).amax(1)
        settling = self._settling(s, error, held)
        skip = landed.bool() | settling
        active = geo.active(pairs, tcp[0], grip, skip) & ~releasing.bool()[:, None]
        # Only the selected cube contributes pose gradients. Hold at the tray
        # until the pinch opens, then immediately aim at the nearest unfinished cube.
        index = torch.arange(len(cube), device=cube.device), active.int().argmax(1)
        rotation = torch.stack([pair[1] for pair in pairs], 1)[index]
        pick, descent, turn = geo.approach(*tcp, *geo.grasp_pose(cube[index], rotation))
        carry, lower = geo.carry(error[index])
        basis = torch.stack([pair[3] for pair in pairs], 1)[index]
        return _Target(
            landed,
            settling,
            active.any(1),
            (active * grip).sum(1),
            releasing,
            torch.where(active & between.bool(), distance, torch.inf).amin(1),
            opening,
            pick,
            descent,
            turn,
            (basis @ carry[..., None]).squeeze(-1),
            lower,
        )

    def _command_terms(self, s, a, s1, c, position):
        tcp, hand = self._tcp_and_hand(s)
        with torch.no_grad():
            pairs = self._pairs(s, c)
            pre = self._target(s, pairs, hand, tcp)
            carrying = pre.holding.bool()
            tendon = self.state.get(s, "gripper_target")[:, 0]
            closing = tendon > 0
            acquiring = (
                ~carrying & (pre.distance < torch.where(closing, native.CUBE_HALF, 0.004))
                & (pre.opening >= self.held_band[0]) & (pre.turn.norm(dim=-1) < 0.15)
            )
            # Clear the table before crossing. Blend the horizontal servo
            # in over the final command length to avoid a stall below hover.
            scale = self.cfg.position_scale
            blend = (1 + pre.carry[:, 2:] / scale).clamp(0, 1)
            # Preserve lift height across the table. Brake at the expert's
            # 4 mm release clearance instead of driving into the tray floor.
            height = pre.carry[:, 2]
            z = torch.where(pre.lower > 0, height.clamp_max(0), height - 0.004)
            carry = torch.cat((pre.carry[:, :2] * blend, z[:, None]), 1)
            lifting = carrying & (height < -scale)
            crossing = carrying & (pre.lower > 0)
            # Bilateral contact precedes full preload by several commands.
            # Do not start lifting during that part of the closing stroke.
            # A premature opening also lowers the tendon target. Do not
            # mistake unloading a held cube for the initial closing stroke.
            was_closing = self.state.get(s, "previous_action")[:, 6] < 0
            loading = lifting & closing & was_closing & (tendon < self.cfg.gripper_closed)
            # A missed regrasp can pinch a tray wall. Below the cube's
            # loaded width, open in place before trying to lift off the rim.
            trays = torch.stack([pair[2] for pair in pairs], 1)
            axes = torch.stack([pair[3] for pair in pairs], 1)
            local = ((tcp[0][:, None] - trays)[..., None] * axes).sum(-2)
            rim = (local[..., :2].abs().amax(-1) - native.TRAY_HALF).abs() < native.CUBE_HALF
            low = local[..., 2] < geo.HEIGHT + native.GRASP_HEIGHT + scale
            snag = (pre.opening < self.held_band[0]) & (rim & low).any(1)
            steady = acquiring | loading | snag
            offset = torch.where(carrying[:, None], carry, pre.approach)
            offset = offset * ~steady[:, None]
            # Finish opening in place, then rise before turning or
            # travelling sideways past the just-released cube.
            cubes = torch.stack([p[0] for p in pairs], 1)
            delta = tcp[0][:, None] - cubes
            above = (pre.landed.bool() | pre.settling) & (delta[..., :2].norm(dim=-1) < native.TRAY_HALF)
            clearance = delta[..., 2] - native.GRASP_HEIGHT
            retreat = (above & (clearance < 0.05)).any(1) & ~carrying & ~snag
            # Above the previous tray the next goal is a different cube.
            # Keep the jaws open and cross the rim before descending.
            departing = above.any(1) & pre.active & ~carrying & ~acquiring & ~snag
            # After the last release there is no active pick. Still clear
            # the cube with open pads throughout the native success hold.
            clearing = retreat & (pre.opening > self.held_band[1])
            unloading = retreat & closing
            releasing = pre.releasing.bool() | unloading
            rise = offset.new_tensor((0, 0, -scale))
            offset = torch.where(retreat[:, None], rise, offset)
            offset = offset * ~unloading[:, None]
            move = (-offset / scale).clamp(-1, 1)
            turn = (pre.turn / self.cfg.orientation_scale).clamp(-1, 1)
            turn = turn * ~(carrying | steady | retreat)[:, None]
            load = spring_load(
                self.state.get(s, "arm_q"), self.state.get(s, "q_des"), self.state.get(s, "qdot_des")
            ).amax(1)
            # Until unloading finishes, charge drift once, as during contact.
            moving = (pre.active | clearing) & ~unloading & (load <= 0.6)
            # Once centred, keep enough grip to descend but stop reinforcing
            # closure. An unloading hand must finish opening before moving.
            close = acquiring | carrying
            release = releasing | clearing | departing | snag
        cost = self._gripper_command_cost(a, close.to(s.dtype), pre.releasing, pre.distance)
        cost = torch.where(carrying & ~crossing, 0.5 * cost, cost)
        cost = cost + snag * self.early_release_penalty * self._commands_closed(a)
        # The actuator only sees a sign. Fit a margin of one exploration
        # standard deviation during each stroke and half that in transit.
        raw = a[:, 6].clamp(-1, 1) / 0.1
        opening = release | (~close & (pre.distance > 0.04))
        margin = torch.where(acquiring | loading | release, 1.0, 0.5)
        pinch = (acquiring | crossing) * (margin + raw).relu().square()
        unpin = opening * (margin - raw).relu().square()
        switch = pinch + torch.where(release, 2 * unpin, unpin)
        cost = cost + (switch - switch.detach())
        weight = torch.where(close, 1.0, 0.5)
        # One progress budget across all six axes.
        stride = self.cfg.setpoint_speed * POLICY_DT
        step = a[:, :6].clamp(-1, 1)
        # Resolve small commands within half a policy stride. The gain is
        # the decrease in squared target error, normalized across axes.
        ratio = 2 * scale / stride
        target = torch.tanh(torch.cat((move, turn), 1) * ratio)
        servo = torch.tanh(step * ratio)
        gain = (2 * target * servo - servo.square()).sum(1)
        advance = gain / target.square().sum(1).clamp_min(1)
        error = offset + (position - tcp[0])
        travel = ((offset.norm(dim=1) - error.norm(dim=1)) / stride).clamp(-1, 1)
        # Reversing the command at rim contact is too late. Outside the
        # inscribed clearance, charge the raw downward command even beyond
        # clipping and the remaining braking distance in policy strides.
        velocity = self.state.get(s1, "setpoint_velocity")[:, :3]
        speed2 = torch.where(steady, velocity.square().sum(1), (-velocity[:, 2]).relu().square())
        brake = speed2 / (2 * self.cfg.setpoint_accel)
        transit = crossing | departing
        cost = cost + self.early_release_penalty * (
            transit * (-a[:, 2]).relu() * scale / stride + (transit | steady) * brake / stride
        )
        # Lateral motion away from an aligned pick loses pad overlap just
        # as it consumes clearance on the final descent into a tray.
        aligned = torch.where(carrying, pre.lower == 0, (pre.descent < scale) & (move[:, 2] < 0))
        xy = torch.where(carrying[:, None], pre.carry[:, :2], pre.approach[:, :2])
        outward = (xy + scale * step[:, :2]).norm(dim=1) - xy.norm(dim=1)
        drift = aligned * outward.relu() / stride
        credit = 0.4 * advance + 0.6 * travel - self.early_release_penalty * drift
        cost = cost + 0.5 * (
            steady * (a[:, :3].square().sum(dim=1) + error.norm(dim=1) / stride)
            + (carrying | steady) * step[:, 3:].abs().sum(dim=1)
            + releasing * step.abs().sum(dim=1)
        )
        # Pay only the change in preload. A stalled tendon earns nothing.
        stroke = self.state.get(s1, "gripper_target")[:, 0] - tendon
        direction = (acquiring | loading).to(s.dtype) - releasing.to(s.dtype)
        preload = direction * (stroke / (GRIPPER_SPEED * POLICY_DT)).clamp(-1, 1)
        # Bound positive shaping, never the braking or release costs.
        progress = (moving * credit + 0.5 * preload).clamp_max(self.progress_limit)
        return cost + self._wrist_cost(s1) - progress, weight

    def _wrist_cost(self, s):
        # The wrist can self-contact before the joint soft limit. At
        # 40 deg/s a quarter second of controller lag costs another 10 deg.
        imp = self.cfg.imp
        onset = self.cfg.joint_limits_deg[5] - imp.limit_margin_deg - imp.limit_band_deg
        angle = self.state.get(s, "arm_q")[:, 5]
        speed = self.state.get(s, "arm_dq")[:, 5]
        wrist = torch.maximum(angle.abs(), (angle + 0.25 * speed).abs())
        # One margin into the band outweighs the full dense step.
        excess = (wrist - math.radians(onset)).relu()
        return 2.0 * (excess / math.radians(imp.limit_margin_deg)).square()

    def _imagined_terms(self, s, a, s1, c, frames, tcp):
        hand = self.gripper.from_flange(
            *IiwaKinematics.flange_from_frames(frames), self.state.get(s1, "gripper_q")
        )
        pairs = self._pairs(s1, c)
        end = self._target(s1, pairs, hand, tcp)
        sorted_cubes, released = self._placement_terms(s1, pairs, hand, end.landed)
        # Include the descent in both path lengths. Raising the waypoint by
        # moving sideways cannot shorten the path to the grasp or the tray.
        opened = self._gate(end.opening - self.held_band[1], 0.002).detach()
        ready = torch.where(end.distance < 0.025, 1.0, opened)
        position = distance_reward(end.approach.norm(dim=1) + end.descent)
        orientation = distance_reward(0.15 * end.turn.norm(dim=-1))
        empty = 0.5 * (position + orientation) * (0.25 + 0.75 * ready)
        held = end.holding.detach()
        reach = (held + (1 - held) * empty) * end.active
        carry = end.holding * distance_reward(end.carry.norm(dim=1) + end.lower)
        cost, weight = self._command_terms(s, a, s1, c, tcp[0])
        # Geometric progress survives brief settling motion. Support and rest
        # still gate success. Removing a cube from its tray loses both credits.
        score = (
            0.12 * reach * weight
            + 0.10 * carry
            + 0.48 * end.landed.detach().sum(1)
            + 0.15 * released.detach().sum(1)
        )
        # At most three clear landings, or two and an active pick.
        # (0.25 * 3 * 0.63 + 1) * 0.05 = 0.073625 per unfinished step.
        return sorted_cubes.prod(1), POLICY_DT * (0.25 * score - cost)

    def _task_reward(self, s, a, s1, c):
        frames = IiwaKinematics.frames(self.state.get(s1, "arm_q"))
        return self._imagined_terms(s, a, s1, c, frames, IiwaKinematics.tcp_from_frames(frames))[1]
