"""The differentiable SuperMimic transition and deployable actor frame for the KUKA cell.

Use `mdp.inputs(s, a, c)` for the dynamics network and `mdp.integrate(s, delta, a, c)`
for its endpoint. The environment and replay own the measured plant and native success.
Positions are metres in iiwa_link_0, angles radians, velocities per second. Relative
commands and object rotation increments are left-multiplied in base axes.
For compiled float32 ramps, set `TRITON_DEFAULT_FP_FUSION=0` before launching
and use a separate Inductor cache when changing this option. This preserves
the measured live controller precision near setpoint arrival.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from clab.cell.control import POLICY_DT, imp_action_cfg
from clab.rl.kinematics import (
    IiwaKinematics,
    SetpointState,
    _mm3,
    _rotation_from_vector,
    gripper_target_step,
    guard_margins,
    propagate_setpoint,
    relative_target,
    spring_load,
    workspace_margins,
)
from clab.rl.latency import applied_action


class Fields:
    """Ordered, half-open column slices of a packed per-world tensor."""

    def __init__(self, widths):
        self.widths = dict(widths)
        self.slices = {}
        self.size = 0
        for name, width in self.widths.items():
            self.slices[name] = slice(self.size, self.size + width)
            self.size += width

    def get(self, values, name):
        return values[..., self.slices[name]]

    def pack(self, values):
        return torch.cat([values[name].flatten(1) for name in self.slices], -1)

    def contract(self):
        return {name: [part.start, part.stop] for name, part in self.slices.items()}


_ROBOT_FIELDS = (
    ("arm_q", 7),
    ("arm_dq", 7),
    ("gripper_q", 8),
    ("gripper_dq", 8),
)
_OBJECT_FIELDS = (
    ("object_position", 3),
    ("object_rotation", 6),
    ("object_velocity", 6),
)
_CONTROLLER_FIELDS = (
    ("q_des", 7),
    ("qdot_des", 7),
    ("command_velocity", 7),
)
PREDICTED_FIELDS = _ROBOT_FIELDS + _OBJECT_FIELDS + _CONTROLLER_FIELDS
_ANALYTIC_FIELDS = (
    ("setpoint_position", 3),
    ("setpoint_rotation", 6),
    ("setpoint_velocity", 6),
    ("gripper_target", 1),
)
_BOOKKEEPING = (("previous_action", 7), ("clock", 1), ("success_count", 1))
MODEL_FIELDS = PREDICTED_FIELDS + _ANALYTIC_FIELDS
STATE_FIELDS = MODEL_FIELDS + _BOOKKEEPING
STATE = Fields(STATE_FIELDS)
_HINGE_FIELDS = _ROBOT_FIELDS + (("hinge_q", 1), ("hinge_dq", 1)) + _CONTROLLER_FIELDS
HINGE_DELTA = Fields(_HINGE_FIELDS)
HINGE_STATE = Fields(_HINGE_FIELDS + _ANALYTIC_FIELDS + _BOOKKEEPING)
COMMAND_FIELDS = (
    ("setpoint_translation", 3),
    ("setpoint_turn", 3),
    ("new_setpoint_velocity", 6),
    ("new_gripper_target", 1),
    ("relative_delta", 6),
    ("commands_open", 1),
)


def matrix_to_six(rotation):
    return rotation[..., :, :2].mT.flatten(-2)


def six_to_matrix(six):
    x = F.normalize(six[..., :3], dim=-1)
    y = F.normalize(six[..., 3:] - (x * six[..., 3:]).sum(-1, keepdim=True) * x, dim=-1)
    return torch.stack((x, y, torch.linalg.cross(x, y)), -1)


def rotation_vector(rotation):
    """Shortest rotation vector in radians for physical increments."""
    xx, xy, xz = rotation[..., 0, :].unbind(-1)
    yx, yy, yz = rotation[..., 1, :].unbind(-1)
    zx, zy, zz = rotation[..., 2, :].unbind(-1)
    # Each row is the same unit quaternion scaled by four times one component.
    rows = torch.stack(
        (
            torch.stack((1 + xx + yy + zz, zy - yz, xz - zx, yx - xy), -1),
            torch.stack((zy - yz, 1 + xx - yy - zz, xy + yx, xz + zx), -1),
            torch.stack((xz - zx, xy + yx, 1 - xx + yy - zz, yz + zy), -1),
            torch.stack((yx - xy, xz + zx, yz + zy, 1 - xx - yy + zz), -1),
        ),
        -2,
    )
    index = rows.diagonal(dim1=-2, dim2=-1).argmax(-1)
    quat = rows.gather(-2, index[..., None, None].expand(*index.shape, 1, 4)).squeeze(-2)
    quat = F.normalize(quat, dim=-1)
    quat = torch.where(quat[..., :1] < 0, -quat, quat)
    half_angle = torch.atan2(torch.linalg.vector_norm(quat[..., 1:], dim=-1), quat[..., 0])
    return 2 * quat[..., 1:] / torch.sinc(half_angle[..., None] / torch.pi)


def pack_pose(position, rotation):
    """Represent a pose by xyz (metres), then the first and second rotation matrix columns."""
    return torch.cat((position, matrix_to_six(rotation)), -1)


def _pose_in(p, rotation, origin, basis):
    # Keep pose coordinates at FP32 resolution when the MLP enables TF32.
    position = (basis * (p - origin).unsqueeze(-1)).sum(-2)
    relative_rotation = (basis.unsqueeze(-1) * rotation.unsqueeze(-2)).sum(-3)
    return pack_pose(position, relative_rotation)


def actor_frame(
    object_p, object_R, fixture_p, fixture_R, previous_action, arm_q, driver_angle, tcp_p, tcp_R
):
    """Build one 51-D frame from four nine-coordinate poses, action, arm joints and driver angle."""
    return torch.cat(
        (
            _pose_in(object_p, object_R, fixture_p, fixture_R),
            previous_action,
            arm_q,
            driver_angle,
            pack_pose(tcp_p, tcp_R),
            _pose_in(object_p, object_R, tcp_p, tcp_R),
            _pose_in(fixture_p, fixture_R, tcp_p, tcp_R),
        ),
        -1,
    )


def _bounded_square(x, limit=5.0):
    """Extend the square of a nonnegative safety violation along its tangent past limit."""
    return torch.where(x <= limit, x.square(), limit * (2 * x - limit))


class KukaMDP:
    """KUKA rollout with shared controller, actor history, safety costs and success hold."""

    action_dim = 7
    gripper_action_index = 6
    frame_dim = 51
    obs_dim = 5 * frame_dim
    reward_matches_native = False
    # One +10 event plus dense credit; limits extrapolated bootstraps without
    # clipping fitted predictions or actual step rewards.
    bootstrap_limit = 12.0
    rest_linear = 0.03  # m/s, imagined free-object speed caps
    rest_angular = 0.5  # rad/s
    state = STATE
    delta = Fields(
        (name, 3 if name == "object_rotation" else width) for name, width in PREDICTED_FIELDS
    )
    state_dim = state.size
    delta_dim = delta.size

    def __init__(
        self, gripper, context_fields, *, max_steps=400, required_steps=10, action_cfg=None
    ):
        self.gripper = gripper
        self.max_steps = max_steps
        self.required_steps = required_steps
        self.cfg = imp_action_cfg(input_mode="relative") if action_cfg is None else action_cfg
        self.latency_steps = getattr(self.cfg, "latency_steps", (0,))
        self.has_latency = 1 in self.latency_steps
        if self.has_latency:
            context_fields = Fields((*context_fields.widths.items(), ("latency", 1)))
        self.context = context_fields
        self.context_dim = context_fields.size
        model_fields = tuple(self.state.widths.items())[: -len(_BOOKKEEPING)]
        self.input = Fields((*model_fields, *COMMAND_FIELDS, *context_fields.widths.items()))
        self.input_dim = self.input.size
        self._clock = self.state.slices["clock"]
        self.critic_dim = self.critic_width(self.context_dim)
        self.error_floor = torch.full((self.delta_dim,), 1e-2)
        for name in self.delta.slices.keys() & {"object_position", "object_rotation", "hinge_q"}:
            self.error_floor[self.delta.slices[name]] = 1e-3
        # Rare success streaks otherwise shrink empirical std near eps and trigger
        # extreme critic extrapolations. Keep one-tick scaling on the counter slot.
        if type(self).critic_features is KukaMDP.critic_features:
            count = self.state.slices["success_count"].start - self.state.widths["clock"]
            self.critic_std_floor = torch.zeros(self.critic_dim)
            self.critic_std_floor[count] = 1.0

    def _applied_action(self, s, a, c):
        if self.has_latency:
            # The last issued action is the one-step queue. Reset seeds its gripper
            # from the restored command, just as it seeds the actor's action history.
            pending = self.state.get(s, "previous_action")
            latency = self.context.get(c, "latency").squeeze(-1).bool()
            return applied_action(a, pending, latency)
        return a

    def _command(self, s, a):
        g = self.state.get
        # Match the real action term throughout the ten host cycles, including its
        # precision on the final approach to a target.
        dtype = self.cfg.dtype
        stored = g(s, "setpoint_rotation").to(dtype)
        if dtype == torch.float32:
            # The controller accumulates roundoff. Its two measured columns
            # are part of the ramp state; only the missing column is reconstructed.
            x, y = stored.split(3, dim=-1)
            rotation = torch.stack((x, y, torch.linalg.cross(x, y)), dim=-1)
        else:
            rotation = six_to_matrix(stored)
        old = SetpointState(
            g(s, "setpoint_position").to(dtype),
            rotation,
            g(s, "setpoint_velocity").to(dtype),
        )
        scale = (self.cfg.position_scale, self.cfg.orientation_scale)
        p, rot = relative_target(g(s, "arm_q").to(dtype), a, scale)
        new = propagate_setpoint(old, p, rot, self.cfg)
        tendon = gripper_target_step(g(s, "gripper_target"), a[..., 6:7])
        return old, new, tendon

    def inputs(self, s, a, c):
        return self.command_inputs(s, a, c)[0]

    def command_inputs(self, s, a, c):
        """Build network features and keep the same ten-cycle endpoint for state integration."""
        a = self._applied_action(s, a, c)
        old, new, tendon = self._command(s, a)
        pose = a[..., :6].clamp(-1, 1)
        raw = a[..., 6:7]
        soft = raw.sigmoid()
        opened = (raw >= 0).to(raw.dtype) + (soft - soft.detach())
        features = torch.cat(
            (
                s[..., : self.state.slices["previous_action"].start],
                (new.position - old.position).to(s.dtype),
                rotation_vector(_mm3(new.rotation, old.rotation.mT)).to(s.dtype),
                new.velocity.to(s.dtype),
                tendon,
                self.cfg.position_scale * pose[..., :3],
                self.cfg.orientation_scale * pose[..., 3:],
                opened,
                c,
            ),
            -1,
        )
        return features, new, tendon

    def targets(self, s, s1):
        rot = self.state.slices["object_rotation"]
        end = self.state.slices["command_velocity"].stop
        turn = rotation_vector(six_to_matrix(s1[..., rot]) @ six_to_matrix(s[..., rot]).mT)
        return torch.cat(
            (
                s1[..., : rot.start] - s[..., : rot.start],
                turn,
                s1[..., rot.stop : end] - s[..., rot.stop : end],
            ),
            -1,
        )

    def state_error(self, pred, target):
        return self.targets(target, pred)

    def integrate(self, s, delta, a, c):
        _, new, tendon = self._command(s, self._applied_action(s, a, c))
        provisional = self.integrate_command(s, delta, a, new, tendon)
        return self._count_success(provisional, self._candidate(provisional, c))

    def _integrate_plant(self, s, delta):
        rot = self.state.slices["object_rotation"]
        turn = self.delta.slices["object_rotation"]
        end = self.state.slices["command_velocity"].stop
        rotation = _rotation_from_vector(delta[..., turn]) @ six_to_matrix(s[..., rot])
        return torch.cat(
            (
                s[..., : rot.start] + delta[..., : turn.start],
                matrix_to_six(rotation),
                s[..., rot.stop : end] + delta[..., turn.stop :],
            ),
            -1,
        )

    def integrate_command(self, s, delta, a, new, tendon):
        """Integrate the applied endpoint and keep the issued action for history and latency."""
        count = self.state.get(s, "success_count")
        return torch.cat(
            (
                self._integrate_plant(s, delta),
                new.position.to(s.dtype),
                matrix_to_six(new.rotation).to(s.dtype),
                new.velocity.to(s.dtype),
                tendon,
                a,
                self.state.get(s, "clock") + 1,
                count,
            ),
            -1,
        )

    def _count_success(self, provisional, candidate):
        next_count = candidate.unsqueeze(-1) * (self.state.get(provisional, "success_count") + 1)
        return torch.cat((provisional[..., :-1], next_count), -1)

    def observe(self, s, c):
        return self._observe_at_tcp(s, c, IiwaKinematics.tcp_pose(self.state.get(s, "arm_q")))

    def _actor_poses(self, s, c):
        g, h = self.state.get, self.context.get
        return (
            g(s, "object_position"),
            six_to_matrix(g(s, "object_rotation")),
            h(c, "fixture_position"),
            six_to_matrix(h(c, "fixture_rotation")),
        )

    def _observe_at_tcp(self, s, c, tcp):
        g = self.state.get
        return actor_frame(
            *self._actor_poses(s, c),
            g(s, "previous_action"),
            g(s, "arm_q"),
            self.gripper.driver_angle(g(s, "gripper_q")),
            *tcp,
        )

    def advance_obs(self, obs, s1, a, c):
        return torch.cat((obs[..., self.frame_dim:], self.observe(s1, c)), -1)

    @classmethod
    def critic_width(cls, context_dim):
        return cls.state_dim - 1 + context_dim + cls.obs_dim

    def critic_features(self, s, c, obs):
        return torch.cat((s[..., :self._clock.start], s[..., self._clock.stop:], c, obs), -1)

    @staticmethod
    def _gate(margin, scale=0.01):
        soft = torch.sigmoid(margin / scale)
        return (margin >= 0).to(margin.dtype) + (soft - soft.detach())

    def _band(self, value, low, high, scale):
        return self._gate(value - low, scale) * self._gate(high - value, scale)

    @staticmethod
    def _commands_open(a):
        raw = a[..., 6]
        # A correct decision stops receiving a cost gradient past the one-unit margin.
        soft = (raw + 1).clamp_min(0) * 0.5
        return (raw >= 0).to(raw.dtype) + (soft - soft.detach())

    @staticmethod
    def _commands_closed(a):
        raw = a[..., 6]
        soft = (1 - raw).clamp_min(0) * 0.5
        return (raw < 0).to(raw.dtype) + (soft - soft.detach())

    def _stable(self, s):
        v = self.state.get(s, "object_velocity")
        return self._gate(
            self.rest_linear - torch.linalg.vector_norm(v[..., :3], dim=-1)
        ) * self._gate(self.rest_angular - torch.linalg.vector_norm(v[..., 3:], dim=-1))

    @staticmethod
    def action_bound_cost(a):
        """SuperMimicAgent subtracts this hook once per imagined step (weight per second)."""
        pose = (a[..., :6].abs() - 1).relu().square().sum(-1)
        gripper = (a[..., 6].abs() - 3).relu().square()
        return (0.05 * POLICY_DT) * (pose + gripper)

    def _candidate(self, s, c):
        raise NotImplementedError

    def _task_reward(self, s, a, s1, c):
        raise NotImplementedError

    def _imagined_terms(self, s, a, s1, c, frames, tcp):
        return self._candidate(s1, c), self._task_reward(s, a, s1, c)

    def imagine_endpoint(self, s, a, c, obs, delta, new, tendon):
        """Advance one imagination step using a single POST pose and native-style success streak."""
        provisional = self.integrate_command(s, delta, a, new, tendon)
        q = self.state.get(provisional, "arm_q")
        frames = IiwaKinematics.frames(q)
        tcp = IiwaKinematics.tcp_from_frames(frames)
        applied = self._applied_action(s, a, c)
        candidate, task_reward = self._imagined_terms(s, applied, provisional, c, frames, tcp)
        post = self._count_success(provisional, candidate)
        count = self.state.get(post, "success_count").squeeze(-1)
        reward, done = self._reward_from_count(s, a, post, task_reward, count, frames)
        next_obs = torch.cat((obs[..., self.frame_dim:], self._observe_at_tcp(post, c, tcp)), -1)
        return post, reward, done, next_obs

    def reward(self, s, a, s1, c):
        reward, done, _ = self.reward_and_candidate(s, a, s1, c)
        return reward, done

    def reward_and_candidate(self, s, a, s1, c):
        # Captured endpoints carry native success. Diagnose the imagined candidate independently.
        frames = IiwaKinematics.frames(self.state.get(s1, "arm_q"))
        tcp = IiwaKinematics.tcp_from_frames(frames)
        applied = self._applied_action(s, a, c)
        candidate, task_reward = self._imagined_terms(s, applied, s1, c, frames, tcp)
        previous = self.state.get(s, "success_count").squeeze(-1)
        count = candidate * (previous + 1)
        reward, done = self._reward_from_count(s, a, s1, task_reward, count, frames)
        return reward, done, candidate

    def _reward_from_count(self, s, a, s1, task_reward, count, frames=None):
        g = self.state.get
        q = g(s1, "arm_q")
        margins = workspace_margins(guard_margins(q, frames).margins)
        workspace = _bounded_square((1 - margins / 0.03).relu()).sum(-1)
        load = spring_load(q, g(s1, "q_des"), g(s1, "qdot_des"))
        spring = _bounded_square((load - 0.6).relu() / 0.4).sum(-1)
        previous = g(s, "success_count").squeeze(-1)
        reached = self._gate(count - self.required_steps, 0.5)
        success = reached.detach() + 0.02 * (reached - reached.detach())
        event = success * (previous < self.required_steps)
        costs = (
            1e-4 * a.square().sum(-1)
            + 1e-3 * (a - g(s, "previous_action")).square().sum(-1)
            + 1e-2 * g(s1, "arm_dq").square().sum(-1)
            + 0.5 * (workspace + spring)
        ) * POLICY_DT
        reward = task_reward + 10 * event - costs
        # An episode time limit truncates real collection; its value is bootstrapped.
        return reward, success

    def contract(self):
        contract = {
            "task": self.task,
            "coordinates": "iiwa_link_0; actor pose = xyz, rotation column 0, rotation column 1",
            "reward_mode": "imagined_endpoint",
            "state_dim": self.state_dim,
            "context_dim": self.context_dim,
            "input_dim": self.input_dim,
            "delta_dim": self.delta_dim,
            "action_dim": self.action_dim,
            "obs_dim": self.obs_dim,
            "critic_dim": self.critic_dim,
            "state_fields": self.state.contract(),
            "context_fields": self.context.contract(),
            "input_fields": self.input.contract(),
            "delta_fields": self.delta.contract(),
            "max_steps": self.max_steps,
            "required_steps": self.required_steps,
            "controller_dtype": str(self.cfg.dtype).removeprefix("torch."),
        }
        if self.has_latency:
            contract.update(
                latency_steps=list(self.latency_steps), pending_action_field="previous_action"
            )
        return contract
