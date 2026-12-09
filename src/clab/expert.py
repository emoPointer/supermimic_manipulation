"""Shared scripted expert: batched phase machines over absolute TCP targets, with reusable pick/place skills.

A task expert is a list of `Phase`s. Every world walks that list on its own: a phase's `target` gives the TCP pose
it is steering to, a phase ends when the TCP has arrived (or its own `done` says so) and a world whose phase runs
past `timeout` is marked failed and holds still. Experts read true simulator state; they are demonstrators,
not policies. Skills such as `pick` and `place_object` return phase lists, so tasks compose them.

Frames: base frame, metres. `top_down(yaw)` is the gripper pointing straight down with the fingers opening along
the world y axis rotated by yaw, the pose at home for yaw 0. Motion speed is limited by the OSC setpoint
(0.10 m/s, 0.5 rad/s), so a phase timeout must allow for distance / 0.1 s.

Variation for data generation (`Expert.vary`), after OCBench (arXiv 2610.07056, seohongpark/ocbench oracles): the plan
is randomized, not the actions. Free-space phases marked `travel` follow a cubic Bezier with random side bow and lift
at a per-episode speed, and stop advancing while the TCP lags (OCBench's gates); the skills raise their approach,
lift, hover and retreat heights, shift the approach off the vertical and dwell a little longer at random. Contact and
alignment phases stay exact. `noise` scales it all; 0 gives the deterministic expert.

Owns `Phase`, `Context`, `Expert` and the skills (`settle`, `pick`, `place_object`, `rise`, `go_home`,
`turn_about_z`, `open_gripper`, `close_gripper`, `object_goal_tcp`, `top_down`, `fold_yaw`, `planar_yaw`). It does
not know any task or step the env: collection, rollout and evaluation call `act()` once per policy step.

    from clab.expert import Expert, pick, place_object, settle
    expert = Expert(env, [settle(), *pick(grasp), *place_object("box", goal)])
    expert.vary(1.0, seeds); expert.reset(); action = expert.act()      # (N, 7) absolute TCP action
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.cell.control import POLICY_DT
from clab.control.actions import arm_term
from clab.control.arm import rotation_from_vector, rotation_vector
from clab.env.task import rotation_z

HOME_ROTATION = ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0))  # at HOME_POSE_DEG, checked in tests
OPEN, CLOSE = 1.0, -1.0
GRIPPER_SETTLE_S = 1.2  # full stroke takes 1 s at the placeholder gripper speed
SERVO_GAIN = 0.15  # per policy step, on the TCP's remaining error
SERVO_LIMIT = 0.008  # [m] the OSC's friction droop is about 2 mm; never hide a real fault
SERVO_WINDOW = 0.010  # [m] integrate only near the target: a long move would wind up and overshoot
TRAVEL_SPEED = (0.085, 0.10)  # [m/s] per-episode peak speed along travel curves, at most the OSC's 0.10
TRAVEL_SURGE = 0.2  # the speed along a curve swings by up to +-20 % of its mean, peaking mid-way
TRAVEL_GATE = 0.03  # [m] the curve waits while the TCP is further than this from its reference
TRAVEL_LIFT = 0.03  # [m] largest extra height of the curve's control points, on travels of 3 cm bow or more
RAISE = 0.02  # [m] skills' approach, lift and hover heights grow by up to this with variation
OFF_VERTICAL = 0.015  # [m] the approach point's largest offset from straight over the grasp
DWELL = 0.2  # [s] longest extra wait after settling and gripper moves


@dataclass
class Phase:
    """`target(ctx)` -> TCP position (N, 3) and rotation (N, 3, 3). `gripper` is OPEN, CLOSE or a function of ctx.
    A phase ends when arrived within `tol` m and `rot_tol` rad (arrival ignored if `arrive` is False), `min_time`
    has passed and `done(ctx)` holds, if given. `servo` integrates the TCP's position error into the command, for
    tolerances below the controller's droop. `travel` [m] marks a free-space move: with variation on, the TCP gets
    there on a curve bowing sideways by up to this much; only for phases whose path may change."""

    name: str
    target: Callable
    gripper: float | Callable = OPEN
    tol: float = 0.006
    rot_tol: float = 0.04
    arrive: bool = True
    done: Callable | None = None
    min_time: float = 0.0
    timeout: float = 8.0
    servo: bool = False
    on_enter: Callable | None = None
    travel: float = 0.0


class Context:
    """What phase functions read: measured TCP, gripper and props; `memo` keeps per-world values between phases."""

    def __init__(self, env):
        self.env, self.term = env, arm_term(env)
        self.num_envs, self.device = env.num_envs, env.device
        self.time = torch.zeros(self.num_envs, device=env.device)  # [s] in the current phase
        self.memo: dict[str, torch.Tensor] = {}
        self.noise, self.generator = 0.0, None
        self.generators, self.drawing = None, None  # per-world streams (Expert.vary) and the worlds drawing now
        self.update()

    def update(self):
        self.position, self.rotation = self.term.tcp_pose()
        self.gripper = self.env.scene["robot"].data.tendon_len[:, self.term.tendon_ids].squeeze(-1)

    def pose(self, entity: str, body: str | None = None):
        """World position (N, 3) and rotation (N, 3, 3) of a prop's root, or of one body in it."""
        item = self.env.scene[entity]
        if body is None:
            return item.data.root_link_pos_w, matrix_from_quat(item.data.root_link_quat_w)
        index = item.find_bodies(body)[0][0]
        return item.data.body_link_pos_w[:, index], matrix_from_quat(item.data.body_link_quat_w[:, index])

    def uniform(self, low: float, high: float, shape: tuple = ()) -> torch.Tensor:
        """Per-world uniform draws (N, *shape) in [low, high] from the variation's generator. With per-world
        streams only the worlds in `drawing` (those entering a phase) draw, so a world's plan depends on its own
        seed alone, not on its batch; the other rows are zero and unused."""
        if self.generators is None:
            draw = torch.rand((self.num_envs, *shape), generator=self.generator, device=self.device)
        else:
            draw = torch.zeros((self.num_envs, *shape))
            for world in self.drawing.tolist():
                draw[world] = torch.rand(shape, generator=self.generators[world])
            draw = draw.to(self.device)
        return low + (high - low) * draw

    def jitter(self, low: float, high: float, shape: tuple = ()) -> torch.Tensor:
        """`uniform` times the variation's noise: zeros when it is off, so the expert stays deterministic."""
        if not self.noise:
            return torch.zeros((self.num_envs, *shape), device=self.device)
        return self.noise * self.uniform(low, high, shape)

    def direction(self) -> torch.Tensor:
        """Random horizontal unit vectors (N, 3)."""
        angle = self.uniform(-torch.pi, torch.pi)
        return torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)), -1)

    def remember(self, key: str, ids, value: torch.Tensor):
        if key not in self.memo:
            self.memo[key] = torch.zeros((self.num_envs, *value.shape[1:]), device=self.device, dtype=value.dtype)
        self.memo[key][ids] = value[ids]


def top_down(yaw: torch.Tensor) -> torch.Tensor:
    """Gripper pointing down, fingers opening along world y rotated by `yaw` (N,) -> (N, 3, 3)."""
    rz = rotation_z(yaw)
    return rz @ rz.new_tensor(HOME_ROTATION)


def fold_yaw(yaw: torch.Tensor, period: float) -> torch.Tensor:
    """Symmetric grasp yaw nearest zero (J7 stays central): wrap into [-period / 2, period / 2)."""
    return torch.remainder(yaw + period / 2, period) - period / 2


def planar_yaw(rotation: torch.Tensor) -> torch.Tensor:
    """Yaw of a prop's x axis about world z."""
    return torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])


class Expert:
    """Runs `phases` in every world. Each `act()` advances the machines and returns the (N, 7) absolute action.
    `finished` marks worlds past the last phase, which hold; `failed` marks a timeout and the phase it hit."""

    def __init__(self, env, phases: list[Phase]):
        self.env, self.phases = env, phases
        self.ctx = Context(env)
        self.reset()

    def vary(self, noise: float, seed):
        """Randomize the plan from the next `reset` on, `noise` in [0, 1]; its own generator, so the scene's
        randomization is the same at every noise. `seed` is one int for the batch, or one per world (a sequence):
        each world then draws from its own CPU stream, the plan it gets independent of the other worlds."""
        self.ctx.noise = float(noise)
        if isinstance(seed, int):
            self.ctx.generator = torch.Generator(device=self.ctx.device)
            self.ctx.generator.manual_seed(seed)
            self.ctx.generators = None
        else:
            self.ctx.generators = [torch.Generator().manual_seed(int(s)) for s in seed]

    def reset(self):
        ctx = self.ctx
        ctx.memo.clear()
        ctx.update()
        n, device = ctx.num_envs, ctx.device
        self.index = torch.zeros(n, dtype=torch.long, device=device)
        self.failed = torch.zeros(n, dtype=torch.bool, device=device)
        self.fail_phase = torch.full((n,), -1, dtype=torch.long, device=device)
        self.integral = torch.zeros((n, 3), device=device)
        self.position = ctx.position.clone()
        self.rotation = ctx.rotation.clone()
        self.grip = torch.full((n,), OPEN, device=device)
        ctx.drawing = torch.arange(n)
        surge = ctx.jitter(0.0, TRAVEL_SURGE)
        peak = TRAVEL_SPEED[1] - (TRAVEL_SPEED[1] - TRAVEL_SPEED[0]) * ctx.jitter(0.0, 1.0)
        self.travel_speed, self.travel_surge = peak / (1 + surge), surge  # mean speed along a curve
        self.travel = dict(start=self.position.clone(), start_rotation=self.rotation.clone(),
                           turn=torch.zeros((n, 3), device=device), bend=torch.zeros((n, 2, 3), device=device),
                           length=torch.ones(n, device=device), progress=torch.ones(n, device=device))
        ctx.time[:] = 0
        self._enter(torch.ones(n, dtype=torch.bool, device=device))

    @property
    def finished(self):
        return self.index >= len(self.phases)

    def phase_name(self, world: int) -> str:
        i = int(self.index[world])
        return self.phases[i].name if i < len(self.phases) else "finished"

    def _enter(self, entering: torch.Tensor):
        for i, phase in enumerate(self.phases):
            ids = (entering & (self.index == i)).nonzero().flatten()
            self.ctx.drawing = ids
            if len(ids) and phase.on_enter is not None:
                phase.on_enter(self.ctx, ids)
            if len(ids) and phase.travel and self.ctx.noise:
                self._plan_travel(phase, ids)

    def _plan_travel(self, phase: Phase, ids):
        """Curve from the TCP to the phase's target: control points a third and two thirds along, pushed sideways
        (across the move, or any way for a vertical one) and up; the bends stay fixed if the target moves."""
        ctx, t = self.ctx, self.travel
        position, rotation = phase.target(ctx)
        start = ctx.position
        move = position - start
        across = torch.stack((-move[:, 1], move[:, 0], torch.zeros_like(move[:, 0])), -1)
        flat = across.norm(dim=-1, keepdim=True)
        side = torch.where(flat > 0.05, across / flat.clamp_min(1e-9), ctx.direction())
        bow = torch.minimum(torch.full_like(flat, phase.travel), 0.45 * move.norm(dim=-1, keepdim=True))
        sign = torch.where(ctx.uniform(0.0, 1.0) < 0.5, -1.0, 1.0)[:, None, None]
        size = ctx.noise * bow[:, None] * sign * ctx.uniform(0.7, 1.2, (2, 1))
        lift = ctx.jitter(0.0, TRAVEL_LIFT, (2,)) * float(phase.travel >= 0.03)
        bend = size * side[:, None] + torch.stack((torch.zeros_like(lift),) * 2 + (lift,), -1)
        turn = rotation_vector(ctx.rotation.transpose(-1, -2) @ rotation)
        u = torch.linspace(0.0, 1.0, 17, device=ctx.device)
        points = _bezier(start[:, None], position[:, None], bend[:, None], u[None, :, None])
        length = (points[:, 1:] - points[:, :-1]).norm(dim=-1).sum(-1)
        for key, value in (("start", start), ("start_rotation", ctx.rotation), ("bend", bend), ("turn", turn),
                           ("length", length.clamp_min(1e-3)), ("progress", torch.zeros_like(length))):
            t[key][ids] = value[ids]

    def _travel_reference(self, active, position):
        """Where along its curve the TCP should be now, advancing only while it keeps up."""
        ctx, t = self.ctx, self.travel
        keeping_up = (self.position - ctx.position).norm(dim=-1) < TRAVEL_GATE
        step = self.travel_speed * POLICY_DT / t["length"] * keeping_up
        t["progress"] = torch.where(active, (t["progress"] + step).clamp(max=1.0), t["progress"])
        s = t["progress"]
        u = s - self.travel_surge * torch.sin(2 * torch.pi * s) / (2 * torch.pi)
        reference = _bezier(t["start"], position, t["bend"], u[:, None])
        rotation = t["start_rotation"] @ rotation_from_vector(t["turn"] * u[:, None])
        return reference, rotation, s >= 1.0

    def act(self) -> torch.Tensor:
        ctx = self.ctx
        ctx.update()
        for i, phase in enumerate(self.phases):
            active = (self.index == i) & ~self.failed
            if not active.any():
                continue
            position, rotation = phase.target(ctx)
            error = position - ctx.position
            command, command_rotation = position, rotation
            if phase.travel and ctx.noise:
                reference, reference_rotation, ended = self._travel_reference(active, position)
                command = torch.where(ended[:, None], position, reference)
                command_rotation = torch.where(ended[:, None, None], rotation, reference_rotation)
            if phase.servo:
                near = error.norm(dim=-1, keepdim=True) < SERVO_WINDOW
                correction = self.integral + SERVO_GAIN * error * near
                self.integral = torch.where(active[:, None], correction.clamp(-SERVO_LIMIT, SERVO_LIMIT), self.integral)
            self.position[active] = (command + self.integral * float(phase.servo))[active]
            self.rotation[active] = command_rotation[active]
            grip = phase.gripper(ctx) if callable(phase.gripper) else phase.gripper
            self.grip[active] = torch.as_tensor(grip, dtype=self.grip.dtype, device=ctx.device)
            arrived = torch.ones_like(active)
            if phase.arrive:
                angle = rotation_vector(rotation @ ctx.rotation.transpose(-1, -2)).norm(dim=-1)
                arrived = (error.norm(dim=-1) < phase.tol) & (angle < phase.rot_tol)
            finished = arrived & (ctx.time >= phase.min_time)
            if phase.done is not None:
                finished &= phase.done(ctx)
            finished &= active
            expired = active & ~finished & (ctx.time >= phase.timeout)
            self.fail_phase[expired] = i
            self.failed |= expired
            self.index[finished] += 1
            ctx.time[finished] = -POLICY_DT
            self.integral[finished] = 0
            self._enter(finished)
        ctx.time += POLICY_DT
        return torch.cat((self.position, rotation_vector(self.rotation), self.grip[:, None]), -1)


def _bezier(start, end, bend, u):
    """Cubic Bezier from start to end whose inner control points sit a third and two thirds along, plus `bend`
    (..., 2, 3); u (..., 1) in [0, 1]."""
    first = start + (end - start) / 3 + bend[..., 0, :]
    second = start + 2 * (end - start) / 3 + bend[..., 1, :]
    v = 1 - u
    return v**3 * start + 3 * v**2 * u * first + 3 * v * u**2 * second + u**3 * end


def fixed_pose(position, rotation):
    """A target from constants or tensors, for simple phases."""

    def target(ctx):
        return (torch.as_tensor(position, device=ctx.device, dtype=torch.float32).expand(ctx.num_envs, 3),
                torch.as_tensor(rotation, device=ctx.device, dtype=torch.float32).expand(ctx.num_envs, 3, 3))

    return target


def settle(seconds: float = 0.5) -> Phase:
    """Let reset drops die out, hold where the arm is; up to DWELL longer with variation."""

    def enter(ctx, ids):
        ctx.remember("start_position", ids, ctx.position)
        ctx.remember("start_rotation", ids, ctx.rotation)
        ctx.remember("start_hold", ids, seconds + ctx.jitter(0.0, DWELL))

    return Phase("settle", lambda ctx: (ctx.memo["start_position"], ctx.memo["start_rotation"]),
                 arrive=False, min_time=seconds, done=lambda ctx: ctx.time >= ctx.memo["start_hold"],
                 timeout=seconds + DWELL + 2.0, on_enter=enter)


def close_gripper(seconds: float = GRIPPER_SETTLE_S) -> Phase:
    """Close where the TCP is. The fingers stop on the object or at full stroke."""
    return _gripper_phase("close", CLOSE, seconds)


def open_gripper(seconds: float = GRIPPER_SETTLE_S, name: str = "open") -> Phase:
    return _gripper_phase(name, OPEN, seconds)


def _gripper_phase(name: str, command: float, seconds: float) -> Phase:
    key = f"{name}_hold"

    def target(ctx):
        return ctx.memo[f"{key}_p"], ctx.memo[f"{key}_r"]

    def enter(ctx, ids):
        ctx.remember(f"{key}_p", ids, ctx.position)
        ctx.remember(f"{key}_r", ids, ctx.rotation)
        ctx.remember(f"{key}_t", ids, seconds + ctx.jitter(0.0, DWELL))

    return Phase(name, target, gripper=command, arrive=False, min_time=seconds,
                 done=lambda ctx: ctx.time >= ctx.memo[f"{key}_t"], timeout=seconds + DWELL + 2.0, on_enter=enter)


def pick(grasp: Callable, *, clearance=0.10, lift=0.14, name="pick") -> list[Phase]:
    """`grasp(ctx)` -> TCP position (N, 3) and yaw (N,) on the object. Above it, down, close, up. `clearance` and
    `lift` are heights over the grasp point; the path over it is vertical, so props on the way must be lower. With
    variation both are higher by up to RAISE and the descent starts up to OFF_VERTICAL off the vertical."""
    key = f"{name}_goal"

    def latch(ctx, ids):
        position, yaw = grasp(ctx)
        ctx.remember(f"{key}_p", ids, position)
        ctx.remember(f"{key}_r", ids, top_down(yaw))
        up = torch.stack((torch.zeros_like(position[:, 0]),) * 2 + (torch.ones_like(position[:, 0]),), -1)
        off = ctx.direction() * ctx.jitter(0.0, OFF_VERTICAL)[:, None]
        above = off + up * (clearance + ctx.jitter(0.0, RAISE))[:, None]
        ctx.remember(f"{key}_above", ids, above)
        ctx.remember(f"{key}_lift", ids, up * (lift + ctx.jitter(0.0, RAISE))[:, None])

    def at(offset):
        def target(ctx):
            shift = ctx.memo[f"{key}_{offset}"] if offset else 0.0
            return ctx.memo[f"{key}_p"] + shift, ctx.memo[f"{key}_r"]

        return target

    # Rotate over the object first: the wrist camera mount must not swing into anything low
    return [
        Phase(f"{name}_approach", at("above"), on_enter=latch, tol=0.008, timeout=12.0, travel=0.05),
        Phase(f"{name}_descend", at(None), tol=0.003, timeout=5.0, servo=True),
        close_gripper(),
        Phase(f"{name}_lift", at("lift"), gripper=CLOSE, tol=0.01, timeout=6.0, travel=0.01),
    ]


def object_goal_tcp(ctx, entity: str | Callable, goal_position, goal_rotation=None):
    """TCP pose that puts the held prop's root at the goal, from the prop's actual pose in the hand.
    `entity` is the prop name or `entity(ctx)` -> (position, rotation)."""
    position, rotation = entity(ctx) if callable(entity) else ctx.pose(entity)
    if goal_rotation is None:
        return goal_position + ctx.position - position, ctx.rotation
    in_hand = rotation.transpose(-1, -2) @ ctx.rotation
    tcp_rotation = goal_rotation @ in_hand
    grip_arm = rotation.transpose(-1, -2) @ (ctx.position - position)[..., None]
    return goal_position + (goal_rotation @ grip_arm).squeeze(-1), tcp_rotation


def place_object(entity: str | Callable, goal: Callable, *, hover=0.08, name="place", tol=0.003,
                 open_seconds=GRIPPER_SETTLE_S, retreat=0.10, travel_z=None, timeout=12.0) -> list[Phase]:
    """Carry a held prop over `goal(ctx)` -> root position (N, 3) of the prop when placed, lower it and let go.
    `entity` is the prop name or `entity(ctx)` -> (position, rotation).
    The carry keeps the TCP height of the lift until it is over the goal, unless `travel_z` raises it first."""
    key = f"{name}_tcp"

    def latch(ctx, ids):
        height = ctx.position[:, 2] if travel_z is None else torch.full_like(ctx.position[:, 2], travel_z)
        ctx.remember(f"{key}_height", ids, height)
        ctx.remember(f"{key}_rotation", ids, ctx.rotation)
        ctx.remember(f"{key}_hover", ids, hover + ctx.jitter(0.0, RAISE))

    def over(ctx):
        position, _ = object_goal_tcp(ctx, entity, goal(ctx))
        high = position.clone()
        high[:, 2] = ctx.memo[f"{key}_height"]
        return high, ctx.memo[f"{key}_rotation"]

    def lifted(hovering):
        def target(ctx):
            goal_position = goal(ctx)
            if hovering:
                goal_position = goal_position + ctx.memo[f"{key}_hover"][:, None] * goal_position.new_tensor((0, 0, 1))
            position, _ = object_goal_tcp(ctx, entity, goal_position)
            return position, ctx.memo[f"{key}_rotation"]

        return target

    phases = [
        Phase(f"{name}_carry", over, gripper=CLOSE, on_enter=latch, tol=0.008, timeout=timeout, travel=0.05),
        Phase(f"{name}_hover", lifted(True), gripper=CLOSE, tol=0.005, timeout=7.0, travel=0.01),
        Phase(f"{name}_lower", lifted(False), gripper=CLOSE, tol=tol, timeout=6.0, servo=True),
        open_gripper(open_seconds),
    ]
    if retreat:
        phases.append(rise(retreat, name=f"{name}_retreat"))
    return phases


def rise(height: float, *, name="retreat", timeout=6.0, gripper=OPEN) -> Phase:
    """Straight up from where the phase began (up to RAISE / 2 higher with variation)."""
    key = f"{name}_start"

    def target(ctx):
        up = ctx.memo[f"{key}_h"][:, None] * ctx.memo[f"{key}_p"].new_tensor((0, 0, 1))
        return ctx.memo[f"{key}_p"] + up, ctx.memo[f"{key}_r"]

    def enter(ctx, ids):
        ctx.remember(f"{key}_p", ids, ctx.position)
        ctx.remember(f"{key}_r", ids, ctx.rotation)
        ctx.remember(f"{key}_h", ids, height + ctx.jitter(0.0, RAISE / 2))

    return Phase(name, target, gripper=gripper, on_enter=enter, tol=0.01, timeout=timeout, travel=0.01)


def go_home(*, name="home", timeout=10.0) -> Phase:
    """Back to the start pose, clear of the workspace."""
    return Phase(name, fixed_pose((0.425, 0.0, 0.208), HOME_ROTATION), tol=0.015, rot_tol=0.1, timeout=timeout,
                 travel=0.05)


def turn_about_z(angle: Callable, *, rate: float = 0.4, name="turn", gripper=CLOSE, rot_tol=0.03, timeout=None,
                 extra: float = 4.0, center: Callable | None = None) -> Phase:
    """Rotate the TCP about the world vertical through where it is, by `angle(ctx)` -> (N,) rad latched on entry,
    holding the position. The reference ramps at `rate` rad/s, so turns past pi keep their direction. For knobs,
    keys and lids held on their axis. With `center(ctx)` -> (N, 3) the vertical axis passes through that point
    instead and the TCP swings on the arc around it, as when it holds a door or lid handle."""
    key = f"{name}_start"

    def ramp(ctx):
        total = ctx.memo[f"{key}_angle"]
        return total.sign() * (ctx.time * rate).minimum(total.abs())

    def target(ctx):
        rz = rotation_z(ramp(ctx))
        position = ctx.memo[f"{key}_p"]
        if center is not None:
            pivot = ctx.memo[f"{key}_c"]
            position = pivot + (rz @ (position - pivot)[..., None]).squeeze(-1)
        return position, rz @ ctx.memo[f"{key}_r"]

    def enter(ctx, ids):
        ctx.remember(f"{key}_p", ids, ctx.position)
        ctx.remember(f"{key}_r", ids, ctx.rotation)
        ctx.remember(f"{key}_angle", ids, angle(ctx))
        if center is not None:
            ctx.remember(f"{key}_c", ids, center(ctx))

    def ramped(ctx):
        return ctx.time * rate >= ctx.memo[f"{key}_angle"].abs()

    limit = timeout if timeout is not None else torch.pi / rate + extra
    return Phase(name, target, gripper=gripper, rot_tol=rot_tol, done=ramped, timeout=limit, on_enter=enter)
