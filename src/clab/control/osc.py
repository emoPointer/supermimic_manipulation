"""Batched operational space control of a fixed-base serial arm, in torch.

The control law is the one of the real KUKA client (its `osc_core.py`), for `num_envs`
worlds at once, on one device, without simulator imports:

    tau = J^T (Lambda (kp e + kd de + a_d) + kp_floor e + kd_floor de)
          + N^T (M (kq (q_posture - q) - dq qd) + joint-limit push)
          + joint-limit wall - tool weight

e is the TCP position error and the rotation vector of R_d R^T in the base frame, both saturated;
Lambda = (J M^-1 J^T)^-1 with its inverse's eigenvalues floored, so it stays bounded near
singularities; N^T = I - J^T Lambda J M^-1 is the dynamically consistent null space. The joint-limit
wall is not projected: near a limit the joint wins over the task, the TCP then stops short and the
saturated error keeps the force bounded. Tasks command a target; the tracked setpoint moves towards
it at bounded speed and acceleration, stops on it, and stays inside the workspace.

Coordinates are the arm's fixed base frame, positions in metres, rotations as 3 x 3 matrices.
`M` is the model's, not the simulator's: the same equations run on the robot.

Owns `OscCfg` and `OperationalSpaceController`. The arm model is control.arm; the mjlab action term around this
law is control.actions.OscCartesianAction; the KUKA gains are cell.control.osc_cfg.

    from clab.control.osc import OperationalSpaceController, OscCfg
"""

import math
from dataclasses import dataclass

import torch

from clab.control.arm import BatchedArm, TcpWorkspace, rotation_from_vector, rotation_vector


@dataclass(frozen=True)
class OscCfg:
    """Gains and limits. Per-joint tuples follow the arm's joint order; rotation angles are rad."""

    kp_position: float
    kd_position: float
    kp_rotation: float
    kd_rotation: float
    max_position_error: float
    max_rotation_error: float
    kp_floor: tuple[float, float, float, float, float, float]
    kd_floor: tuple[float, float, float, float, float, float]
    lambda_inverse_min: float
    kq_null: tuple[float, ...]
    dq_null: tuple[float, ...]
    limit_push_margin: float
    limit_push_gain: float
    limit_wall_margin: float
    limit_wall_gain: float
    limit_wall_damping: float
    torque_limit: tuple[float, ...]
    velocity_soft: tuple[float, ...]
    velocity_damping: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    setpoint_speed: float
    setpoint_angular_speed: float
    setpoint_acceleration: float
    setpoint_angular_acceleration: float
    velocity_feedforward: bool = True
    acceleration_feedforward: bool = True
    workspace: TcpWorkspace | None = None

    def __post_init__(self):
        n = len(self.lower)
        for name in (
            "kq_null",
            "dq_null",
            "torque_limit",
            "velocity_soft",
            "velocity_damping",
            "upper",
        ):
            value = getattr(self, name)
            if len(value) != n or not all(math.isfinite(v) for v in value):
                raise ValueError(f"OSC {name} needs {n} finite values")
        for name in ("kp_floor", "kd_floor"):
            if len(getattr(self, name)) != 6 or min(getattr(self, name)) < 0:
                raise ValueError(f"OSC {name} needs six nonnegative values")
        if any(a >= b for a, b in zip(self.lower, self.upper, strict=True)):
            raise ValueError("OSC joint limits must be ordered")
        if min(*self.kq_null, *self.dq_null, *self.velocity_damping) < 0:
            raise ValueError("OSC null-space and velocity gains must be nonnegative")
        for name in (
            "kp_position",
            "kd_position",
            "kp_rotation",
            "kd_rotation",
            "max_position_error",
            "max_rotation_error",
            "lambda_inverse_min",
            "limit_push_margin",
            "limit_wall_margin",
            "setpoint_speed",
            "setpoint_angular_speed",
            "setpoint_acceleration",
            "setpoint_angular_acceleration",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"OSC {name} must be positive and finite")
        if min(self.torque_limit) <= 0 or self.limit_wall_margin >= self.limit_push_margin:
            raise ValueError("OSC torque limits must be positive, the wall inside the push margin")


def approach(error, velocity, speed, acceleration, dt):
    """Velocity for the next step towards `error` (goal - current, per row): speed <= `speed`,
    change <= acceleration dt, braking so that it stops at the goal. Returns (step, new velocity)
    and never passes the goal. Same profile as osc_core.approach on the real client."""
    distance = error.norm(dim=-1, keepdim=True)
    # fastest speed from which braking by acceleration dt per step still stops at the goal
    braking = acceleration * (torch.sqrt(0.25 * dt * dt + 2 * distance / acceleration) - 0.5 * dt)
    goal_velocity = error * (braking.clamp_max(speed) / distance.clamp_min(1e-9))
    change = goal_velocity - velocity
    limit = (acceleration * dt / change.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp_max(1)
    new_velocity = velocity + change * limit
    step = new_velocity * dt
    arrive = step.norm(dim=-1, keepdim=True) >= distance
    return torch.where(arrive, error, step), torch.where(arrive, error / dt, new_velocity)


class OperationalSpaceController:
    """Per-world setpoint state plus the control law; `step` returns joint torques."""

    def __init__(
        self,
        cfg: OscCfg,
        arm: BatchedArm,
        tool_mass: float,
        tool_com: tuple[float, float, float],
        gravity: tuple[float, float, float],
        num_envs: int,
        device: str,
    ):
        self.cfg, self.arm, self.num_envs, self.device = cfg, arm, num_envs, device

        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=device)

        self.tool_mass = tool_mass
        self.tool_com = tensor(tool_com)
        self.gravity = tensor(gravity)[..., None]
        self.kp = tensor((cfg.kp_position,) * 3 + (cfg.kp_rotation,) * 3)
        self.kd = tensor((cfg.kd_position,) * 3 + (cfg.kd_rotation,) * 3)
        self.kp_floor, self.kd_floor = tensor(cfg.kp_floor), tensor(cfg.kd_floor)
        self.kq, self.dq = tensor(cfg.kq_null), tensor(cfg.dq_null)
        self.lower, self.upper = tensor(cfg.lower), tensor(cfg.upper)
        self.torque_limit = tensor(cfg.torque_limit)
        self.velocity_soft = tensor(cfg.velocity_soft)
        self.velocity_damping = tensor(cfg.velocity_damping)
        n = arm.joints
        self.target_position = torch.zeros((num_envs, 3), device=device)
        self.target_rotation = torch.eye(3, device=device).repeat(num_envs, 1, 1)
        self.setpoint_position = self.target_position.clone()
        self.setpoint_rotation = self.target_rotation.clone()
        self.setpoint_velocity = torch.zeros((num_envs, 6), device=device)
        self.setpoint_acceleration = torch.zeros((num_envs, 6), device=device)
        self.posture = torch.zeros((num_envs, n), device=device)
        self.position_error = torch.zeros((num_envs, 3), device=device)
        self.rotation_error = torch.zeros((num_envs, 3), device=device)
        self.unclipped_torque = torch.zeros((num_envs, n), device=device)
        self.torque = torch.zeros((num_envs, n), device=device)

    def tcp_pose(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.arm.tip_pose(self.arm.frames(q))

    def reset(self, env_ids, q: torch.Tensor, posture: torch.Tensor | None = None):
        """Setpoint and target at the measured TCP of q (rows of env_ids), posture default q."""
        p, R = self.tcp_pose(q)
        self.target_position[env_ids] = p
        self.target_rotation[env_ids] = R
        self.setpoint_position[env_ids] = p
        self.setpoint_rotation[env_ids] = R
        self.setpoint_velocity[env_ids] = 0
        self.setpoint_acceleration[env_ids] = 0
        self.posture[env_ids] = q if posture is None else posture
        self.position_error[env_ids] = 0
        self.rotation_error[env_ids] = 0
        self.unclipped_torque[env_ids] = 0
        self.torque[env_ids] = 0

    def set_target(self, position: torch.Tensor, rotation: torch.Tensor):
        workspace = self.cfg.workspace
        self.target_position[:] = position if workspace is None else workspace.clamp(position)
        self.target_rotation[:] = rotation

    def _advance_setpoint(self, dt: float):
        c = self.cfg
        linear, angular = self.setpoint_velocity[:, :3], self.setpoint_velocity[:, 3:]
        step, v = approach(
            self.target_position - self.setpoint_position,
            linear,
            c.setpoint_speed,
            c.setpoint_acceleration,
            dt,
        )
        turn, w = approach(
            rotation_vector(self.target_rotation @ self.setpoint_rotation.transpose(1, 2)),
            angular,
            c.setpoint_angular_speed,
            c.setpoint_angular_acceleration,
            dt,
        )
        self.setpoint_position += step
        self.setpoint_rotation = rotation_from_vector(turn) @ self.setpoint_rotation
        velocity = torch.cat((v, w), -1)
        self.setpoint_acceleration[:] = (velocity - self.setpoint_velocity) / dt
        self.setpoint_velocity[:] = velocity

    def step(self, q: torch.Tensor, qd: torch.Tensor, dt: float) -> torch.Tensor:
        """Advance the setpoint by dt and return the torques (num_envs, joints)."""
        c, arm = self.cfg, self.arm
        self._advance_setpoint(dt)
        frames = arm.frames(q)
        p, R = arm.tip_pose(frames)
        J = arm.jacobian(frames, p)
        M = arm.mass_matrix(frames)
        Jt = J.transpose(1, 2)
        Mi_Jt = torch.cholesky_solve(Jt, torch.linalg.cholesky(M))
        w, V = torch.linalg.eigh(J @ Mi_Jt)
        Lambda = (V / w.clamp_min(c.lambda_inverse_min)[:, None]) @ V.transpose(1, 2)

        e_p = _saturate(self.setpoint_position - p, c.max_position_error)
        e_r = _saturate(
            rotation_vector(self.setpoint_rotation @ R.transpose(1, 2)), c.max_rotation_error
        )
        self.position_error[:], self.rotation_error[:] = e_p, e_r
        e = torch.cat((e_p, e_r), -1)
        xd = (J @ qd[..., None])[..., 0]
        de = self.setpoint_velocity - xd if c.velocity_feedforward else -xd
        a = self.kp * e + self.kd * de
        if c.acceleration_feedforward:
            a = a + self.setpoint_acceleration
        F = (Lambda @ a[..., None])[..., 0] + self.kp_floor * e + self.kd_floor * de

        below, above = self.lower - q, q - self.upper
        margin = c.limit_push_margin
        push = (below + margin).clamp_min(0) - (above + margin).clamp_min(0)
        posture = self.kq * (self.posture - q) - self.dq * qd
        tau0 = (M @ posture[..., None])[..., 0] + c.limit_push_gain * push
        task_part = Lambda @ (Mi_Jt.transpose(1, 2) @ tau0[..., None])
        tau_null = tau0 - (Jt @ task_part)[..., 0]

        margin = c.limit_wall_margin
        depth = (below + margin).clamp_min(0) - (above + margin).clamp_min(0)
        wall = c.limit_wall_gain * depth - c.limit_wall_damping * (depth != 0) * qd
        tool = arm.weight_torque(frames, self.tool_com, self.tool_mass, self.gravity)
        tau = (Jt @ F[..., None])[..., 0] + tau_null + wall - tool

        excess = torch.sign(qd) * (qd.abs() - self.velocity_soft).clamp_min(0)
        self.unclipped_torque[:] = tau - self.velocity_damping * excess
        self.torque[:] = torch.minimum(
            torch.maximum(self.unclipped_torque, -self.torque_limit), self.torque_limit
        )
        return self.torque


def _saturate(v: torch.Tensor, limit: float) -> torch.Tensor:
    return v * (limit / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)).clamp_max(1)
