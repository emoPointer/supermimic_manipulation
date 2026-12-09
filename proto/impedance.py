"""Batched port of the real client's impedance RUN loop (fri_imp), with its delayed cabinet spring and guard.

Owns `ImpCfg`, `ImpedanceController` (Setpoint, IK on q_des, contact governor; `step` = `step_pre` + SVD +
`step_post`, split for eval.graph_step), `Cabinet` (the joint spring the KUKA cabinet applies, with its lag) and
`WorkspaceGuard` (the hull-point guard that freezes a world). The mjlab action term around it is
control.actions.ImpCartesianAction, which raises `ImpedanceStop`; the KUKA numbers are cell.control.imp_action_cfg.

    from impedance import ImpedanceController
    controller = ImpedanceController(cfg, num_envs=64, device="cuda:0")

No hardware imports. Position/rotation targets and all kinematics are in base axes (metres, radians, N m).
Setpoint is advanced after saving its starting pose, then IK integrates on q_des.
Measured joints enter only the contact governor, payload compensation and guard.
Dynamics feedforward is deliberately unsupported: this implements imp_config_noff.
"""

import math
from dataclasses import dataclass

import torch
from clab.control.arm import ArmFrames, BatchedArm, rotation_from_vector, skew
from cuda_graphs import graph_break


def _reduced_svd(J):
    return torch.linalg.svd(J, full_matrices=False)


def rotvec(R):
    """Use the reference's branches, including its near-pi axis convention."""
    cosine = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    angle = cosine.acos()
    w = torch.stack((R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]), -1)
    regular = angle[:, None] / (2 * angle.sin()[:, None]).clamp_min(1e-30) * w
    B = (R + R.transpose(-1, -2)) / 2 - cosine[:, None, None] * torch.eye(
        3, device=R.device, dtype=R.dtype
    )
    i = B.diagonal(dim1=-2, dim2=-1).argmax(-1)
    axis = B[torch.arange(len(R), device=R.device), i]
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    axis = torch.where((axis * w).sum(-1, keepdim=True) >= 0, axis, -axis)
    return torch.where(
        (angle < 1e-6)[:, None],
        0.5 * w,
        torch.where((math.pi - angle > 1e-4)[:, None], regular, angle[:, None] * axis),
    )


class Arm64(BatchedArm):
    """Build geometric constants directly at the controller precision (upstream uses float64)."""

    def __init__(self, links, tcp, device, dtype=torch.float64):
        self.dtype = dtype
        self.joints = len(links)

        def make(x):
            return torch.tensor(x, device=device, dtype=dtype)

        self.position = make([x.position for x in links])
        self.axis = make([x.axis for x in links])
        from clab.control.arm import _quaternion_rotation

        self.origin_rotation = _quaternion_rotation(make([x.quaternion for x in links]))
        self.skew = skew(self.axis)
        self.tip = make(tcp)

    def frames(self, q):
        q = q.to(self.dtype)
        R = torch.eye(3, device=q.device, dtype=q.dtype).expand(len(q), 3, 3)
        p = torch.zeros((len(q), 3), device=q.device, dtype=q.dtype)
        rotations, origins, axes = [], [], []
        s, c = q.sin()[..., None, None], q.cos()[..., None, None]
        joint = (
            torch.eye(3, device=q.device, dtype=q.dtype)
            + s * self.skew
            + (1 - c) * self.skew @ self.skew
        )
        for k in range(self.joints):
            p = p + R @ self.position[k]
            R = R @ self.origin_rotation[k]
            axes.append(R @ self.axis[k])
            R = R @ joint[:, k]
            rotations.append(R)
            origins.append(p)
        return ArmFrames(torch.stack(rotations, 1), torch.stack(origins, 1), torch.stack(axes, 1))


@dataclass(frozen=True)
class ImpCfg:
    k_ik: float = 12.0
    k_null: float = 0.5
    rotation_length: float = 0.25
    dls_min: float = 0.0001
    dls_max: float = 0.05
    singular_value: float = 0.06
    joint_speed_deg: tuple = (25, 25, 25, 35, 35, 40, 40)
    joint_accel_deg: tuple = (400, 400, 500, 600, 800, 2000, 2000)
    limit_margin_deg: float = 5.0
    limit_band_deg: float = 15.0
    limit_push: float = 1.0
    lead_s: float = 0.0045
    spring_k: tuple = (1000, 1000, 1000, 500, 500, 500, 500)
    spring_torque_limit: tuple = (30, 30, 20, 20, 15, 8, 8)
    contact_timeout_s: float = 0.5
    freeze_speed_deg: float = 4.0
    dynamics_ff: bool = False


def approach(error, velocity, vmax, amax, dt):
    d = error.norm(dim=-1, keepdim=True)
    u = amax * (torch.sqrt(0.25 * dt * dt + 2 * d / amax) - 0.5 * dt)
    goal = error * (u.clamp_max(vmax) / d.clamp_min(1e-30))
    dv = goal - velocity
    v = velocity + dv * (amax * dt / dv.norm(dim=-1, keepdim=True).clamp_min(1e-30)).clamp_max(1)
    arrive = (v * dt).norm(dim=-1, keepdim=True) >= d
    step, v = torch.where(arrive, error, v * dt), torch.where(arrive, error / dt, v)
    return torch.where(d < 1e-12, 0.0, step), torch.where(d < 1e-12, 0.0, v)


def stopping_speed(distance, accel, dt):
    d = (distance - accel * dt * dt / 8).clamp_min(0)
    return 2 * d / (torch.sqrt(dt * dt / 4 + 2 * d / accel) + dt / 2)


class ImpedanceController:
    def __init__(self, cfg, num_envs, device):
        self.cfg, self.imp = cfg, cfg.imp
        self.dtype = cfg.dtype
        if cfg.imp.dynamics_ff:
            raise ValueError("Only the real no-feedforward impedance configuration is supported")
        self.arm = Arm64(cfg.links, cfg.tcp, device, self.dtype)
        self.tensor = lambda x: torch.tensor(x, dtype=self.dtype, device=device)
        self.vmax = self.tensor(self.imp.joint_speed_deg).deg2rad()
        self.amax = self.tensor(self.imp.joint_accel_deg).deg2rad()
        self.soft = self.tensor(cfg.joint_limits_deg).deg2rad() - math.radians(
            self.imp.limit_margin_deg
        )
        self.push_start = self.soft - math.radians(self.imp.limit_band_deg)
        self.K, self.cap = self.tensor(self.imp.spring_k), self.tensor(self.imp.spring_torque_limit)
        self.scale = self.tensor((1, 1, 1, *([self.imp.rotation_length] * 3)))
        self.tool_com, self.gravity = self.tensor(cfg.tool_com), self.tensor(cfg.gravity)[:, None]
        self.torque_limit = self.tensor(cfg.torque_limit)
        for name, size in [
            ("q_des", 7),
            ("q_cmd", 7),
            ("qdot_des", 7),
            ("qddot_des", 7),
            ("command_velocity", 7),
            ("posture", 7),
            ("overlay", 7),
            ("setpoint_velocity", 6),
            ("setpoint_acceleration", 6),
            ("ik_error", 6),
            ("setpoint_position", 3),
            ("target_position", 3),
        ]:
            setattr(self, name, torch.zeros((num_envs, size), dtype=self.dtype, device=device))
        self.setpoint_rotation = torch.eye(3, dtype=self.dtype, device=device).repeat(
            num_envs, 1, 1
        )
        self.target_rotation = self.setpoint_rotation.clone()
        self.contact = torch.zeros_like(self.q_des, dtype=torch.bool)
        self.contact_s = self.q_des[:, 0].clone()
        self.infeasible = self.contact[:, 0].clone()
        # set only while clab.eval.graph_step captures: [frozen, non-finite IK velocity, contact stop]
        self.graph_flags = None

    def tcp_pose(self, q):
        return self.arm.tip_pose(self.arm.frames(q))

    def reset(self, rows, q):
        q = q.to(self.dtype)
        if q.ndim != 2 or q.shape[-1] != 7 or not bool(torch.isfinite(q).all()):
            raise ValueError("Impedance reset requires finite [num_envs, 7] joint angles")
        p, R = self.tcp_pose(q)
        for name in ("q_des", "q_cmd", "posture"):
            getattr(self, name)[rows] = q
        for name in (
            "qdot_des",
            "qddot_des",
            "command_velocity",
            "overlay",
            "setpoint_velocity",
            "setpoint_acceleration",
            "ik_error",
            "contact",
            "contact_s",
            "infeasible",
        ):
            getattr(self, name)[rows] = 0
        self.setpoint_position[rows], self.target_position[rows] = p, p
        self.setpoint_rotation[rows], self.target_rotation[rows] = R, R

    def clamp_target(self, p):
        c = self.cfg
        x, y = p[:, 0].clamp(*c.workspace_x), p[:, 1].clamp(*c.workspace_y)
        factor = (c.workspace_r / torch.hypot(x, y).clamp_min(1e-30)).clamp_max(1)
        return torch.stack(
            ((x * factor).clamp_min(c.workspace_x[0]), y * factor, p[:, 2].clamp_min(c.floor_z)), -1
        )

    def set_target(self, p, R):
        self.target_position[:] = p
        self.target_rotation[:] = R

    def step(self, q, dt, age=0.0):
        pre = self.step_pre(q, dt, age)
        U, singular, Vh = graph_break(_reduced_svd, pre[-1])
        return self.step_post(q, dt, pre, U, singular, Vh)

    # step() is split around the SVD (torch's batched SVD cannot be captured in a CUDA graph): step_pre and step_post
    # run the same operations in the same order, so step() is unchanged; clab.eval.graph_step captures
    # each half and runs the SVD between them.
    def step_pre(self, q, dt, age=0.0):
        if not math.isfinite(dt) or dt <= 0 or dt * self.imp.k_ik >= 1:
            raise ValueError("Invalid impedance cycle time")
        p_start, R_start = self.setpoint_position.clone(), self.setpoint_rotation.clone()
        c = self.cfg
        step, v = approach(
            self.clamp_target(self.target_position) - p_start,
            self.setpoint_velocity[:, :3],
            c.setpoint_speed,
            c.setpoint_accel,
            dt,
        )
        turn, w = approach(
            rotvec(self.target_rotation @ R_start.transpose(-1, -2)),
            self.setpoint_velocity[:, 3:],
            c.setpoint_ang_speed,
            c.setpoint_ang_accel,
            dt,
        )
        if self.graph_flags is not None and isinstance(age, (int, float)):  # no host-to-device copy under capture
            stale = torch.full((), float(age) > c.target_timeout_s, dtype=torch.bool, device=q.device)
        else:
            stale = torch.as_tensor(age, device=q.device) > c.target_timeout_s
        step, turn = (
            torch.where(stale[..., None], 0.0, step),
            torch.where(stale[..., None], 0.0, turn),
        )
        velocity = torch.where(stale[..., None], 0.0, torch.cat((v, w), -1))
        self.setpoint_acceleration[:] = torch.where(
            stale[..., None], 0.0, (velocity - self.setpoint_velocity) / dt
        )
        self.setpoint_velocity[:] = velocity
        self.setpoint_position += step
        self.setpoint_rotation[:] = rotation_from_vector(turn) @ R_start
        frames = self.arm.frames(self.q_des)
        p, R = self.arm.tip_pose(frames)
        J = self.scale[None, :, None] * self.arm.jacobian(frames, p)
        return p_start, R_start, p, R, J

    def step_post(self, q, dt, pre, U, singular, Vh):
        p_start, R_start, p, R, J = pre
        c = self.cfg
        ratio = (1 - (singular[:, -1] / self.imp.singular_value) ** 2).clamp_min(0)
        damping = self.imp.dls_min + (self.imp.dls_max - self.imp.dls_min) * ratio
        inverse = (
            Vh.transpose(-1, -2) * (singular / (singular**2 + damping[:, None] ** 2))[:, None]
        ) @ U.transpose(-1, -2)
        error = torch.cat((p_start - p, rotvec(R_start @ R.transpose(-1, -2))), -1)
        self.ik_error[:] = error
        v0 = self.imp.k_null * (
            self.posture - self.q_des
        ) - self.imp.limit_push * self.q_des.sign() * (
            self.q_des.abs() - self.push_start
        ).clamp_min(0)

        def mv(A, b):
            return (A @ b[..., None])[..., 0]

        velocity = (
            mv(inverse, self.scale * (self.setpoint_velocity + self.imp.k_ik * error))
            + v0
            - mv(inverse, mv(J, v0))
        )
        self.integrate(velocity, q.to(self.dtype), dt)
        self.overlay[:] = (
            -self.arm.weight_torque(self.arm.frames(q), self.tool_com, c.tool_mass, self.gravity)
        ).clamp(-self.torque_limit, self.torque_limit)
        return self.q_cmd

    def integrate(self, velocity, q, dt):
        if self.graph_flags is not None:  # captured: flag it (graph_step re-runs the step eagerly, which raises)
            self.graph_flags[1] |= ~torch.isfinite(velocity).all()
        elif not bool(torch.isfinite(velocity).all()):
            raise ValueError("Non-finite impedance IK velocity")
        a, lead = self.amax, self.imp.lead_s
        lo, hi = (
            -stopping_speed(self.soft + self.q_cmd, a, dt),
            stopping_speed(self.soft - self.q_cmd, a, dt),
        )
        requested = velocity + lead * (velocity - self.qdot_des) / dt
        desired = requested.clamp(torch.maximum(-self.vmax, lo), torch.minimum(self.vmax, hi))
        low, high = q - self.cap / self.K, q + self.cap / self.K
        clo, chi = (
            -stopping_speed(self.q_cmd - low, a, dt),
            stopping_speed(high - self.q_cmd, a, dt),
        )
        limited = desired.clamp(clo, chi)
        self.contact[:] = ((limited - desired).abs() > 1e-10) | (
            (self.q_cmd - q).abs() * self.K >= self.cap
        )
        self.contact_s[:] = torch.where(self.contact.any(-1), self.contact_s + dt, 0.0)
        w = limited.clamp(self.command_velocity - a * dt, self.command_velocity + a * dt)
        self.infeasible[:] = (
            (w < torch.maximum(lo, clo) - 1e-9) | (w > torch.minimum(hi, chi) + 1e-9)
        ).any(-1)
        v = (dt * w + lead * self.qdot_des) / (dt + lead)
        self.qddot_des[:] = (v - self.qdot_des) / dt
        self.qdot_des[:], self.command_velocity[:] = v, w
        self.q_des += dt * v
        self.q_cmd[:] = self.q_des + lead * v
        self.infeasible |= ((self.q_cmd < low - 1e-9) | (self.q_cmd > high + 1e-9)).any(-1)


class Cabinet:
    """Per-world bounded history; same first-packet and analytic slope semantics as delayed_setpoint."""

    def __init__(self, controller, lag, host_dt, physics_dt):
        self.c, self.host_dt, self.physics_dt = controller, host_dt, physics_dt
        self.lag = controller.tensor(lag)
        if min(lag) <= host_dt - physics_dt:
            raise ValueError("Cabinet interpolation would require a future packet")
        self.length = math.ceil(max(lag) / host_dt) + 3
        self.history = controller.q_cmd[:, None, :].repeat(1, self.length, 1)
        self.count = torch.zeros(len(self.history), dtype=torch.long, device=self.history.device)
        self.D = torch.zeros_like(controller.q_cmd)

    def reset(self, rows, q, inertia):
        self.history[rows] = q.to(self.c.dtype)[:, None, :]
        self.count[rows] = 0
        self.D[rows] = 2 * torch.sqrt(self.c.K * inertia)
        self.D[rows, 6] = 17.0

    def push(self):
        self.history[:, :-1] = self.history[:, 1:].clone()
        self.history[:, -1] = self.c.q_cmd
        # Before the first timestamp the reference holds the FIRST SENT packet,
        # which can already differ from the reset anchor.
        self.history[:] = torch.where(
            (self.count == 0)[:, None, None], self.c.q_cmd[:, None], self.history
        )
        self.count += 1

    def command(self, substep):
        # Query relative to the latest packet, at age substep*physics_dt.
        u = (substep * self.physics_dt - self.lag) / self.host_dt
        left = torch.floor(u).long()
        frac = u - left
        index = (self.length - 1 + left).clamp(0, self.length - 2)
        j = torch.arange(7, device=self.history.device)
        a, b = self.history[:, index, j], self.history[:, index + 1, j]
        slope = (b - a) / self.host_dt
        valid = (self.count[:, None] - 1 + left[None]) >= 0
        slope = torch.where(valid, slope, 0.0)
        return a + frac * slope * self.host_dt, slope

    def torque(self, q, qd, substep):
        command, slope = self.command(substep)
        return self.c.K * (command - q.to(self.c.dtype)) + self.D * (slope - qd.to(self.c.dtype)) + self.c.overlay


class WorkspaceGuard:
    """Batched real guard checks and wall torques (hulls include every finger opening).

    Frames here end at link 7; flange-relative hulls are translated once at load.
    A frozen RUN is reported to the adapter; it must stop rather than continue IK.
    """

    def __init__(self, controller, hulls, flange_offset):
        import numpy as np

        self.c = controller
        with np.load(hulls) as data:
            names = [f"link_{i}" for i in range(2, 8)] + ["flange", "tool", "fingers"]
            self.frames = [1, 2, 3, 4, 5, 6, 6, 6, 6]
            points = [
                data[name] + (np.asarray(flange_offset) if i >= 6 else 0)
                for i, name in enumerate(names)
            ]
        # Pad per-body vertices, then gather each body's lowest vertex in one operation.
        length = max(map(len, points))
        vertices = np.zeros((len(points), length, 3))
        valid = np.zeros((len(points), length), dtype=bool)
        for i, p in enumerate(points):
            vertices[i, : len(p)] = p
            valid[i, : len(p)] = True
        self.vertices = controller.tensor(vertices)
        self.valid = torch.tensor(valid, device=self.vertices.device)
        self.moves = controller.tensor([[j <= f for j in range(7)] for f in self.frames])
        self.frozen = torch.zeros(
            len(controller.q_des), dtype=torch.bool, device=self.vertices.device
        )
        self.labels = [
            "TCP x_min",
            "TCP x_max",
            "TCP y_min",
            "TCP y_max",
            "TCP floor",
            "TCP reach",
        ] + [n + " floor" for n in names]
        self._constants = {}

    def _constant(self, name, make):
        """A constant of update(), made once (the config is fixed), so no host-to-device copy per call."""
        if name not in self._constants:
            self._constants[name] = make()
        return self._constants[name]

    def update(self, q, qd):
        c = self.c
        qd = qd.to(self.c.dtype)
        f = c.arm.frames(q)
        p, _ = c.arm.tip_pose(f)
        rows = self._constant("frames", lambda: torch.tensor(self.frames, device=q.device))  # = the list's rows
        R, origins = f.rotation[:, rows], f.origin[:, rows]
        z = torch.einsum("bkc,kpc->bkp", R[:, :, 2, :], self.vertices)
        index = z.masked_fill(~self.valid, float("inf")).argmin(-1)
        points = self.vertices[torch.arange(len(self.frames), device=q.device)[None], index]
        low = (R @ points[..., None])[..., 0] + origins
        J = torch.linalg.cross(
            f.axis[:, None].expand(-1, len(self.frames), -1, -1),
            low[:, :, None] - f.origin[:, None],
        )
        J = J * self.moves[None, :, :, None]
        J = J.transpose(-1, -2)
        Jtcp = c.arm.point_jacobian(f, p)
        radial = torch.cat((p[:, :2], torch.zeros_like(p[:, :1])), -1)
        r = radial.norm(dim=-1)
        normals = self._constant("normals", lambda: c.tensor(
            ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)))).expand(len(q), -1, -1)
        normals = torch.cat((normals, -radial[:, None] / r[:, None, None].clamp_min(1e-9)), 1)
        signed = normals @ Jtcp
        signed = torch.cat((signed, J[:, :, 2, :]), 1)
        cfg = c.cfg
        margins = torch.stack(
            (
                p[:, 0] - cfg.workspace_x[0],
                cfg.workspace_x[1] - p[:, 0],
                p[:, 1] - cfg.workspace_y[0],
                cfg.workspace_y[1] - p[:, 1],
                p[:, 2] - cfg.finger_floor_z,
                cfg.workspace_r - r,
            ),
            -1,
        )
        floors = self._constant("floors", lambda: c.tensor([cfg.floor_z] * 8 + [cfg.finger_floor_z]))
        margins = torch.cat((margins, low[:, :, 2] - floors), -1)
        band = self._constant("band", lambda: c.tensor(
            [cfg.band_xy] * 4
            + [cfg.finger_band, cfg.band_xy]
            + [cfg.band_floor] * 8
            + [cfg.finger_band]
        ))
        speed = (-(signed @ qd[..., None])[..., 0]).clamp_min(0)
        stop = speed * cfg.guard_react_s + speed**2 / (2 * cfg.guard_stop_accel)
        self.frozen |= ((margins < -band) | (margins + band < stop)).any(-1)
        force = torch.where(
            margins < 0, (cfg.k_wall * -margins + cfg.d_wall * speed).clamp_max(cfg.f_wall_max), 0.0
        )
        force = force.masked_fill(self.frozen[:, None], 0.0)  # = force[self.frozen] = 0, without a host sync
        return (signed.transpose(-1, -2) @ force[..., None])[..., 0], margins
