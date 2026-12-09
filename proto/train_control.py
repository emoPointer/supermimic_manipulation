"""Relative impedance actions for training in the simulated KUKA cell.

Build with `TrainImpActionCfg(**vars(imp_action_cfg())).build(env)`. TCP deltas
are in iiwa_link_0 axes (metres and radians after scaling). CLab owns the IK,
guard, spring and gripper dynamics. This term owns per-world episode stops,
the home null-space posture and reset-bank gripper initialization.
"""

from dataclasses import dataclass
from types import MethodType

import torch
from clab.cell.names import HOME_POSE_DEG
from clab.control.actions import ImpCartesianAction, ImpCartesianActionCfg, arm_term
from clab.control.arm import rotation_from_vector
from impedance import Cabinet, ImpedanceController, WorkspaceGuard
from mjlab.managers.action_manager import ActionTerm


def _log_guard_update(self, q, qd):
    """The upstream guard geometry and wall law with advisory freeze detection.

    WorkspaceGuard.update masks the force inside the same method that computes
    it. Keep its operations here so a warning can retain the restoring torque.
    """
    c = self.c
    qd = qd.to(c.dtype)
    f = c.arm.frames(q)
    p, _ = c.arm.tip_pose(f)
    rows = self._constant(
        "frames", lambda: torch.tensor(self.frames, device=q.device)
    )  # = the list's rows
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
    normals = self._constant(
        "normals", lambda: c.tensor(((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)))
    ).expand(len(q), -1, -1)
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
    band = self._constant(
        "band",
        lambda: c.tensor(
            [cfg.band_xy] * 4
            + [cfg.finger_band, cfg.band_xy]
            + [cfg.band_floor] * 8
            + [cfg.finger_band]
        ),
    )
    speed = (-(signed @ qd[..., None])[..., 0]).clamp_min(0)
    stop = speed * cfg.guard_react_s + speed**2 / (2 * cfg.guard_stop_accel)
    c.graph_flags[0] |= ((margins < -band) | (margins + band < stop)).any(-1)
    force = torch.where(
        margins < 0, (cfg.k_wall * -margins + cfg.d_wall * speed).clamp_max(cfg.f_wall_max), 0.0
    )
    return (signed.transpose(-1, -2) @ force[..., None])[..., 0], margins


def _integrate(controller, velocity, q, dt):
    # The upstream graph flag is batch-wide. Latch rows before calling its
    # integrator with finite inputs; other worlds follow the same arithmetic.
    failed = controller.graph_flags[1]
    failed.logical_or_(~torch.isfinite(velocity).all(dim=-1))
    mask = failed[:, None]
    controller.qdot_des.masked_fill_(mask, 0)
    controller.command_velocity.masked_fill_(mask, 0)
    ImpedanceController.integrate(controller, velocity.masked_fill(mask, 0), q, dt)


@dataclass(kw_only=True)
class TrainImpActionCfg(ImpCartesianActionCfg):
    """CLab impedance preset with relative policy actions and per-world stops."""

    stop_mode: str = "log"
    dtype: torch.dtype | None = None

    def __post_init__(self):
        if self.stop_mode not in ("log", "terminate"):
            raise ValueError("Training stop_mode must be log or terminate")
        if self.dtype is None:
            self.dtype = torch.float32 if self.stop_mode == "log" else torch.float64
        if self.dtype not in (torch.float32, torch.float64):
            raise ValueError("Training impedance dtype must be torch.float32 or torch.float64")
        super().__post_init__()
        if self.input_mode != "relative":
            raise ValueError("Training impedance actions require input_mode='relative'")

    def build(self, env):
        return TrainImpAction(self, env)


class TrainImpAction(ImpCartesianAction):
    """A stopped row finishes its physics step and is cleared by that row's reset."""

    def __init__(self, cfg, env):
        self.stopped = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.would_stop = torch.zeros_like(self.stopped)
        self._flags = self.stopped.new_zeros((3, env.num_envs))
        self._home = torch.tensor(HOME_POSE_DEG, dtype=cfg.dtype, device=env.device).deg2rad()
        # Bind the prototype core locally; the upstream action used for
        # evaluation and parity checks keeps its own FP64 implementation.
        ActionTerm.__init__(self, cfg, env)
        arm, _ = self._entity.find_joints(cfg.arm_joints, preserve_order=True)
        tendon, _ = self._entity.find_tendons((cfg.gripper_tendon,), preserve_order=True)
        self.arm_ids = torch.tensor(arm, device=self.device)
        self.tendon_ids = torch.tensor(tendon, device=self.device)
        self.controller = ImpedanceController(cfg, self.num_envs, self.device)
        self.guard = WorkspaceGuard(self.controller, cfg.guard_points, cfg.flange_offset)
        self.cabinet = Cabinet(self.controller, cfg.spring_lag, cfg.host_dt, cfg.physics_dt)
        model = env.sim.mj_model
        joints = [model.joint(f"{cfg.entity_name}/{name}").id for name in cfg.arm_joints]
        self.dofs = model.jnt_dofadr[joints].copy()
        self._dofs = torch.tensor(self.dofs, device=self.device)
        self._raw_actions = torch.zeros((self.num_envs, 7), device=self.device)
        self._gripper_goal = torch.full((self.num_envs, 1), cfg.gripper_open, device=self.device)
        self._gripper_target = self._gripper_goal.clone()
        self._gripper_step = cfg.gripper_speed * cfg.physics_dt
        self._host_substeps = round(cfg.host_dt / cfg.physics_dt)
        self._phase = 0
        c = self.controller
        c.graph_flags = self._flags
        if cfg.stop_mode == "log":
            self.guard.update = MethodType(_log_guard_update, self.guard)
        c.integrate = MethodType(_integrate, c)
        self.guard_margins = c.q_des.new_zeros((env.num_envs, len(self.guard.labels)))
        self.reset()

    @property
    def previous_action(self):
        """Last raw policy command, including the gripper command at reset."""
        return self._raw_actions

    def process_actions(self, actions):
        self._raw_actions.copy_(actions)
        actions = actions.to(self.controller.dtype)
        delta = actions[:, :6].clamp(-1, 1)
        p, rotation = self.controller.tcp_pose(self.joint_state()[0])
        self.controller.set_target(
            p + self.cfg.position_scale * delta[:, :3],
            rotation_from_vector(self.cfg.orientation_scale * delta[:, 3:6]) @ rotation,
        )
        self._gripper_goal[:] = torch.where(
            actions[:, 6:7] < 0, self.cfg.gripper_closed, self.cfg.gripper_open
        )

    def apply_actions(self):
        q, qd = self.joint_state()
        if self._phase == 0:
            wall, margins = self.guard.update(q, qd)
            self.guard_margins.copy_(margins)
            c = self.controller
            c.step(q, self.cfg.host_dt)
            c.overlay[:] = (c.overlay + wall).clamp(-c.torque_limit, c.torque_limit)
            if self.cfg.stop_mode == "terminate":
                self._flags[0] |= self.guard.frozen
            if self.cfg.contact_stop:
                self._flags[2] |= self.contact_stopped()
            self.would_stop.copy_(self._flags[0] | self._flags[2])
            self.stopped.copy_(self._flags[1])
            if self.cfg.stop_mode == "terminate":
                self.stopped |= self.would_stop
            self.cabinet.push()
        torque = self.cabinet.torque(q, qd, self._phase)
        self._env.sim.data.qfrc_applied[:, self._dofs] = torque.to(q.dtype)
        self._entity.set_joint_effort_target(torch.zeros_like(q), joint_ids=self.arm_ids)
        self._gripper_target += (self._gripper_goal - self._gripper_target).clamp(
            -self._gripper_step, self._gripper_step
        )
        self._entity.set_tendon_len_target(self._gripper_target, tendon_ids=self.tendon_ids)
        self._phase = (self._phase + 1) % self._host_substeps

    def reset(self, env_ids=None):
        super().reset(env_ids)
        rows = slice(None) if env_ids is None else env_ids
        self.controller.posture[rows] = self._home
        self._flags[:, rows] = False
        self.stopped[rows] = False
        self.would_stop[rows] = False

    def set_gripper(self, ids, goal, target):
        """After reset, restore tendon angles (rad) and seed the action history."""
        goal = torch.as_tensor(goal, device=self.device, dtype=self._gripper_goal.dtype).reshape(
            -1, 1
        )
        target = torch.as_tensor(
            target, device=self.device, dtype=self._gripper_target.dtype
        ).reshape(-1, 1)
        self._gripper_goal[ids] = goal
        self._gripper_target[ids] = target
        command = torch.where(goal[:, 0] > self.cfg.gripper_open, -1.0, 0.0)
        self._raw_actions[ids, 6] = command
        self._env.action_manager.action[ids, 6] = command
        self._env.action_manager.prev_action[ids, 6] = command


def impedance_stopped(env):
    """Per-world failure termination, evaluated after the last physics substep."""
    return arm_term(env).stopped
