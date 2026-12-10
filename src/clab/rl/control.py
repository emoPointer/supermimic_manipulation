"""Relative impedance actions for training in the simulated KUKA cell.

`make_train_env_cfg("box_in_bin").actions["arm"]` builds this action. TCP deltas
use iiwa_link_0 axes (metres and radians after scaling). CLab owns the IK, guard,
spring and gripper dynamics. This term owns per-world episode stops, optional
one-step command latency and the home null-space posture. FP32 logging mode runs
the same tensor stages eagerly on CPU and compiled in the CUDA substep graph.
Reset events restore the gripper from saved states.
"""

import getpass
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MethodType

import mujoco
import numpy as np
import torch

from clab.cell.names import HOME_POSE_DEG
from clab.control.actions import ImpCartesianAction, ImpCartesianActionCfg
from clab.control.arm import rotation_from_vector
from clab.control.impedance import Arm64, ImpedanceController
from clab.env.make import EPISODE_SEEDS
from clab.rl.kinematics import IiwaKinematics
from clab.rl.latency import applied_action, sample_latency, seeded_latency


def _packet_frames(arm, q):
    # The guard and payload gravity use the same measured q in one FRI cycle.
    # IK uses q_des, which is a different chain even in the same cycle.
    if q is arm.packet_q:
        return arm.packet_frames
    return Arm64.frames(arm, q)


def _log_guard_update(self, q, qd, frames=None):
    """The upstream guard geometry and wall law with advisory freeze detection.

    WorkspaceGuard.update masks the force inside the same method that computes
    it. Keep its operations here so a warning can retain the restoring torque.
    """
    c = self.c
    qd = qd.to(c.dtype)
    f = c.arm.frames(q) if frames is None else frames
    p, _ = c.arm.tip_pose(f)
    rows = self._guard_frames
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
    normals = self._guard_normals.expand(len(q), -1, -1)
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
    margins = torch.cat((margins, low[:, :, 2] - self._guard_floors), -1)
    band = self._guard_band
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
    dtype: torch.dtype = torch.float32
    latency_steps: tuple[int, ...] = (0,)

    def __post_init__(self):
        if self.stop_mode not in ("log", "terminate"):
            raise ValueError("Training stop_mode must be log or terminate")
        if self.dtype not in (torch.float32, torch.float64):
            raise ValueError("Training impedance dtype must be torch.float32 or torch.float64")
        if not self.latency_steps or any(step not in (0, 1) for step in self.latency_steps):
            raise ValueError("Control latency choices must be 0 or 1 policy step")
        super().__post_init__()
        if self.input_mode != "relative":
            raise ValueError("Training impedance actions require input_mode='relative'")

    def build(self, env):
        return TrainImpAction(self, env)


class TrainImpAction(ImpCartesianAction):
    """A stopped row finishes its physics step and is cleared by that row's reset."""

    def __init__(self, cfg, env):
        self.stopped = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.latency = None
        if 1 in cfg.latency_steps:
            self.latency = torch.zeros_like(self.stopped)
            self._latency_choices = self.latency.new_tensor(cfg.latency_steps)
            self._latency_seeds = None
        self.would_stop = torch.zeros_like(self.stopped)
        self._flags = self.stopped.new_zeros((4, env.num_envs))
        (
            self.would_stop_guard,
            self.nonfinite,
            self.would_stop_contact,
            self.would_stop_infeasible,
        ) = self._flags.unbind()
        self._home = torch.tensor(HOME_POSE_DEG, dtype=cfg.dtype, device=env.device).deg2rad()
        self._bank_reset_source = None
        self._arm_qadr = None
        self.capture_solver = None
        super().__init__(cfg, env)
        c = self.controller
        c.graph_flags = self._flags
        c.arm.packet_q = c.arm.packet_frames = None
        c.arm.frames = MethodType(_packet_frames, c.arm)
        if cfg.stop_mode == "log":
            g = self.guard
            g._guard_frames = torch.tensor(g.frames, device=env.device)
            g._guard_normals = c.tensor(((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1)))
            g._guard_floors = c.tensor([cfg.floor_z] * 8 + [cfg.finger_floor_z])
            g._guard_band = c.tensor(
                [cfg.band_xy] * 4
                + [cfg.finger_band, cfg.band_xy]
                + [cfg.band_floor] * 8
                + [cfg.finger_band]
            )
            g.update = MethodType(_log_guard_update, g)
            if cfg.dtype == torch.float32:
                self.apply_actions = self._apply_training_actions
                self._physics_tick = self._torque_and_gripper
        c.integrate = MethodType(_integrate, c)
        self.guard_margins = c.q_des.new_zeros((env.num_envs, len(self.guard.labels)))
        # Reset graphs write these persistent TCP buffers for new episodes.
        self._policy_position = torch.empty_like(c.setpoint_position)
        self._policy_rotation = torch.empty_like(c.setpoint_rotation)
        self._workspace_links = torch.tensor(self.guard.frames[:-1], device=env.device)
        if "reset_from_bank" in env.cfg.events:
            source = env.event_manager.get_term_cfg("reset_from_bank").func
            self._prepare_reset_table(source)

    def joint_state(self):
        """Read the seven measured joints without gathering gripper joints first."""
        if self._arm_qadr is None:
            self._arm_qadr = self._entity.indexing.joint_q_adr[self.arm_ids].long()
        data = self._env.sim.data
        return data.qpos.index_select(1, self._arm_qadr), data.qvel.index_select(1, self._dofs)

    def _measured_geometry(self, q):
        # The FP32 workspace reward and hinge capture share the learner's link
        # frames. Evaluation uses the native controller's double-precision FK.
        if self.controller.dtype == torch.float32:
            frames = IiwaKinematics.frames(q)
            p, rot = IiwaKinematics.tcp_from_frames(frames)
        else:
            arm = self.controller.arm
            frames = arm.frames(q)
            p, rot = arm.tip_pose(frames)
        return frames, p, rot

    def policy_geometry(self):
        """Measured link frames and TCP (m, rotation matrix) at the current policy boundary."""
        stamp = self._env._sim_step_counter
        if self._policy_stamp != stamp:
            frames, p, rot = self._measured_geometry(self.joint_state()[0])
            self._policy_position.copy_(p)
            self._policy_rotation.copy_(rot)
            self._policy_frames = frames
            self._policy_stamp = self._tcp_stamp = stamp
        return self._policy_frames, self._policy_position, self._policy_rotation

    def policy_tcp_pose(self):
        """Latest measured TCP, including bank or native episode starts after autoreset."""
        if self._tcp_stamp != self._env._sim_step_counter:
            self.policy_geometry()
        return self._policy_position, self._policy_rotation

    def policy_workspace_margins(self):
        """Thirteen native training margins (m), using the cached FK and the guard hulls."""
        frames, p, _ = self.policy_geometry()
        links = self._workspace_links
        # The reporting cost uses the link, flange and tool hulls; fingers may touch the table.
        z = (frames.rotation[:, links, 2:3, :] @ self.guard.vertices[:-1].transpose(1, 2)).squeeze(
            -2
        )
        height = frames.origin[:, links, 2] + z.masked_fill(~self.guard.valid[:-1], torch.inf).amin(
            -1
        )
        x, y = p[:, 0], p[:, 1]
        c = self.cfg
        tcp = torch.stack(
            (
                x - c.workspace_x[0],
                c.workspace_x[1] - x,
                y - c.workspace_y[0],
                c.workspace_y[1] - y,
                c.workspace_r - p[:, :2].norm(dim=-1),
            ),
            -1,
        )
        return torch.cat((tcp, height - c.floor_z), -1).float()

    @property
    def previous_action(self):
        """Last raw policy command, including the gripper command at reset."""
        return self._raw_actions

    @property
    def pending_action(self):
        """The previous issued action also holds the bank-restored first-step gripper command."""
        return self._raw_actions

    def process_actions(self, actions):
        issued = actions
        if self.latency is not None:
            actions = applied_action(issued, self.pending_action, self.latency)
        self._raw_actions.copy_(issued)
        actions = actions.to(self.controller.dtype)
        delta = actions[:, :6].clamp(-1, 1)
        # The cabinet's relative command uses its own measured TCP geometry.
        p, rotation = self.controller.tcp_pose(self.joint_state()[0])
        self.controller.set_target(
            p + self.cfg.position_scale * delta[:, :3],
            rotation_from_vector(self.cfg.orientation_scale * delta[:, 3:6]) @ rotation,
        )
        self._gripper_goal[:] = torch.where(
            actions[:, 6:7] < 0, self.cfg.gripper_closed, self.cfg.gripper_open
        )

    def compile_training_kernels(self):
        """Fuse the FP32 tensor work before warming the substep graph on its own stream."""
        if self.controller.q_des.is_cuda:
            # Use the learner's no-FMA Triton kernels and a separate Inductor cache.
            os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"
            default = Path(tempfile.gettempdir()) / f"torchinductor_{getpass.getuser()}"
            cache = Path(os.environ.get("TORCHINDUCTOR_CACHE_DIR", default))
            if cache.name != "clab-no-fma":
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache / "clab-no-fma")
        self._host_pre = torch.compile(self._host_pre, fullgraph=True, dynamic=False)
        self._host_post = torch.compile(self._host_post, fullgraph=True, dynamic=False)
        self._physics_tick = torch.compile(self._torque_and_gripper, fullgraph=True, dynamic=False)

    def _host_pre(self, q, qd):
        c = self.controller
        measured = Arm64.frames(c.arm, q)
        wall, margins = self.guard.update(q, qd, measured)
        self.guard_margins.copy_(margins)
        return measured, wall, c.step_pre(q, self.cfg.host_dt)

    def _host_post(self, q, qd, wall, pre, U, singular, Vh):
        c = self.controller
        c.step_post(q, self.cfg.host_dt, pre, U, singular, Vh)
        c.overlay.copy_((c.overlay + wall).clamp(-c.torque_limit, c.torque_limit))
        self.would_stop_contact.logical_or_(c.contact_s >= self.cfg.imp.contact_timeout_s)
        self.would_stop_infeasible.logical_or_(c.infeasible)
        self.would_stop.copy_(
            self.would_stop_guard | self.would_stop_contact | self.would_stop_infeasible
        )
        self.stopped.copy_(self.nonfinite)
        self.cabinet.push()
        return self._torque_and_gripper(q, qd, 0)

    def _torque_and_gripper(self, q, qd, phase):
        torque = self.cabinet.torque(q, qd, phase)
        self._gripper_target.add_(
            (self._gripper_goal - self._gripper_target).clamp(
                -self._gripper_step, self._gripper_step
            )
        )
        return torque

    def _apply_training_actions(self):
        q, qd = self.joint_state()
        if self._phase == 0:
            measured, wall, pre = self._host_pre(q, qd)
            J = pre[-1]
            factors = (
                torch.linalg.svd(J, full_matrices=False)
                if self.capture_solver is None
                else self.capture_solver(J)
            )
            # Native step_post reads these same measured frames for payload gravity.
            arm = self.controller.arm
            arm.packet_q, arm.packet_frames = q, measured
            torque = self._host_post(q, qd, wall, pre, *factors)
            arm.packet_q = arm.packet_frames = None
        else:
            torque = self._physics_tick(q, qd, self._phase)
        # The training arm uses only applied force. Entity reset clears the effort target.
        self._env.sim.data.qfrc_applied[:, self._dofs] = torque.to(q.dtype)
        self._entity.set_tendon_len_target(self._gripper_target, tendon_ids=self.tendon_ids)
        self._phase = (self._phase + 1) % self._host_substeps

    def apply_actions(self):
        q, qd = self.joint_state()
        if self._phase == 0:
            c = self.controller
            c.arm.packet_frames = Arm64.frames(c.arm, q)
            c.arm.packet_q = q
            wall, margins = self.guard.update(q, qd)
            self.guard_margins.copy_(margins)
            dt = self.cfg.host_dt
            if self.capture_solver is None:
                c.step(q, dt)
            else:
                # Same reduced SVD as the native controller, on the capture stream.
                pre = c.step_pre(q, dt)
                c.step_post(q, dt, pre, *self.capture_solver(pre[-1]))
            c.arm.packet_q = c.arm.packet_frames = None
            c.overlay[:] = (c.overlay + wall).clamp(-c.torque_limit, c.torque_limit)
            if self.cfg.stop_mode == "terminate":
                self.would_stop_guard.logical_or_(self.guard.frozen)
            self.would_stop_contact.logical_or_(c.contact_s >= self.cfg.imp.contact_timeout_s)
            self.would_stop_infeasible.logical_or_(c.infeasible)
            self.would_stop.copy_(
                self.would_stop_guard | self.would_stop_contact | self.would_stop_infeasible
            )
            self.stopped.copy_(self.nonfinite)
            if self.cfg.stop_mode == "terminate":
                self.stopped |= self.would_stop if self.cfg.contact_stop else self.would_stop_guard
            self.cabinet.push()
        torque = self.cabinet.torque(q, qd, self._phase)
        self._env.sim.data.qfrc_applied[:, self._dofs] = torque.to(q.dtype)
        self._entity.set_joint_effort_target(torch.zeros_like(q), joint_ids=self.arm_ids)
        self._gripper_target += (self._gripper_goal - self._gripper_target).clamp(
            -self._gripper_step, self._gripper_step
        )
        self._entity.set_tendon_len_target(self._gripper_target, tendon_ids=self.tendon_ids)
        self._phase = (self._phase + 1) % self._host_substeps

    def _prepare_reset_table(self, event):
        """Compute nominal cabinet inertia and controller TCP for every bank pose and home."""
        model = self._env.sim.mj_model
        home = torch.as_tensor(model.qpos0, device=self.device, dtype=torch.float32).clone()
        home[self._entity.indexing.joint_q_adr.long()] = self._entity.data.default_joint_pos[0]
        positions = home[None]
        if event.num_categories > 1:
            positions = torch.cat((event.bank["qpos"], positions))
        # -1 selects the final home row for every native layout; fixture placement
        # and object position do not enter the fixed-base robot's mass matrix.
        q = positions.index_select(1, self._arm_qadr).to(self.controller.dtype)
        torch._assert_async(torch.isfinite(q).all(), "Impedance reset requires finite joint angles")
        p, rot = self.controller.tcp_pose(q)
        data = mujoco.MjData(model)
        mass = np.empty((model.nv, model.nv))
        diagonal = np.empty((len(q), 7))
        for i, position in enumerate(positions.cpu().numpy()):
            data.qpos[:] = position
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            mujoco.mj_crb(model, data)
            mujoco.mj_fullM(model, data, mass)
            diagonal[i] = mass.diagonal()[self.dofs]
        damping = 2 * torch.sqrt(self.controller.K * self.controller.tensor(diagonal))
        damping[:, 6] = 17.0
        # Cache both reset targets: policy features use the learner's FP32 FK;
        # native impedance setpoints retain the cabinet's own TF32 arithmetic.
        if self.controller.dtype == torch.float32:
            policy_p, policy_r = IiwaKinematics.tcp_pose(q)
        else:
            policy_p, policy_r = p, rot
        self._reset_table = torch.cat(
            (q, p, rot.flatten(1), damping, policy_p, policy_r.flatten(1)), dim=1
        )

    def _reset_packet_state(self, write, source_row):
        q, p, rotation, damping, policy_p, policy_rot = self._reset_table[source_row].split(
            (7, 3, 9, 7, 3, 9), dim=-1
        )
        c = self.controller
        write(c.q_des, q)
        write(c.q_cmd, q)
        write(c.posture, self._home)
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
            write(getattr(c, name), 0)
        for name in ("setpoint_position", "target_position"):
            write(getattr(c, name), p)
        for name in ("setpoint_rotation", "target_rotation"):
            write(getattr(c, name), rotation.reshape(-1, 3, 3))
        write(self.guard.frozen, False)
        write(self.cabinet.D, damping)
        write(self.cabinet.history, q[:, None, :])
        write(self.cabinet.count, 0)
        return policy_p, policy_rot.reshape(-1, 3, 3)

    def reset(self, env_ids=None):
        self._policy_stamp = self._tcp_stamp = -1
        rows = slice(None) if env_ids is None else env_ids
        source = self._bank_reset_source
        if source is None:
            # An explicit action-only reset can start at any measured robot pose.
            super().reset(env_ids)
            self.controller.posture[rows] = self._home
        else:

            def write(field, value):
                field[rows] = value

            self._reset_packet_state(write, source.source_row[rows])
            self._bank_reset_source = None
            self._raw_actions[rows] = 0
            self._gripper_goal[rows] = self.cfg.gripper_open
            self._gripper_target[rows] = self.cfg.gripper_open
            force_rows = rows if env_ids is None else env_ids[:, None]
            self._env.sim.data.qfrc_applied[force_rows, self._dofs] = 0
        self._flags[:, rows] = False
        self.stopped[rows] = False
        self.would_stop[rows] = False
        if self.latency is not None:
            seeds = self._env.extras.get(EPISODE_SEEDS)
            if seeds is None or len(self._latency_choices) == 1:
                count = len(range(self.num_envs)[rows]) if isinstance(rows, slice) else len(rows)
                self.latency[rows] = sample_latency(self._latency_choices, count)
            else:
                # reset_episodes replaces this tensor on explicit reset. Autoresets
                # index cached device flags for the same seeds without a host read.
                if seeds is not self._latency_seeds:
                    self._seeded_latency = seeded_latency(self.cfg.latency_steps, seeds)
                    self._latency_seeds = seeds
                self.latency[rows] = self._seeded_latency[rows]

    def reset_masked(self, mask, goal, target, category, source_row):
        """Reset selected rows without compacting indices or copying the reset mask to the host."""

        def write(field, value):
            selected = mask.view(-1, *([1] * (field.ndim - 1)))
            if isinstance(value, int):
                field.masked_fill_(selected, value)
            else:
                torch.where(selected, value, field, out=field)

        p, rot = self._reset_packet_state(write, source_row)
        write(self._policy_position, p)
        write(self._policy_rotation, rot)
        self._flags.masked_fill_(mask[None], False)
        write(self.stopped, False)
        write(self.would_stop, False)
        if self.latency is not None:
            write(self.latency, sample_latency(self._latency_choices, self.num_envs))
        write(self._gripper_goal, goal)
        write(self._gripper_target, target)
        self._entity.set_tendon_len_target(self._gripper_target, tendon_ids=self.tendon_ids)
        actions = self._env.action_manager
        grip = torch.where(goal[:, 0] == self.cfg.gripper_open, 1.0, -1.0) * (category != 0)
        for history in (
            self.raw_action,
            actions.action,
            actions.prev_action,
            actions.prev_prev_action,
        ):
            write(history[:, :6], 0)
            write(history[:, 6], grip)
        force = self._env.sim.data.qfrc_applied
        force[:, self._dofs] = force[:, self._dofs].masked_fill(mask[:, None], 0)
        self.invalidate_policy_frames()

    def invalidate_policy_frames(self):
        """Invalidate pre-reset link frames after a masked reset or its CUDA graph replay."""
        self._policy_stamp = -1
