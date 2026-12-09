"""The arm's two mjlab action terms: Cartesian TCP targets over the OSC law or over the impedance controller.

Owns `OscCartesianAction` and `ImpCartesianAction` with their configs, `arm_term(env)` (the lookup every module
uses to reach the arm's term), `ImpedanceStop` and the stopped-world masks. The control laws are control.osc and
control.impedance; the KUKA presets are cell.control.

    from clab.control.actions import ImpedanceStop, arm_term
    arm = arm_term(env); position, rotation = arm.tcp_pose()      # (N, 3) m, (N, 3, 3)

Seven action dimensions per world, in robot-base axes: position, rotation vector, gripper. Relative
actions are normalized, clipped per axis to [-1, 1] and scaled; every policy step re-anchors at the
measured TCP (not the previous target) and rotation left-multiplies the measured orientation.
Absolute actions are metres and rotation-vector radians in the same frame, without scaling. Both
replace the target; the target is clamped into the workspace and the tracked setpoint follows it at
bounded speed and acceleration. The gripper is binary: negative closes, nonnegative opens, and its
tendon target moves at `gripper_speed`.

The controller runs at `host_dt` inside the physics loop and holds its torque in between, as the
real client does on the cabinet's 5 ms FRI cycle. Motor delay is a plant property (actuator
configuration), not part of this term.
"""

import math
from dataclasses import dataclass

# mjlab discovers and constructs task configurations on its first import.
# Bootstrap before an action implementation starts, so plugin factories can
# import it without observing a half-defined configuration class.
import mjlab  # noqa: F401
import mujoco
import numpy as np
import torch
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from clab.control.arm import ArmLinkCfg, BatchedArm, rotation_from_vector
from clab.control.impedance import Cabinet, ImpCfg, ImpedanceController, WorkspaceGuard
from clab.control.osc import OperationalSpaceController, OscCfg


@dataclass(kw_only=True)
class OscCartesianActionCfg(ActionTermCfg):
    arm_joints: tuple[str, ...]
    gripper_tendon: str
    links: tuple[ArmLinkCfg, ...]
    armature: tuple[float, ...]
    tcp: tuple[float, float, float]  # in the last link's frame
    tool_mass: float
    tool_com: tuple[float, float, float]  # in the last link's frame
    gravity: tuple[float, float, float]
    osc: OscCfg
    host_dt: float
    physics_dt: float
    policy_dt: float
    position_scale: float
    orientation_scale: float
    gripper_open: float
    gripper_closed: float
    gripper_speed: float
    posture: tuple[float, ...] | None = None  # None: the joint angles at reset
    input_mode: str = "relative"

    def __post_init__(self):
        n = len(self.arm_joints)
        if len(self.links) != n or len(self.armature) != n or len(self.osc.lower) != n:
            raise ValueError("OSC joints, links, armature and limits must have equal lengths")
        if self.posture is not None and len(self.posture) != n:
            raise ValueError(f"OSC posture needs {n} joint angles")
        for name in (
            "host_dt",
            "physics_dt",
            "policy_dt",
            "position_scale",
            "orientation_scale",
            "gripper_speed",
            "tool_mass",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"OSC {name} must be positive and finite")
        if self.input_mode not in ("relative", "absolute"):
            raise ValueError("OSC input_mode must be relative or absolute")
        for ratio in (self.host_dt / self.physics_dt, self.policy_dt / self.host_dt):
            if not math.isclose(ratio, round(ratio), abs_tol=1e-8) or ratio < 1:
                raise ValueError("OSC timing must use integral host/physics and policy/host ratios")

    def build(self, env):
        return OscCartesianAction(self, env)


class OscCartesianAction(ActionTerm):
    cfg: OscCartesianActionCfg

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        robot = self._entity
        arm, _ = robot.find_joints(cfg.arm_joints, preserve_order=True)
        tendon, _ = robot.find_tendons((cfg.gripper_tendon,), preserve_order=True)
        if len(arm) != len(cfg.arm_joints) or len(tendon) != 1:
            raise ValueError("OSC joint or tendon binding does not match the model")
        self.arm_ids = torch.tensor(arm, device=self.device)
        self.tendon_ids = torch.tensor(tendon, device=self.device)
        model = BatchedArm(cfg.links, cfg.tcp, cfg.armature, self.device)
        self.controller = OperationalSpaceController(
            cfg.osc,
            model,
            cfg.tool_mass,
            cfg.tool_com,
            cfg.gravity,
            self.num_envs,
            self.device,
        )
        self._raw_actions = torch.zeros((self.num_envs, 7), device=self.device)
        self._gripper_goal = torch.full((self.num_envs, 1), cfg.gripper_open, device=self.device)
        self._gripper_target = self._gripper_goal.clone()
        self._host_substeps = round(cfg.host_dt / cfg.physics_dt)
        self._gripper_step = cfg.gripper_speed * cfg.physics_dt
        self._phase = 0
        self.reset()

    @property
    def action_dim(self):
        return 7

    @property
    def raw_action(self):
        return self._raw_actions

    def joint_state(self):
        data = self._entity.data
        return data.joint_pos[:, self.arm_ids], data.joint_vel[:, self.arm_ids]

    def tcp_pose(self):
        """Measured TCP position and rotation matrix from the controller's FK, in the base frame."""
        return self.controller.tcp_pose(self.joint_state()[0])

    def process_actions(self, actions):
        if actions.shape != self._raw_actions.shape or not bool(torch.isfinite(actions).all()):
            raise ValueError("OSC actions must be finite [num_envs, 7] tensors")
        self._raw_actions[:] = actions
        c = self.cfg
        if c.input_mode == "relative":
            p, R = self.tcp_pose()
            delta = actions[:, :6].clamp(-1, 1)
            position = p + c.position_scale * delta[:, :3]
            rotation = rotation_from_vector(c.orientation_scale * delta[:, 3:6]) @ R
        else:
            position, rotation = actions[:, :3], rotation_from_vector(actions[:, 3:6])
        self.controller.set_target(position, rotation)
        self._gripper_goal[:] = torch.where(actions[:, 6:7] < 0, c.gripper_closed, c.gripper_open)
        controller, log = self.controller, self._env.extras.setdefault("log", {})
        log["Controller/position_error_m"] = controller.position_error.norm(dim=-1).mean()
        log["Controller/rotation_error_rad"] = controller.rotation_error.norm(dim=-1).mean()
        log["Controller/torque_clip_fraction"] = (
            (controller.unclipped_torque.abs() > controller.torque_limit).float().mean()
        )

    def apply_actions(self):
        if self._phase == 0:
            q, qd = self.joint_state()
            self.controller.step(q, qd, self.cfg.host_dt)
        self._entity.set_joint_effort_target(self.controller.torque, joint_ids=self.arm_ids)
        change = self._gripper_goal - self._gripper_target
        self._gripper_target += change.clamp(-self._gripper_step, self._gripper_step)
        self._entity.set_tendon_len_target(self._gripper_target, tendon_ids=self.tendon_ids)
        self._phase = (self._phase + 1) % self._host_substeps

    def reset(self, env_ids=None):
        rows = slice(None) if env_ids is None else env_ids
        q = self.joint_state()[0][rows]
        posture = None
        if self.cfg.posture is not None:
            posture = q.new_tensor(self.cfg.posture).expand_as(q)
        self.controller.reset(rows, q, posture)
        self._raw_actions[rows] = 0
        self._gripper_goal[rows] = self.cfg.gripper_open
        self._gripper_target[rows] = self.cfg.gripper_open


def arm_term(env, entity="robot"):
    """The arm's Cartesian action term of an env, OSC or impedance (ImpCartesianAction subclasses
    OscCartesianAction), or None; other scene entities have no controller."""
    manager = getattr(env, "action_manager", None)
    if manager is not None and hasattr(manager, "active_terms"):
        for name in manager.active_terms:
            term = manager.get_term(name)
            if isinstance(term, OscCartesianAction) and term.cfg.entity_name == entity:
                return term
    return None


# Seven-dimensional Cartesian action adapter for the no-feedforward FRI impedance controller.
#
# The cabinet torque is applied directly each physics step, without motor clipping or
# an extra actuator delay. Bare-link gravity and Coulomb/viscous friction remain in
# MuJoCo. The numerical core and cabinet default to float64; simulator state stays native.

class ImpedanceStop(RuntimeError):
    """The impedance RUN stopped: the workspace guard froze, or a braking bound became infeasible or a contact
    lasted past its limit. As on the real cabinet it halts every world of the batch; `stopped()` names the worlds
    that caused it. The message starts with STOP_PREFIX (logged `detail` strings do too)."""


STOP_PREFIX = "Impedance RUN stopped:"


@dataclass(kw_only=True)
class ImpCartesianActionCfg(ActionTermCfg):
    arm_joints: tuple
    gripper_tendon: str
    links: tuple
    tcp: tuple
    tool_mass: float
    tool_com: tuple
    gravity: tuple
    joint_limits_deg: tuple
    torque_limit: tuple
    spring_lag: tuple
    imp: ImpCfg
    guard_points: str
    flange_offset: tuple
    dtype: torch.dtype = torch.float64
    host_dt: float = 0.005
    physics_dt: float = 0.001
    policy_dt: float = 0.05
    setpoint_speed: float = 0.10
    setpoint_ang_speed: float = 0.5
    setpoint_accel: float = 0.5
    setpoint_ang_accel: float = 2.5
    target_timeout_s: float = 0.25
    workspace_x: tuple = (0.4, float("inf"))
    workspace_y: tuple = (-0.611, 0.611)
    workspace_r: float = 0.760
    floor_z: float = 0.0
    finger_floor_z: float = -0.01
    finger_band: float = 0.015
    band_xy: float = 0.03
    # False only for diagnostics: an infeasible braking bound or sustained contact no longer stops the run (the real
    # cabinet would); the workspace guard still does.
    contact_stop: bool = True
    band_floor: float = 0.0
    k_wall: float = 1500.0
    d_wall: float = 40.0
    f_wall_max: float = 60.0
    guard_react_s: float = 0.02
    guard_stop_accel: float = 1.0
    input_mode: str = "relative"
    position_scale: float = 0.02
    orientation_scale: float = 0.1
    gripper_open: float = 0.0
    gripper_closed: float = 0.8
    gripper_speed: float = 0.8

    def __post_init__(self):
        if self.input_mode not in ("relative", "absolute"):
            raise ValueError("input_mode must be relative or absolute")
        for name in (
            "host_dt",
            "physics_dt",
            "policy_dt",
            "setpoint_speed",
            "setpoint_ang_speed",
            "setpoint_accel",
            "setpoint_ang_accel",
            "target_timeout_s",
            "gripper_speed",
            "tool_mass",
            "position_scale",
            "orientation_scale",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"Impedance {name} must be positive and finite")
        if len(self.arm_joints) != 7 or len(self.links) != 7:
            raise ValueError("Impedance preset requires seven arm joints and links")
        for ratio in (self.host_dt / self.physics_dt, self.policy_dt / self.host_dt):
            if ratio < 1 or abs(ratio - round(ratio)) > 1e-8:
                raise ValueError("Impedance timing ratios must be integral")

    def build(self, env):
        return ImpCartesianAction(self, env)


class ImpCartesianAction(OscCartesianAction):
    """Shares the suite's Cartesian action discovery/interface, with a separate control law."""

    cfg: ImpCartesianActionCfg

    def __init__(self, cfg, env):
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
        self.reset()

    def contact_stopped(self) -> torch.Tensor:
        """Worlds (N,) at an infeasible braking bound or past the sustained contact limit."""
        c = self.controller
        return c.infeasible | (c.contact_s >= self.cfg.imp.contact_timeout_s)

    def stopped(self) -> torch.Tensor:
        """Worlds (N,) whose own motion trips the impedance stop (workspace guard or contact), which halts the
        whole batch."""
        return self.guard.frozen | self.contact_stopped()

    def tcp_pose(self):
        # The expert reads TCP poses in the simulator's action dtype.
        return tuple(
            x.to(self._raw_actions.dtype) for x in self.controller.tcp_pose(self.joint_state()[0])
        )

    def process_actions(self, actions):
        if actions.shape != self._raw_actions.shape or not bool(torch.isfinite(actions).all()):
            raise ValueError("Impedance actions must be finite [num_envs,7]")
        self._raw_actions[:] = actions
        actions = actions.to(self.controller.dtype)
        c = self.cfg
        if c.input_mode == "relative":
            p, R = self.controller.tcp_pose(self.joint_state()[0])
            delta = actions[:, :6].clamp(-1, 1)
            p = p + c.position_scale * delta[:, :3]
            R = rotation_from_vector(c.orientation_scale * delta[:, 3:6]) @ R
        else:
            p, R = actions[:, :3], rotation_from_vector(actions[:, 3:6])
        self.controller.set_target(p, R)
        self._gripper_goal[:] = torch.where(actions[:, 6:7] < 0, c.gripper_closed, c.gripper_open)

    def apply_actions(self):
        q, qd = self.joint_state()
        if self._phase == 0:
            wall, self.guard_margins = self.guard.update(q, qd)
            if bool(self.guard.frozen.any()):
                raise ImpedanceStop(
                    f"{STOP_PREFIX} workspace guard, minimum margin {self.guard_margins.min().item():.6f} m"
                )
            self.controller.step(q, self.cfg.host_dt)
            self.controller.overlay[:] = (self.controller.overlay + wall).clamp(
                -self.controller.torque_limit, self.controller.torque_limit
            )
            if self.cfg.contact_stop and bool(self.contact_stopped().any()):
                raise ImpedanceStop(f"{STOP_PREFIX} infeasible braking bound or sustained contact limit")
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
        rows = slice(None) if env_ids is None else env_ids
        q = self.joint_state()[0][rows]
        if len(q) == 0:
            return
        self.controller.reset(rows, q)
        self.guard.frozen[rows] = False
        # Cabinet damping is fixed at reset and uses the compiled plant's fullM,
        # including its articulated tool and rotor inertia exactly once.
        model = self._env.sim.mj_model
        data = mujoco.MjData(model)
        positions = self._env.sim.data.qpos[rows].cpu().numpy()
        mass = np.empty((model.nv, model.nv))
        inertia = []
        for position in positions:
            data.qpos[:] = position
            mujoco.mj_forward(model, data)
            mujoco.mj_fullM(model, data, mass)
            inertia.append(np.diag(mass)[self.dofs].copy())
        self.cabinet.reset(rows, q, self.controller.tensor(np.asarray(inertia)))
        self._raw_actions[rows] = 0
        self._gripper_goal[rows] = self.cfg.gripper_open
        self._gripper_target[rows] = self.cfg.gripper_open
        applied = self._env.sim.data.qfrc_applied[:, self._dofs].clone()
        applied[rows] = 0
        self._env.sim.data.qfrc_applied[:, self._dofs] = applied
