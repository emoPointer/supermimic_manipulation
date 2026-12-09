"""Capture the KUKA box-in-bin plant, impedance memory and episode context.

Before stepping, call `adapter = KukaAdapter(env)` or `state, context = capture_state(env)`.
For training, call `install_capture(cfg)` before constructing the env and use a
native success termination exposing its counter and candidate. The bare CLab
expert env has no termination term; an env-local recorder tracks its native
predicate after sensing and clears the hold on reset.

All sampled values stay on the simulation device. Position and angular/linear
velocity are in iiwa_link_0 (m, rad, s); CoMs are body-local, principal inertias
are kg m², and payload is the added mass in kg. Collection runs without autograd.
"""

from __future__ import annotations

import torch
from box_in_bin_mdp import BoxInBinMDP
from clab.cell import names
from clab.env.make import success_steps
from kinematics import GripperKinematics
from kuka_mdp import STATE, Fields, matrix_to_six
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.recorder_manager import RecorderManager, RecorderTerm, RecorderTermCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.tasks.box_in_bin.task import TASK as BOX_IN_BIN

# Within each field, body order is box, arm links 1..7. Friction order is moving
# finger collisions (compiled order), box, bin floor/walls and table top; the
# innermost axis is MuJoCo's sliding/torsional/rolling triple. Both field order
# and geometry order are stable across randomized episodes.
BOX_CONTEXT_FIELDS = (
    ("fixture_position", 3),
    ("fixture_rotation", 6),
    ("body_mass", 8),
    ("body_inertia", 24),
    ("body_ipos", 24),
    ("geom_friction", 57),
    ("arm_damping", 7),
    ("arm_armature", 7),
    ("arm_frictionloss", 7),
    ("gripper_damping", 8),
    ("gripper_gain", 1),
    ("payload", 1),
    ("cabinet_D", 7),
)


class NativeSuccessHold(RecorderTerm):
    """The native consecutive-step counter, shared with termination or the expert recorder."""

    @torch.inference_mode(False)
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.required_steps = success_steps()
        self.counter = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
        self.candidate = torch.zeros_like(self.counter, dtype=torch.bool)

    def __call__(self, env, predicate):
        self.candidate.copy_(predicate(env) & (env.episode_length_buf > 0))
        self.counter.copy_(torch.where(self.candidate, self.counter + 1, 0))
        return self.counter >= self.required_steps

    def reset(self, env_ids):
        self.counter[env_ids] = 0
        self.candidate[env_ids] = False

    def record_post_step(self):
        self(self._env, self.cfg.params["predicate"])

    def record_post_reset(self, env_ids):
        self.reset(env_ids)


def _success_hold(env):
    if "success" in env.termination_manager.active_terms:
        return env.termination_manager.get_term_cfg("success").func
    # make_env() has no success term. Use its post-sense evaluation timing even
    # when a caller only samples a subset of transitions.
    key = "kuka_success_hold"
    recorder = env.recorder_manager
    if key not in recorder:
        cfg = RecorderTermCfg(func=NativeSuccessHold, params={"predicate": BOX_IN_BIN.success})
        if recorder.active_terms:
            recorder._terms[key] = NativeSuccessHold(cfg, env)
        else:
            env.recorder_manager = RecorderManager({key: cfg}, env)
    return env.recorder_manager.get_term(key)


class _Capture:
    """Resolve compiled plant addresses once. Only per-world tensors enter replay."""

    def __init__(self, env):
        self.env = env
        model = env.sim.mj_model
        self.arm = env.action_manager.get_term("arm")
        self.gripper = GripperKinematics(model)
        self.success = _success_hold(env)
        self.context_fields = Fields(BOX_CONTEXT_FIELDS)
        self.body_names = ("box/box", *(f"robot/{name}" for name in names.LINK_BODIES[1:]))
        task_geoms = (
            "box/box_collision_0",
            *(f"bin/bin_collision_{i}" for i in range(5)),
            "fixtures/table_top",
        )

        def index(values):
            return torch.as_tensor(values, dtype=torch.long, device=env.device)

        self.body_ids = index([model.body(n).id for n in self.body_names])
        self.geom_ids = index((*self.gripper.geom_ids, *(model.geom(n).id for n in task_geoms)))
        arm_joints = [model.joint(f"robot/{name}").id for name in names.ARM_JOINTS]
        self.arm_q = index(model.jnt_qposadr[arm_joints])
        self.arm_v = index(model.jnt_dofadr[arm_joints])
        self.gripper_q = index(model.jnt_qposadr[list(self.gripper.joint_ids)])
        self.gripper_v = index(model.jnt_dofadr[list(self.gripper.joint_ids)])
        obj_joint = model.body_jntadr[model.body(self.body_names[0]).id]
        self.object_q = int(model.jnt_qposadr[obj_joint])
        self.object_v = int(model.jnt_dofadr[obj_joint])
        self.payload_body = model.body("robot/" + names.GRIPPER_BASE).id
        self.nominal_tool_mass = float(model.body_mass[self.payload_body])
        self.grip_actuator = model.actuator("robot/" + names.GRIPPER_ACTUATOR).id

    def state(self):
        env, arm = self.env, self.arm
        q, v = env.sim.data.qpos, env.sim.data.qvel
        o, u = self.object_q, self.object_v
        # qpos/qvel are current even at the pre-autoreset metric. MuJoCo's free
        # joint linear velocity is in world axes; its angular velocity is local.
        rotation = matrix_from_quat(q[:, o + 3 : o + 7])
        angular = (rotation @ v[:, u + 3 : u + 6].unsqueeze(-1)).squeeze(-1)
        ctrl = arm.controller
        return STATE.pack(
            dict(
                arm_q=q[:, self.arm_q],
                arm_dq=v[:, self.arm_v],
                gripper_q=q[:, self.gripper_q],
                gripper_dq=v[:, self.gripper_v],
                object_position=q[:, o : o + 3],
                object_rotation=matrix_to_six(rotation),
                object_velocity=torch.cat((v[:, u : u + 3], angular), -1),
                q_des=ctrl.q_des.float(),
                qdot_des=ctrl.qdot_des.float(),
                command_velocity=ctrl.command_velocity.float(),
                setpoint_position=ctrl.setpoint_position.float(),
                setpoint_rotation=matrix_to_six(ctrl.setpoint_rotation.float()),
                setpoint_velocity=ctrl.setpoint_velocity.float(),
                gripper_target=arm._gripper_target,
                previous_action=arm.raw_action,
                clock=env.episode_length_buf.float()[:, None],
                success_count=self.success.counter.float()[:, None],
            )
        )

    def context(self):
        env = self.env
        physical = env.sim.model
        fixture = env.scene["bin"].data
        b, g, j = self.body_ids, self.geom_ids, self.arm_v
        return self.context_fields.pack(
            dict(
                fixture_position=fixture.root_link_pos_w,
                fixture_rotation=matrix_to_six(matrix_from_quat(fixture.root_link_quat_w)),
                body_mass=physical.body_mass[:, b],
                body_inertia=physical.body_inertia[:, b].flatten(1),
                body_ipos=physical.body_ipos[:, b].flatten(1),
                geom_friction=physical.geom_friction[:, g].flatten(1),
                arm_damping=physical.dof_damping[:, j],
                arm_armature=physical.dof_armature[:, j],
                arm_frictionloss=physical.dof_frictionloss[:, j],
                gripper_damping=physical.dof_damping[:, self.gripper_v],
                gripper_gain=physical.actuator_gainprm[:, self.grip_actuator, :1],
                payload=physical.body_mass[:, self.payload_body, None] - self.nominal_tool_mass,
                cabinet_D=self.arm.cabinet.D.float(),
            )
        )


def _binding(env):
    if not hasattr(env, "_kuka_mdp_capture"):
        env._kuka_mdp_capture = _Capture(env)
    return env._kuka_mdp_capture


@torch.no_grad()
def capture_state(env):
    """Return independent float32 (state, context) snapshots of all parallel worlds."""
    binding = _binding(env)
    return binding.state(), binding.context()


class _TransitionCapture:
    def __init__(self, cfg, env):
        self.step = -1
        env._kuka_transition = self

    def __call__(self, env):
        binding = _binding(env)
        self.state = binding.state()
        self.native_candidate = binding.success.candidate.clone()
        self.step = env.common_step_counter
        return self.native_candidate.float()


def install_capture(cfg):
    """Snapshot integrated state and the native candidate before mjlab can autoreset."""
    if cfg.auto_reset and cfg.terminations:
        cfg.metrics["transition_capture"] = MetricsTermCfg(func=_TransitionCapture, reduce="last")


class KukaAdapter:
    """SuperMimic runner interface for box_in_bin. Training installs the POST capture metric."""

    def __init__(self, env, **imagination):
        self.env = env
        self.before_reset = None
        if env.cfg.auto_reset and env.termination_manager.active_terms:
            if (
                not hasattr(env, "_kuka_transition")
                or "success" not in env.termination_manager.active_terms
            ):
                raise ValueError(
                    "Training with autoreset requires install_capture(cfg) and native success"
                )
            self.before_reset = env._kuka_transition
        self.binding = _binding(env)
        # The native expert CLI adds ten seconds to its unused env timeout.
        # For its bare scene, use the actual benchmark horizon.
        horizon = (
            env.max_episode_length
            if env.termination_manager.active_terms
            else round(BOX_IN_BIN.horizon_s / env.step_dt)
        )
        self.mdp = BoxInBinMDP(
            self.binding.gripper,
            self.binding.context_fields,
            max_steps=horizon,
            required_steps=self.binding.success.required_steps,
            **imagination,
        )

    @property
    def native_candidate(self):
        return self.binding.success.candidate

    def read(self):
        return capture_state(self.env)

    def post_step(self):
        # A manual-reset or termination-free env still contains the integrated
        # endpoint after step(). Only active autoreset can destroy that state.
        snapshot = self.before_reset
        if snapshot is None:
            return self.binding.state()
        if snapshot.step != self.env.common_step_counter:
            raise RuntimeError("No pre-autoreset snapshot for the current step")
        return snapshot.state

    def candidate_comparison(self, post, context):
        snapshot = self.before_reset
        native = self.native_candidate if snapshot is None else snapshot.native_candidate
        return self.mdp._candidate(post, context).detach() > 0.5, native.clone()

    def validate_observation(self, state, context, observations, *, atol=1e-5):
        predicted = self.mdp.observe(state, context)
        newest = observations[..., -predicted.shape[-1] :]
        error = (predicted - newest).abs().amax().item()
        if not error <= atol:
            raise RuntimeError(f"Actor frame max absolute error {error:.9g} exceeds {atol}")
        return error
