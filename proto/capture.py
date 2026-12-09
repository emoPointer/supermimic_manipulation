"""Capture a KUKA free-object plant, impedance memory and episode context.

Before stepping, call `adapter = KukaAdapter(env)` or `state, context = capture_state(env)`.
Use `KukaAdapter(env, capture=False).mdp.contract()` for read-only policy loading.
For training, call `install_capture(cfg)` before constructing the env and use a
native success termination exposing its counter and candidate. The bare CLab
expert env has no termination term; an env-local recorder tracks its native
predicate after sensing and clears the hold on reset.

All sampled values stay on the simulation device. Position and angular/linear
velocity are in iiwa_link_0 (m, rad, s); CoMs are body-local, principal inertias
are kg m², and payload is the added mass in kg. Collection runs without autograd.
"""

from __future__ import annotations

from functools import cache
from importlib.resources import files

import torch
from clab.cell import names
from clab.env.make import success_steps
from clab.env.parts import load_parts
from kinematics import GripperKinematics
from kuka_mdp import STATE, Fields, matrix_to_six
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.recorder_manager import RecorderManager, RecorderTerm, RecorderTermCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.tasks import load_task


@cache
def _parts(task_name):
    """Native free-body and fixture names, and contact geoms in local manifest order."""
    (obj,) = load_task(task_name).objects
    parts = load_parts(files(f"clab.tasks.{task_name}") / "assets")
    (fixture,) = (part for part in parts if part != obj)
    colliders = tuple(
        f"{part}/{part}_collision_{i}"
        for part in (obj, fixture)
        for i in range(len(parts[part]["colliders"]))
    )
    return obj, fixture, colliders


def context_fields_for(task_name):
    """Body order is object then arm links 1..7. Friction order is hand, object, fixture, table."""
    _, _, colliders = _parts(task_name)
    return Fields(
        (
            ("fixture_position", 3),
            ("fixture_rotation", 6),
            ("body_mass", 8),
            ("body_inertia", 24),
            ("body_ipos", 24),
            ("geom_friction", 3 * (12 + len(colliders) + 1)),
            ("arm_damping", 7),
            ("arm_armature", 7),
            ("arm_frictionloss", 7),
            ("gripper_damping", 8),
            ("gripper_gain", 1),
            ("payload", 1),
            ("cabinet_D", 7),
        )
    )


BOX_CONTEXT_FIELDS = tuple(context_fields_for("box_in_bin").widths.items())


def _mdp_class(task_name):
    if task_name == "box_in_bin":
        from box_in_bin_mdp import BoxInBinMDP

        return BoxInBinMDP
    if task_name == "banana":
        from banana_mdp import BananaMDP

        return BananaMDP
    if task_name == "shelf_place":
        from shelf_place_mdp import ShelfPlaceMDP

        return ShelfPlaceMDP
    raise ValueError(f"No free-object MDP for {task_name!r}")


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


def _success_hold(env, predicate):
    if "success" in env.termination_manager.active_terms:
        return env.termination_manager.get_term_cfg("success").func
    # make_env() has no success term. Use its post-sense evaluation timing even
    # when a caller only samples a subset of transitions.
    key = "kuka_success_hold"
    recorder = env.recorder_manager
    if key not in recorder:
        cfg = RecorderTermCfg(func=NativeSuccessHold, params={"predicate": predicate})
        if recorder.active_terms:
            recorder._terms[key] = NativeSuccessHold(cfg, env)
        else:
            env.recorder_manager = RecorderManager({key: cfg}, env)
    return env.recorder_manager.get_term(key)


class _Capture:
    """Resolve compiled plant addresses once. Only per-world tensors enter replay."""

    def __init__(self, env, task):
        self.env = env
        self.task = task
        model = env.sim.mj_model
        self.arm = env.action_manager.get_term("arm")
        self.gripper = GripperKinematics(model)
        self.success = _success_hold(env, task.success)
        self.context_fields = context_fields_for(task.name)
        obj, self.fixture_name, colliders = _parts(task.name)
        self.body_names = (f"{obj}/{obj}", *(f"robot/{name}" for name in names.LINK_BODIES[1:]))
        task_geoms = (*colliders, "fixtures/table_top")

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
        fixture = env.scene[self.fixture_name].data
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


def _scene_task(env, task_name=None):
    if task_name is None:
        entities = env.scene.entities
        # A reset bank can replace the native reset event. The plant still
        # contains this task's object and fixture under their manifest names.
        (task_name,) = (
            name
            for name in ("box_in_bin", "banana", "shelf_place")
            if all(part in entities for part in _parts(name)[:2])
        )
    return load_task(task_name)


def _binding(env, task=None):
    if not hasattr(env, "_kuka_mdp_capture"):
        if task is None:
            task = _scene_task(env)
        env._kuka_mdp_capture = _Capture(env, task)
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
    """Runner interface for free-object tasks. Training installs the POST capture metric."""

    def __init__(self, env, *, capture=True, task_name=None, **imagination):
        self.env = env
        self.before_reset = None
        terminations = env.termination_manager
        if capture and env.cfg.auto_reset and terminations.active_terms:
            if not hasattr(env, "_kuka_transition") or "success" not in terminations.active_terms:
                raise ValueError(
                    "Training with autoreset requires install_capture(cfg) and native success"
                )
            self.before_reset = env._kuka_transition
        task = _scene_task(env, task_name)
        self.binding = _binding(env, task) if capture else None
        # Actor-only loading needs geometry and settings but no sampling hooks.
        gripper = self.binding.gripper if capture else GripperKinematics(env.sim.mj_model)
        arm = env.action_manager.get_term("arm")
        required_steps = (
            terminations.get_term_cfg("success").func.required_steps
            if "success" in terminations.active_terms
            else success_steps()
        )
        # The native expert CLI adds ten seconds to its unused env timeout.
        # For its bare scene, use the actual benchmark horizon.
        horizon = (
            env.max_episode_length
            if terminations.active_terms
            else round(task.horizon_s / env.step_dt)
        )
        self.mdp = _mdp_class(task.name)(
            gripper,
            context_fields_for(task.name),
            controller_dtype=arm.controller.setpoint_position.dtype,
            max_steps=horizon,
            required_steps=required_steps,
            **imagination,
        )

    @property
    def native_candidate(self):
        return self.binding.success.candidate

    @torch.no_grad()
    def read(self):
        return self.binding.state(), self.binding.context()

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
