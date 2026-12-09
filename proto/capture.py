"""Capture a KUKA free-box or passive-hinge plant, impedance memory and episode context.

Before stepping, call `adapter = KukaAdapter(env)` or `state, context = capture_state(env)`.
For training, call `install_capture(cfg)` before constructing the env and use a
native success termination exposing its counter and candidate. The bare CLab
expert env has no termination term; an env-local recorder tracks its native
predicate after sensing and clears the hold on reset. Hinge replay keeps a
separate streak for its 1 mm clearance predicate. Real episode success always
uses the native contact predicate and counter.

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
from kuka_mdp import Fields, matrix_to_six
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.recorder_manager import RecorderManager, RecorderTerm, RecorderTermCfg
from mjlab.utils.lab_api.math import matrix_from_quat


def _scene_parts(task_name):
    """Fixture entity, moving body, contact geometry names, and their MDP."""
    if task_name == "box_in_bin":
        geoms = ("box/box_collision_0", *(f"bin/bin_collision_{i}" for i in range(5)))
        return "bin", "box/box", geoms, BoxInBinMDP
    if task_name == "knob_turn":
        from clab.tasks.knob_turn.task import PARTS
        from knob_turn_mdp import KnobTurnMDP

        fixture, body, mdp = "knob", "knob/knob", KnobTurnMDP
        order = ("base", "knob", "stripe")
    elif task_name == "door_open":
        from clab.tasks.door_open.task import PARTS
        from door_open_mdp import DoorOpenMDP

        fixture, body, mdp = "cabinet", "cabinet/door", DoorOpenMDP
        order = ("carcass", "display", "dial", "door", "handle")
    else:
        raise ValueError(f"No prototype capture for task {task_name!r}")
    geoms = tuple(
        f"{fixture}/{name}_collision_{i}"
        for name in order
        for i in range(len(PARTS[name]["colliders"]))
    )
    return fixture, body, geoms, mdp


def context_fields(task_name):
    """Per-episode layout shared by live capture and offline imagination."""
    # Body order is the single moving task body followed by iiwa links 1..7.
    # Friction is sliding/torsional/rolling for 12 finger geoms, the complete
    # task contact geometry in asset order, and the tabletop.
    geom_count = 12 + len(_scene_parts(task_name)[2]) + 1
    widths = (
        ("fixture_position", 3),
        ("fixture_rotation", 6),
        ("body_mass", 8),
        ("body_inertia", 24),
        ("body_ipos", 24),
        ("geom_friction", 3 * geom_count),
        ("arm_damping", 7),
        ("arm_armature", 7),
        ("arm_frictionloss", 7),
        ("gripper_damping", 8),
        ("gripper_gain", 1),
        ("payload", 1),
        ("cabinet_D", 7),
    )
    if task_name != "box_in_bin":
        widths += (("hinge_damping", 1), ("hinge_armature", 1), ("hinge_frictionloss", 1))
    return Fields(widths)


BOX_CONTEXT_FIELDS = tuple(context_fields("box_in_bin").widths.items())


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


def _recorder(env, key, cfg):
    recorder = env.recorder_manager
    if key not in recorder:
        if recorder.active_terms:
            recorder._terms[key] = cfg.func(cfg, env)
        else:
            env.recorder_manager = RecorderManager({key: cfg}, env)
    return env.recorder_manager.get_term(key)


def _success_hold(env, task):
    if "success" in env.termination_manager.active_terms:
        return env.termination_manager.get_term_cfg("success").func
    # The expert scene has no success term. Use its post-sense evaluation timing.
    cfg = RecorderTermCfg(func=NativeSuccessHold, params={"predicate": task.success})
    return _recorder(env, "kuka_success_hold", cfg)


class _HingeReplayHold(RecorderTerm):
    """One imagined candidate per completed transition, independent of read frequency."""

    @torch.inference_mode(False)
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.counter = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)

    def record_post_step(self):
        # An autoreset env has already captured its terminal endpoint in the
        # transition metric, before resetting only its finished rows.
        if not hasattr(self._env, "_kuka_transition"):
            _binding(self._env).completed_state()

    def record_post_reset(self, env_ids):
        self.counter[env_ids] = 0


class _Capture:
    """Resolve compiled plant addresses once. Only per-world tensors enter replay."""

    def __init__(self, env):
        self.env = env
        model = env.sim.mj_model
        self.arm = env.action_manager.get_term("arm")
        self.gripper = GripperKinematics(model)
        self.task = env.cfg.events["reset"].params["task"]
        self.success = _success_hold(env, self.task)
        fixture, body, task_geoms, self.mdp_type = _scene_parts(self.task.name)
        self.fixture = env.scene[fixture]
        self.articulated = self.task.name != "box_in_bin"
        self.context_fields = context_fields(self.task.name)
        self.body_names = (body, *(f"robot/{name}" for name in names.LINK_BODIES[1:]))

        def index(values):
            return torch.as_tensor(values, dtype=torch.long, device=env.device)

        self.body_ids = index([model.body(n).id for n in self.body_names])
        surfaces = (*task_geoms, "fixtures/table_top")
        self.geom_ids = index((*self.gripper.geom_ids, *(model.geom(n).id for n in surfaces)))
        arm_joints = [model.joint(f"robot/{name}").id for name in names.ARM_JOINTS]
        self.arm_q = index(model.jnt_qposadr[arm_joints])
        self.arm_v = index(model.jnt_dofadr[arm_joints])
        self.gripper_q = index(model.jnt_qposadr[list(self.gripper.joint_ids)])
        self.gripper_v = index(model.jnt_dofadr[list(self.gripper.joint_ids)])
        obj_joint = model.body_jntadr[model.body(body).id]
        self.object_q = int(model.jnt_qposadr[obj_joint])
        self.object_v = int(model.jnt_dofadr[obj_joint])
        self.payload_body = model.body("robot/" + names.GRIPPER_BASE).id
        self.nominal_tool_mass = float(model.body_mass[self.payload_body])
        self.grip_actuator = model.actuator("robot/" + names.GRIPPER_ACTUATOR).id
        self.mdp = self.make_mdp()
        self.replay_hold = self.success
        if self.articulated:
            cfg = RecorderTermCfg(func=_HingeReplayHold)
            self.replay_hold = _recorder(env, "hinge_replay_hold", cfg)

    def make_mdp(self, **imagination):
        # The expert CLI pads its unused env timeout by ten seconds.
        horizon = (
            self.env.max_episode_length
            if self.env.termination_manager.active_terms
            else round(self.task.horizon_s / self.env.step_dt)
        )
        return self.mdp_type(
            self.gripper,
            self.context_fields,
            max_steps=horizon,
            required_steps=self.success.required_steps,
            **imagination,
        )

    def _object_fields(self, q, v):
        if self.articulated:
            # Each fixture has one passive hinge. Keep its real, unwrapped plant
            # coordinate, including the finite compliance at a door stop.
            data = self.fixture.data
            return dict(hinge_q=data.joint_pos, hinge_dq=data.joint_vel)
        o, u = self.object_q, self.object_v
        # qpos/qvel are current even at the pre-autoreset metric. MuJoCo's free
        # joint linear velocity is in world axes; its angular velocity is local.
        rotation = matrix_from_quat(q[:, o + 3 : o + 7])
        angular = (rotation @ v[:, u + 3 : u + 6].unsqueeze(-1)).squeeze(-1)
        return dict(
            object_position=q[:, o : o + 3],
            object_rotation=matrix_to_six(rotation),
            object_velocity=torch.cat((v[:, u : u + 3], angular), -1),
        )

    def state(self):
        env, arm = self.env, self.arm
        q, v = env.sim.data.qpos, env.sim.data.qvel
        ctrl = arm.controller
        return self.mdp_type.state.pack(
            dict(
                arm_q=q[:, self.arm_q],
                arm_dq=v[:, self.arm_v],
                gripper_q=q[:, self.gripper_q],
                gripper_dq=v[:, self.gripper_v],
                **self._object_fields(q, v),
                q_des=ctrl.q_des.float(),
                qdot_des=ctrl.qdot_des.float(),
                command_velocity=ctrl.command_velocity.float(),
                setpoint_position=ctrl.setpoint_position.float(),
                setpoint_rotation=matrix_to_six(ctrl.setpoint_rotation.float()),
                setpoint_velocity=ctrl.setpoint_velocity.float(),
                gripper_target=arm._gripper_target,
                previous_action=arm.raw_action,
                clock=env.episode_length_buf.float()[:, None],
                success_count=self.replay_hold.counter.float()[:, None],
            )
        )

    @torch.no_grad()
    def completed_state(self):
        state = self.state()
        if self.articulated:
            candidate = self.mdp._candidate(state, self.context()) > 0.5
            counter = self.replay_hold.counter
            counter.copy_(torch.where(candidate, counter + 1, 0))
            self.mdp.state.get(state, "success_count").copy_(counter[:, None])
        return state

    def context(self):
        env = self.env
        physical = env.sim.model
        fixture = self.fixture.data
        b, g, j = self.body_ids, self.geom_ids, self.arm_v
        hinge = {}
        if self.articulated:
            v = self.object_v
            hinge = dict(
                hinge_damping=physical.dof_damping[:, v : v + 1],
                hinge_armature=physical.dof_armature[:, v : v + 1],
                hinge_frictionloss=physical.dof_frictionloss[:, v : v + 1],
            )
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
                **hinge,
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
        self.state = binding.completed_state()
        self.native_candidate = binding.success.candidate.clone()
        self.step = env.common_step_counter
        return self.native_candidate.float()


def install_capture(cfg):
    """Snapshot integrated state and the native candidate before mjlab can autoreset."""
    if cfg.auto_reset and cfg.terminations:
        cfg.metrics["transition_capture"] = MetricsTermCfg(func=_TransitionCapture, reduce="last")


class KukaAdapter:
    """SuperMimic runner interface. The reset task selects the plant and native success."""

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
        if imagination:
            self.binding.mdp = self.binding.make_mdp(**imagination)
        self.mdp = self.binding.mdp

    @property
    def native_candidate(self):
        return self.binding.success.candidate

    @property
    def native_counter(self):
        """Live native streak for episode accounting, cleared on native reset."""
        return self.binding.success.counter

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
