"""Capture the KUKA plant, impedance memory and episode context for SuperMimic.

Before stepping, call `adapter = KukaAdapter(env)` or `state, context = capture_state(env)`.
For training, call `install_capture(cfg)` before constructing the env and use a
native success termination exposing its counter and candidate. The bare CLab
expert env has no termination term; an env-local recorder tracks its native
predicate after sensing and clears the hold on reset. Hinge replay separately
counts the imagined clearance predicate; the native predicate ends real episodes.

All sampled values stay on the simulation device. Position and angular/linear
velocity are in iiwa_link_0 (m, rad, s); CoMs are body-local, principal inertias
are kg m², and payload is the added mass in kg. Collection runs without autograd.
"""

from __future__ import annotations

import torch
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.recorder_manager import RecorderManager, RecorderTerm, RecorderTermCfg

from clab.env.make import success_steps
from clab.rl.capture import HingeCapture
from clab.rl.kuka_mdp import Fields, KukaMDP
from clab.rl.tasks import TASK_BINDINGS

__all__ = [
    "Fields",
    "KukaAdapter",
    "KukaMDP",
    "NativeSuccessHold",
    "capture_state",
    "install_capture",
]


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
    cfg = RecorderTermCfg(func=NativeSuccessHold, params={"predicate": task.success})
    return _recorder(env, "kuka_success_hold", cfg)


class _HingeReplayHold(RecorderTerm):
    @torch.inference_mode(False)
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.counter = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)

    @torch.no_grad()
    def record_post_step(self):
        _binding(self._env).completed_state()

    def record_post_reset(self, env_ids):
        self.counter[env_ids] = 0


def _task(env):
    events = env.cfg.events
    reset = events["reset_from_bank"] if "reset_from_bank" in events else events["reset"]
    return reset.params["task"]


def _make_mdp(env, binding, **imagination):
    task = _task(env)
    # The native expert CLI adds ten seconds to its unused env timeout.
    # For its bare scene, use the actual benchmark horizon.
    horizon = (
        env.max_episode_length
        if env.termination_manager.active_terms
        else round(task.horizon_s / env.step_dt)
    )
    return TASK_BINDINGS[task.name].mdp(
        binding.gripper,
        binding.context_fields,
        max_steps=horizon,
        action_cfg=binding.arm.cfg,
        required_steps=binding.success.required_steps,
        **imagination,
    )


def _binding(env):
    if not hasattr(env, "_kuka_mdp_capture"):
        task = _task(env)
        binding = TASK_BINDINGS[task.name].capture(env, _success_hold(env, task))
        binding.mdp = _make_mdp(env, binding)
        if isinstance(binding, HingeCapture):
            hold_cfg = RecorderTermCfg(func=_HingeReplayHold)
            if hasattr(env, "_kuka_transition"):
                binding.replay_hold = _HingeReplayHold(hold_cfg, env)
                env._kuka_transition.hinge_hold = binding.replay_hold
            else:
                binding.replay_hold = _recorder(env, "hinge_replay_hold", hold_cfg)
        env._kuka_mdp_capture = binding
    return env._kuka_mdp_capture


@torch.no_grad()
def capture_state(env):
    """Return independent float32 (state, context) snapshots of all parallel worlds."""
    binding = _binding(env)
    state, context = binding.state(), binding.context()
    if binding.mdp.has_latency:
        context = torch.cat((context, binding.arm.latency[:, None]), -1)
    return state, context


class _TransitionCapture:
    def __init__(self, cfg, env):
        self.step = -1
        self.hinge_hold = None
        env._kuka_transition = self

    def reset(self, env_ids):
        # mjlab builds the new critic observation after metric reset, before
        # recorder post_reset. Only the terminal snapshot keeps the previous streak.
        if self.hinge_hold is not None:
            self.hinge_hold.counter[env_ids] = 0

    @torch.no_grad()
    def __call__(self, env):
        binding = _binding(env)
        self.state = binding.completed_state()
        self.native_candidate = binding.success.candidate.clone()
        self.overflow = env.sim.data.overflow.clone()
        self.step = env.common_step_counter
        return self.native_candidate.float()


def install_capture(cfg):
    """Snapshot integrated state and the native candidate before mjlab can autoreset."""
    if cfg.auto_reset and cfg.terminations:
        cfg.metrics["transition_capture"] = MetricsTermCfg(func=_TransitionCapture, reduce="last")


class KukaAdapter:
    """SuperMimic runner interface for the active KUKA task and its pre-autoreset endpoint."""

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
            self.binding.mdp = _make_mdp(env, self.binding, **imagination)
        self.mdp = self.binding.mdp

    @property
    def native_candidate(self):
        return self.binding.success.candidate

    @property
    def native_counter(self):
        return self.binding.success.counter

    def read(self, observations=None):
        if observations is not None:
            # Keep the exact measurements from the last step/reset. The
            # clock is needed for replay but is absent from the critic.
            state, context, _ = observations["critic"].split(
                (self.mdp.state_dim - 1, self.mdp.context_dim, self.mdp.obs_dim), -1
            )
            clock = self.env.episode_length_buf[:, None].to(state)
            i = self.mdp.state.slices["clock"].start
            return torch.cat((state[..., :i], clock, state[..., i:]), -1), context
        return capture_state(self.env)

    @property
    def step_overflow(self):
        """MuJoCo Warp overflow bits for the integrated endpoint, before any autoreset."""
        if self.before_reset is None:
            return self.env.sim.data.overflow
        return self.before_reset.overflow

    @torch.no_grad()
    def post_step(self):
        # A manual-reset or termination-free env still contains the integrated
        # endpoint after step(). Only active autoreset can destroy that state.
        snapshot = self.before_reset
        if snapshot is None:
            return self.binding.state()
        if snapshot.step != self.env.common_step_counter:
            raise RuntimeError("No pre-autoreset snapshot for the current step")
        return snapshot.state

    def candidate_comparison(self, post, context, *, surrogate=None):
        snapshot = self.before_reset
        native = self.native_candidate if snapshot is None else snapshot.native_candidate
        if surrogate is None:
            surrogate = self.mdp._candidate(post, context)
        return surrogate.detach() > 0.5, native

    def observation_errors(self, state, context, observations):
        """Return on-device maxima for frame reconstruction and excess sampled noise.

        The native term measures the TCP site pose and tendon length directly.
        Reading its clean frame leaves
        mjlab's five-frame history and its noise generator untouched.
        """
        if observations.shape != (len(state), self.mdp.obs_dim):
            raise ValueError(f"Expected a ({len(state)}, {self.mdp.obs_dim}) actor history")
        predicted = self.mdp.observe(state, context)
        newest = observations[..., -predicted.shape[-1] :]
        actor = self.env.cfg.observations.get("actor")
        reference = newest
        noise_error = newest.new_zeros(())
        if actor is not None and actor.enable_corruption:
            frame = actor.terms["frame"]
            reference = frame.func(self.env, **frame.params)
            residual = newest - reference
            noise = frame.noise
            low = newest.new_tensor(noise.n_min)
            high = newest.new_tensor(noise.n_max)
            noise_error = torch.maximum(low - residual, residual - high).amax().clamp_min(0)
        # Absolute within 1 m (workspace and unit rotations), relative for fallen objects.
        scale = reference.abs().clamp_min(1.0)
        return ((predicted - reference).abs() / scale).amax(), noise_error

    def validate_observation(self, state, context, observations, *, atol=1e-5):
        """Synchronously validate one observation for adapter tests or interactive use."""
        error, noise = torch.stack(self.observation_errors(state, context, observations)).tolist()
        if not noise <= atol:
            raise RuntimeError("Actor frame exceeds configured observation noise bounds")
        if not error <= atol:
            raise RuntimeError(f"Actor frame max absolute error {error:.9g} exceeds {atol}")
        return error
