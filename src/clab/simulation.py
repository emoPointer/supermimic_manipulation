"""Capture the training cell's impedance cycles and physics substeps in CUDA graphs.

Use ``configure_cuda_graph(env, "substeps")`` before the first training reset.
FP32 training also captures action processing, native endpoints, masked reset and
the clean post-reset actor frame. mjlab advances observation noise and history.
The cell uses metres, radians, seconds and the iiwa base frame.
"""

from __future__ import annotations

import dataclasses
import types
from contextlib import contextmanager
from unittest.mock import patch

import torch
import warp as wp
from mjlab.managers.recorder_manager import RecorderTerm
from mjlab.sim.sim_data import TorchArray, WarpBridge
from torch.overrides import TorchFunctionMode

from clab.cuda_graphs import CapturedJacobianSVD, SegmentedGraph

MODES = ("auto", "plain", "substeps")
# mujoco_warp OverflowType.CONTACT_MATCH: a contact sensor matched more contacts
# than its storage. Extra matches are dropped (the sensor still reports a found
# contact) and physics is unchanged. Every other overflow bit drops contacts or
# constraints, so that world's physics is no longer trustworthy.
CONTACT_MATCH_OVERFLOW = 1 << 6


def configure_cuda_graph(env, mode: str) -> dict:
    """Keep mjlab's automatic CUDA Graph selection, or capture plain physics graphs.

    ``plain`` disables conditional graphs (for older drivers), compiles the step and
    lazily loaded reset kernels outside capture, then captures step/forward/reset.
    ``substeps`` also captures the whole decimation loop of ``env.step`` (actions,
    actuators, physics and sensor updates; see :func:`capture_substeps`).
    Callers reset the environment afterwards, discarding the warmup state.
    """
    if mode not in MODES:
        raise ValueError(f"Unsupported CUDA Graph mode: {mode}")
    sim = env.sim
    if mode in ("plain", "substeps"):
        if not sim.wp_device.is_cuda:
            raise ValueError("Plain CUDA Graph mode requires a CUDA device")
        sim.wp_model.opt.graph_conditional = False
        sim.reset()
        sim.step()
        wp.synchronize_device(sim.wp_device)
        sim.use_cuda_graph = True
        sim.create_graph()
        if any(getattr(sim, f"{name}_graph") is None for name in ("step", "forward", "reset")):
            raise RuntimeError("Plain CUDA Graph capture did not create step/forward/reset graphs")
        print("Plain CUDA Graph active (fixed-structure physics)", flush=True)
    substeps = capture_substeps(env) if mode == "substeps" else None
    return {
        "enabled": bool(sim.use_cuda_graph),
        "graph_conditional": bool(sim.wp_model.opt.graph_conditional),
        "step_graph_created": sim.step_graph is not None,
        "forward_graph_created": sim.forward_graph is not None,
        "reset_graph_created": sim.reset_graph is not None,
        "substep_graph": substeps,
    }


def capture_substeps(env) -> dict:
    """Replay the decimation loop of ``env.step`` from CUDA graphs.

    Capture one FRI host cycle (5 ms), including the native FP32 training SVD. The first
    physics tick computes FK, guard, IK and pushes the cabinet packet. Every tick
    applies its phase's cabinet torque and advances the plant by 1 ms. Reusing
    this schedule ten times per policy step keeps one Warp physics workspace:
    each cabinet phase launches the same plain physics graph. Warmup and capture
    each advance one host cycle; reset afterwards.
    """
    sim = env.sim
    arm = env.action_manager.get_term("arm")
    cycles, tail = divmod(env.cfg.decimation, arm._host_substeps)
    assert tail == 0 and arm._phase == 0, "Capture must span whole impedance host cycles"
    histories = [
        sensor._history_state
        for sensor in env.scene.sensors.values()
        if getattr(sensor, "_history_state", None) is not None
    ]

    graph = SegmentedGraph(env.device)
    if getattr(arm.cfg, "stop_mode", None) == "log" and arm.cfg.dtype == torch.float32:
        arm.compile_training_kernels()
        graph.svd = CapturedJacobianSVD(env.num_envs, graph.stream)
        arm.capture_solver = graph.svd

    def physics():
        wp.capture_launch(sim.step_graph, graph.warp_stream)

    def substep():
        # Contact history rolls into a new tensor every substep; a graph would keep
        # reading the tensor from capture time, so copy the result back into it.
        start = [dict(history) for history in histories]
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        graph.reuse(physics)
        env.scene.update(dt=env.physics_dt)
        env.metrics_manager.compute_substep()
        for history, tensors in zip(histories, start, strict=True):
            for key, tensor in tensors.items():
                tensor.copy_(history[key])
                history[key] = tensor

    def host_cycle():
        for _ in range(arm._host_substeps):
            substep()

    for bridge in (sim.data, sim.model):
        _wrap_arrays(bridge)
    with _capturable_writes():
        # Loads every kernel and initializes cuSOLVER before capture.
        graph.run_eagerly(host_cycle)
        graph.capture(host_cycle)
    if hasattr(graph, "svd"):
        # Only the captured kernels use this stream-bound workspace. A subsequent
        # eager controller call can originate on an arbitrary Torch stream.
        arm.capture_solver = None
    torch.cuda.synchronize(env.device)
    warp_stream = wp.get_stream(sim.wp_device).cuda_stream
    for bridge in (sim.data, sim.model):
        _check_arrays(bridge, warp_stream)
    env._clab_substep_graph = graph
    env._clab_host_cycles = cycles
    reset = env.cfg.events.get("reset_from_bank")
    env._clab_masked_reset = None
    if (
        env.cfg.auto_reset
        and reset is not None
        and "episode" in env.recorder_manager.active_terms
        and arm.cfg.stop_mode == "log"
        and env.event_manager.get_term_cfg("reset_from_bank").func.uses_training_distribution
    ):
        reset = env.event_manager.get_term_cfg("reset_from_bank")
        reset.func.prepare_masked_pool(reset.params["task"], reset.params["seed"])
        env._clab_endpoint = _EndpointSignals(env)
        env._clab_policy_io = _PolicyStepIO(env, graph.stream, env._clab_endpoint.constants)
        # The transition metric creates the hinge hold during endpoint warmup.
        # Capture its reset only after those world-local counters exist.
        env._clab_masked_reset = _MaskedReset(env)
    env.step = types.MethodType(_step_with_substep_graph, env)
    for sensor in env.scene.sensors.values():
        sensor._invalidate_cache()
    print(
        f"Substep CUDA Graph active ({graph.graphs} segments, {graph.eager_ops} eager SVD, "
        f"{graph.reused_graphs} shared physics graph replays per host cycle, "
        f"{cycles} cycles per policy step)",
        flush=True,
    )
    return {
        "segments_per_host_cycle": graph.graphs,
        "eager_per_host_cycle": graph.eager_ops,
        "physics_replays_per_host_cycle": graph.reused_graphs,
        "cycles_per_step": cycles,
    }


def _wrap_arrays(bridge):
    """Build mjlab's lazily created TorchArray wrappers now, outside any capture.

    A wrapper records Warp's current stream when first built and writes on it.
    Built inside the capture's scoped stream, it would keep writing on that
    non-blocking stream afterwards, unordered with the default stream (writes
    read index tensors the default stream had already reused).
    """
    struct = bridge.struct
    names = (
        [field.name for field in dataclasses.fields(struct)]
        if dataclasses.is_dataclass(struct)
        else list(vars(struct))
    )
    for name in names:
        child = getattr(bridge, name)
        if isinstance(child, WarpBridge):
            _wrap_arrays(child)


def _check_arrays(bridge, warp_stream):
    for name, wrapped in bridge._wrapped_cache.items():
        if isinstance(wrapped, WarpBridge):
            _check_arrays(wrapped, warp_stream)
        elif (
            isinstance(wrapped, TorchArray)
            and wrapped._torch_stream is not None
            and wrapped._torch_stream.cuda_stream != warp_stream
        ):
            raise RuntimeError(f"Simulation array {name} was wrapped on the capture stream")


@contextmanager
def _capturable_writes():
    """Issue TorchArray writes on the same capture stream as action kernels.

    TorchArray writes on Warp's stream; captured, they must be issued on the
    capture stream, in the same order relative to the kernels that read them.
    """
    setitem = TorchArray.__setitem__

    def direct(self, idx, value):
        self._tensor[idx] = value

    TorchArray.__setitem__ = direct
    try:
        yield
    finally:
        TorchArray.__setitem__ = setitem


def _replay_substeps(env):
    graph = env._clab_substep_graph
    caller = torch.cuda.current_stream(env.device)
    graph.stream.wait_stream(caller)
    with torch.cuda.stream(graph.stream):
        for _ in range(env._clab_host_cycles):
            graph.replay()
    caller.wait_stream(graph.stream)
    env._sim_step_counter += env.cfg.decimation
    for sensor in env.scene.sensors.values():
        sensor._invalidate_cache()


class _EndpointConstants(TorchFunctionMode):
    """Materialize literal poses and mesh index lists on the device before capture."""

    def __init__(self):
        super().__init__()
        self.tensors = {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.Tensor.to:
            src, *target = args
            options = dict(kwargs or {})
            if src.device.type == "cpu" and not src.requires_grad and not options.pop("copy", False):
                # Tensor.to(other / dtype, ...) has one fewer positional argument
                # than to(device, dtype, ...). The module parser excludes copy.
                copy_at = 2 if target and isinstance(target[0], (torch.Tensor, torch.dtype)) else 3
                if len(target) <= copy_at or not target[copy_at]:
                    device, dtype, _, layout = torch._C._nn._parse_to(*target[:copy_at], **options)
                    if device is not None and device.type == "cuda" and layout is None:
                        key = (id(src), device, dtype or src.dtype)
                        if key not in self.tensors:
                            # Retain the CPU constant (e.g. sweep.CORNERS) to pin its identity.
                            self.tensors[key] = (src, func(*args, **(kwargs or {})))
                        return self.tensors[key][1]
        if func is torch.Tensor.new_tensor and not kwargs and isinstance(args[1], (list, tuple)):
            def freeze(x):
                return tuple(map(freeze, x)) if isinstance(x, (list, tuple)) else x

            like, literal = args
            key = (like.device, like.dtype, freeze(literal))
            if key not in self.tensors:
                self.tensors[key] = func(*args)
            return self.tensors[key]
        if func is torch.Tensor.__getitem__ and isinstance(args[1], tuple):
            tensor, index = args
            # In hand.geom_position[..., slots, :], Torch copies the Python slot
            # list to CUDA on every read. The compiled gripper fixes these slots.
            if any(isinstance(col, (tuple, list)) for col in index):
                cols = []
                for col in index:
                    if isinstance(col, (tuple, list)) and all(type(i) is int for i in col):
                        key = (tensor.device, torch.long, tuple(col))
                        if key not in self.tensors:
                            self.tensors[key] = torch.tensor(
                                col, device=tensor.device, dtype=torch.long
                            )
                        col = self.tensors[key]
                    cols.append(col)
                args = (tensor, tuple(cols))
        return func(*args, **(kwargs or {}))


def _capture_graph(stream, fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
        result = fn()
    return graph, result


class _PolicyStepIO:
    """Capture the native action manager and the post-reset physical measurement."""

    def __init__(self, env, stream, constants):
        self.input = torch.zeros_like(env.action_manager.action)
        self.manager = env.observation_manager
        self.native_process = env.action_manager.process_action
        self.reset_event = env.event_manager.get_term_cfg("reset_from_bank").func

        def process():
            self.native_process(self.input)

        for _ in range(2):
            process()
        self.action_graph, _ = _capture_graph(stream, process)
        self.frame_graph = None
        if "frame" in self.manager.active_terms.get("actor", ()):
            # Collection-only benchmarks can omit observations altogether.
            self.frame_term = self.manager.get_term_cfg("actor", "frame")

            def measure():
                return self.frame_term.func(env, **self.frame_term.params)

            with constants:
                for _ in range(2):
                    measure()
                self.frame_graph, self.frame = _capture_graph(stream, measure)
        # Keep the action manager as the single dispatch and profiling entry point.
        env.action_manager.process_action = self.process_action

    def process_action(self, action):
        if not self.reset_event.uses_training_distribution:
            return self.native_process(action)
        # Keep ActionManager's width check before copy_, which could broadcast a single axis.
        if action.shape[1] != self.input.shape[1]:
            raise ValueError(
                f"Invalid action shape, expected: {self.input.shape[1]}, "
                f"received: {action.shape[1]}."
            )
        self.input.copy_(action)
        self.action_graph.replay()

    def compute_observations(self):
        if self.frame_graph is None:
            return self.manager.compute(update_history=True)

        def measure(*args, **kwargs):
            self.frame_graph.replay()
            return self.frame

        # mjlab clones this measurement before adding noise, appends at the live Python
        # CircularBuffer pointer and reads that same history for the critic. Explicit
        # resets and seeded evaluation also retain the original measurement function.
        with patch.object(self.frame_term, "func", measure):
            return self.manager.compute(update_history=True)


def _publish_transition(env, outputs):
    # Consumers may retain an endpoint through a reset or the following policy step.
    transition = env._kuka_transition
    transition.state, transition.native_candidate, transition.overflow = (
        value.clone() for value in outputs
    )
    transition.step = env.common_step_counter


class _EndpointSignals:
    """Evaluate the native termination predicates and reward terms from the forwarded plant."""

    def __init__(self, env):
        self.env = env
        stream = env._clab_substep_graph.stream
        stream.wait_stream(torch.cuda.current_stream(env.device))
        # Task reward caches use the real policy-step counter. Give warmup and
        # capture distinct, unreachable stamps (-1 means uninitialized).
        with torch.cuda.stream(stream), patch.object(env, "common_step_counter", -2):
            self.constants = _EndpointConstants()
            arm = env.action_manager.get_term("arm")
            # TorchScript profiles the first call and optimizes on the second.
            # Invalidate cached measurements before the next pass and capture.
            with self.constants:
                for _ in range(2):
                    env.termination_manager.compute()
                    env.reward_manager.compute(dt=env.step_dt)
                    env.metrics_manager.compute()
                    for sensor in env.scene.sensors.values():
                        sensor._invalidate_cache()
                    arm.invalidate_policy_frames()
                    env.common_step_counter -= 1
            # All eight training bindings implement this metric on fixed-size buffers.
            # Free-object and drawer bindings read the completed state; the two hinge
            # bindings also advance their independent clearance hold once here.
            capture_metrics = env.metrics_manager.active_terms == ["transition_capture"]
            hinge = capture_metrics and env._kuka_transition.hinge_hold is not None
            self.hinge_capture = None
            self.transition_outputs = None
            # TrainingSuccess requests a Warp graph launch before reading sensors.
            # It executes immediately before the Torch graph on every real step.
            with self.constants, patch.object(env.sim, "forward", lambda: None):
                self.terminations, self.done = _capture_graph(
                    stream, env.termination_manager.compute
                )

            def reward_and_metrics():
                reward = env.reward_manager.compute(dt=env.step_dt)
                if capture_metrics and not hinge:
                    env.metrics_manager.compute()
                return reward

            with self.constants:
                self.rewards, self.reward = _capture_graph(stream, reward_and_metrics)
                if hinge:
                    # Articulated clearance is timed separately in the collection benchmark.
                    self.hinge_capture, _ = _capture_graph(stream, env.metrics_manager.compute)
            if capture_metrics:
                transition = env._kuka_transition
                self.transition_outputs = (
                    transition.state,
                    transition.native_candidate,
                    transition.overflow,
                )
            self.frames = arm._policy_frames
        torch.cuda.current_stream(env.device).wait_stream(stream)

    def replay(self):
        env = self.env
        stream = env._clab_substep_graph.stream
        caller = torch.cuda.current_stream(env.device)
        stream.wait_stream(caller)
        with torch.cuda.stream(stream):
            env.sim.forward()
            self.terminations.replay()
            self.rewards.replay()
            if self.hinge_capture is not None:
                self.hinge_capture.replay()
            if self.transition_outputs is not None:
                _publish_transition(env, self.transition_outputs)
        caller.wait_stream(stream)
        # The captured reward FK populated these buffers at this integrated q.
        arm = env.action_manager.get_term("arm")
        arm._policy_frames = self.frames
        arm._tcp_stamp = arm._policy_stamp = env._sim_step_counter
        return self.done, self.reward


def _reset_episode_statistics(env, mask):
    """Reduce completed KUKA episodes on device before clearing their counters."""
    episode = env.recorder_manager.get_term("episode")
    arm = env.action_manager.get_term("arm")
    rewards = env.reward_manager._episode_sums
    done = mask[:, None] & (env.extras["reset_category"][:, None] == episode.kinds)
    n = mask.sum().clamp_min(1)
    causes = episode.stop_causes
    success = env.termination_manager.get_term("success")
    flags = (success, arm.would_stop, *causes.values())
    indicators = torch.stack(flags, 1)
    counts = (done[:, :, None] & indicators[:, None, :]).sum(0)
    returns = torch.where(done, sum(rewards.values())[:, None], 0).sum(0)
    columns = (
        "episodes",
        "successes",
        "would_stops",
        *(k + "_stops" for k in causes),
        "return_sum",
    )
    by_category = (done.sum(0), *counts.unbind(1), returns)
    log = {"episode_totals": torch.stack(by_category, 1)}
    for name, values in zip(columns, by_category, strict=True):
        for i, value in enumerate(values.unbind()):
            log[f"Episode_Metrics/type_{i}_{name}"] = value
    log["Train/would_stop_rate"] = counts[:, 1].sum() / n
    for i, (cause, flag) in enumerate(causes.items(), 2):
        env.extras["stop_causes"][cause].copy_(flag)
        log[f"Train/would_stop_{cause}_rate"] = counts[:, i].sum() / n
    for key, field in rewards.items():
        log["Episode_Reward/" + key] = torch.where(mask, field, 0).sum() / (
            n * env.max_episode_length_s
        )
        field.masked_fill_(mask, 0)
    for key in env.termination_manager.active_terms:
        log["Episode_Termination/" + key] = (env.termination_manager.get_term(key) & mask).sum()
    metrics = env.metrics_manager
    # install_capture registers the pre-reset endpoint as a "last" metric.
    for idx, key in enumerate(metrics.active_terms):
        log["Episode_Metrics/" + key] = torch.where(mask, metrics._step_values[:, idx], 0).sum() / n
        metrics._episode_sums[key].masked_fill_(mask, 0)
    if metrics.active_terms:
        metrics._step_count.masked_fill_(mask, 0)
        for cfg in metrics._class_term_cfgs:
            cfg.func.reset(env_ids=mask)
    return log


class _MaskedReset:
    """Fixed-shape equivalent of the KUKA training configuration's mjlab manager reset."""

    def __init__(self, env):
        self.env = env
        cfg = env.event_manager.get_term_cfg("reset_from_bank")
        self.event = cfg.func
        self.mask = env.sim._reset_mask
        stream = env._clab_substep_graph.stream
        stream.wait_stream(torch.cuda.current_stream(env.device))
        with torch.cuda.stream(stream):
            self.mask.fill_(False)
            # The physics reset graph owns CUDA allocation nodes; launch it alongside
            # this graph on the same stream, just as we do for the physics step.
            self.graph = torch.cuda.CUDAGraph()
            self.graph.capture_begin(capture_error_mode="thread_local")
            self.log = self.apply()
            self.graph.capture_end()
            # Recorders run after the new observation is assembled. Capture their
            # fixed-mask writes separately to preserve that ordering and keep the
            # scalar RHS of an indexed assignment out of policy dispatch.
            self.recorder_graph = None
            if any(
                type(term).record_post_reset is not RecorderTerm.record_post_reset
                for term in env.recorder_manager._terms.values()
            ):
                self.recorder_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    self.recorder_graph, stream=stream, capture_error_mode="thread_local"
                ):
                    env.recorder_manager.record_post_reset(self.mask)
        torch.cuda.current_stream(env.device).wait_stream(stream)

    def apply(self):
        env, mask = self.env, self.mask
        log = _reset_episode_statistics(env, mask)
        # EntityData.clear_state converts IDs to integer row/column indices. Its
        # actuator targets can instead be cleared directly with a broadcast mask.
        for entity in env.scene.entities.values():
            data = entity.data
            if data.is_actuated:
                for name in (
                    "joint_pos_target",
                    "joint_vel_target",
                    "joint_effort_target",
                    "tendon_len_target",
                    "tendon_vel_target",
                    "tendon_effort_target",
                    "site_effort_target",
                ):
                    field = getattr(data, name)
                    field.masked_fill_(mask.view(-1, *([1] * (field.ndim - 1))), 0)
                for actuator in entity.actuators:
                    actuator.reset(mask)
        for sensor in env.scene.sensors.values():
            sensor.reset(mask)
        self.event.reset_masked(env, mask)
        env.action_manager.get_term("arm").reset_masked(
            mask, self.event.goal, self.event.target, self.event.category, self.event.source_row
        )
        for group in env.observation_manager._group_obs_term_history_buffer.values():
            for history in group.values():
                # The next append backfills *all* frames for each zero-length row.
                history._num_pushes.masked_fill_(mask, 0)
        env.termination_manager.get_term_cfg("success").func.reset(mask)
        env.episode_length_buf.masked_fill_(mask, 0)
        env.scene.write_data_to_sim()
        return log


def _autoreset_masked(env):
    state = env._clab_masked_reset
    state.event.maintain_masked_pool()
    stream = env._clab_substep_graph.stream
    caller = torch.cuda.current_stream(env.device)
    stream.wait_stream(caller)
    with torch.cuda.stream(stream):
        state.mask.copy_(env.reset_buf)
        events = env.event_manager
        events._reset_term_last_triggered_step_id[0].masked_fill_(
            state.mask, env._sim_step_counter // env.cfg.decimation
        )
        events._reset_term_last_triggered_once[0].logical_or_(state.mask)
        wp.capture_launch(env.sim.reset_graph, env._clab_substep_graph.warp_stream)
        state.graph.replay()
    caller.wait_stream(stream)
    env.action_manager.get_term("arm").invalidate_policy_frames()
    for sensor in env.scene.sensors.values():
        sensor._invalidate_cache()
    env.extras["log"].update(state.log)
    # The runner retains one matrix per policy step until its next logging interval.
    env.extras["log"]["episode_totals"] = state.log["episode_totals"].clone()


def _step_with_substep_graph(self, action):
    """``ManagerBasedRlEnv.step`` (mjlab 1.5.3) with the decimation loop replayed."""
    if not self.cfg.auto_reset and torch.any(self._manual_reset_pending):
        pending_ids = self._manual_reset_pending.nonzero(as_tuple=False).squeeze(-1)
        raise RuntimeError(
            f"Environments {pending_ids.cpu().tolist()} must be reset via "
            "reset(env_ids=...) before calling step() again when auto_reset=False."
        )

    self.extras["log"] = dict()
    training = (
        self._clab_masked_reset is not None
        and self._clab_masked_reset.event.uses_training_distribution
    )
    self.action_manager.process_action(action.to(self.device))

    _replay_substeps(self)

    self.episode_length_buf += 1
    self.common_step_counter += 1

    if training:
        self.reset_buf, self.reward_buf = self._clab_endpoint.replay()
    else:
        self.reset_buf = self.termination_manager.compute()
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    self.reset_terminated = self.termination_manager.terminated
    self.reset_time_outs = self.termination_manager.time_outs
    if not training or self._clab_endpoint.transition_outputs is None:
        self.metrics_manager.compute()

    if training:
        _autoreset_masked(self)
        reset_env_ids = ()
    else:
        reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
    if self.cfg.auto_reset and len(reset_env_ids) > 0:
        self.recorder_manager.record_pre_reset(reset_env_ids)
        self._reset_idx(reset_env_ids)
        self.scene.write_data_to_sim()

    self.sim.forward()

    # The eight KUKA tasks have no commands or post-step recorder work to capture.
    # Keep extension hooks in mjlab order on either side of events, sensing and observations.
    self.command_manager.compute(dt=self.step_dt)

    if "step" in self.event_manager.available_modes:
        self.event_manager.apply(mode="step", dt=self.step_dt)
    if "interval" in self.event_manager.available_modes:
        self.event_manager.apply(mode="interval", dt=self.step_dt)

    self.sim.sense()
    self.obs_buf = (
        self._clab_policy_io.compute_observations()
        if training
        else self.observation_manager.compute(update_history=True)
    )

    if training:
        if self._clab_masked_reset.recorder_graph is not None:
            self._clab_masked_reset.recorder_graph.replay()
    elif self.cfg.auto_reset and len(reset_env_ids) > 0:
        self.recorder_manager.record_post_reset(reset_env_ids)
    elif len(reset_env_ids) > 0:
        self._manual_reset_pending[reset_env_ids] = True

    self.recorder_manager.record_post_step()

    return (
        self.obs_buf,
        self.reward_buf,
        self.reset_terminated,
        self.reset_time_outs,
        self.extras,
    )
