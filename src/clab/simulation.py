"""Capture the training cell's impedance cycles and physics substeps in CUDA graphs.

Use ``configure_cuda_graph(env, "substeps")`` before the first training reset.
Graph capture owns the substep loop; the environment still computes observations,
termination and reset. The cell uses metres, radians, seconds and the iiwa base frame.
"""

from __future__ import annotations

import dataclasses
import types
from contextlib import contextmanager

import torch
import warp as wp
from mjlab.sim.sim_data import TorchArray, WarpBridge, _contains_warp_arrays

from clab.cuda_graphs import SegmentedGraph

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

    Capture one FRI host cycle (5 ms), with the SVD as an eager break. The first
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
    torch.cuda.synchronize(env.device)
    warp_stream = wp.get_stream(sim.wp_device).cuda_stream
    for bridge in (sim.data, sim.model):
        _check_arrays(bridge, warp_stream)
    env._clab_substep_graph = graph
    env._clab_host_cycles = cycles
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
        value = getattr(struct, name)
        if isinstance(value, wp.array) or _contains_warp_arrays(value):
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


def _step_with_substep_graph(self, action):
    """``ManagerBasedRlEnv.step`` (mjlab 1.5.3) with the decimation loop replayed."""
    if not self.cfg.auto_reset and torch.any(self._manual_reset_pending):
        pending_ids = self._manual_reset_pending.nonzero(as_tuple=False).squeeze(-1)
        raise RuntimeError(
            f"Environments {pending_ids.cpu().tolist()} must be reset via "
            "reset(env_ids=...) before calling step() again when auto_reset=False."
        )

    self.extras["log"] = dict()
    self.action_manager.process_action(action.to(self.device))

    _replay_substeps(self)

    self.episode_length_buf += 1
    self.common_step_counter += 1

    self.reset_buf = self.termination_manager.compute()
    self.reset_terminated = self.termination_manager.terminated
    self.reset_time_outs = self.termination_manager.time_outs

    self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
    self.metrics_manager.compute()

    reset_env_ids = self.reset_buf.nonzero(as_tuple=False).squeeze(-1)
    if self.cfg.auto_reset and len(reset_env_ids) > 0:
        self.recorder_manager.record_pre_reset(reset_env_ids)
        self._reset_idx(reset_env_ids)
        self.scene.write_data_to_sim()

    self.sim.forward()

    self.command_manager.compute(dt=self.step_dt)

    if "step" in self.event_manager.available_modes:
        self.event_manager.apply(mode="step", dt=self.step_dt)
    if "interval" in self.event_manager.available_modes:
        self.event_manager.apply(mode="interval", dt=self.step_dt)

    self.sim.sense()
    self.obs_buf = self.observation_manager.compute(update_history=True)

    if self.cfg.auto_reset and len(reset_env_ids) > 0:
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
