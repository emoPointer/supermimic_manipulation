"""Measure KUKA collection time and contact capacities using an installed CLab environment.

Reserve the exclusive GPU before running, then start a fresh process per configuration:
    uv run python tests/collection_benchmark.py step box_in_bin --worlds 1024 \
        --bank banks/box_in_bin/train.pt --trace --output runs/wp-p2/box-step.json
    uv run python tests/collection_benchmark.py capacity banana --worlds 32 \
        --bank banks/banana/train.pt --output runs/wp-p2/banana-capacity.json

Step uses staggered native horizons, uniform relative actions and the FP32 substep
graph. For tasks with a learning binding this is the full training environment.
Other tasks use the native scene, training action, shared rewards, native success,
bank and termination managers without task-specific observations or state capture.
CUDA event spans include CPU submission gaps. --trace separately measures actual
device coverage using CUPTI. Collection wall time excludes instrumentation, graph
capture and warmup. The scaled time for 10,240 transitions excludes runner costs.

Capacity samples every 1 ms tick in one full varied-expert rollout from category
zero (Gaussian command noise, --expert-noise) and one random-relative-action rollout from all categories. --steps shortens
each rollout (default: full native horizon). --capacities NCON NJ overrides only
allocation sizes. --device cpu supports a small capacity smoke. Coordinates are
SI in iiwa_link_0. Prints JSON and writes/overwrites only the optional JSON output.
"""

import argparse
import json
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from test_kuka_mdp import _relative_env_cfg

from clab import simulation
from clab.control.actions import arm_term
from clab.control.arm import rotation_from_vector, rotation_vector
from clab.rl import env_cfg
from clab.rl.tasks import TASK_BINDINGS
from clab.simulation import CONTACT_MATCH_OVERFLOW, configure_cuda_graph
from clab.tasks import load_task


def make_cfg(args, task):
    bound = task.name in TASK_BINDINGS
    cfg = env_cfg.make_train_env_cfg(
        task.name if bound else "box_in_bin", args.worlds, bank=args.bank, seed=args.seed
    )
    if not bound:
        native = _relative_env_cfg(task, args.worlds)
        cfg.scene = native.scene
        # The same harness also runs against f6cfa51, before measured training sizes.
        cfg.sim = (
            env_cfg.collection_sim_cfg(task)
            if hasattr(env_cfg, "collection_sim_cfg")
            else native.sim
        )
        if task.name == "shelf_place" and hasattr(env_cfg, "shelf_startup_scene"):
            cfg.scene = env_cfg.shelf_startup_scene(cfg.scene)
        cfg.episode_length_s = task.horizon_s
        cfg.events["reset_from_bank"].params["task"] = task
        cfg.terminations["success"].params["predicate"] = task.success
        cfg.observations = {}
        cfg.metrics = {}
        for name in ("reaching", "transport"):
            del cfg.rewards[name]
    if args.capacities:
        cfg.sim.nconmax, cfg.sim.njmax = args.capacities
    if args.mode == "capacity":
        # The expert's plan must run from its native start through the full horizon.
        cfg.events["reset_from_bank"].params["category"] = 0
        cfg.observations.clear()
        cfg.rewards.clear()
        cfg.terminations.clear()
        cfg.metrics.clear()
        cfg.recorders.clear()
    return cfg


@wp.kernel
def _count_contacts(nacon: wp.array[int], world: wp.array[int], ncon: wp.array[int]):
    i = wp.tid()
    if i < nacon[0]:
        wp.atomic_add(ncon, world[i], 1)


@wp.kernel
def _record_peak(
    ncon: wp.array[int], nefc: wp.array[int], overflow: wp.array[int], peak: wp.array2d[int]
):
    i = wp.tid()
    peak[i, 0] = wp.max(peak[i, 0], ncon[i])
    peak[i, 1] = wp.max(peak[i, 1], nefc[i])
    peak[i, 2] = peak[i, 2] | overflow[i]


class Peaks:
    def __init__(self, env):
        self.device = env.sim.wp_device
        self.data = env.sim.wp_data
        self.ncon = wp.zeros(env.num_envs, dtype=int, device=self.device)
        self.peak = wp.zeros((env.num_envs, 3), dtype=int, device=self.device)

    def observe(self):
        d = self.data
        self.ncon.zero_()
        wp.launch(
            _count_contacts, d.naconmax, [d.nacon, d.contact.worldid, self.ncon], device=self.device
        )
        wp.launch(
            _record_peak,
            len(self.ncon),
            [self.ncon, d.nefc, d.overflow, self.peak],
            device=self.device,
        )

    def summary(self, labels):
        peak = torch.from_numpy(self.peak.numpy())
        groups = {}
        for label in labels.unique().tolist():
            group = peak[labels == label]
            groups[label] = dict(
                worlds=len(group),
                ncon=int(group[:, 0].max()),
                nefc=int(group[:, 1].max()),
                physics_overflow_worlds=int(((group[:, 2] & ~CONTACT_MATCH_OVERFLOW) != 0).sum()),
                contact_match_overflow_worlds=int(
                    ((group[:, 2] & CONTACT_MATCH_OVERFLOW) != 0).sum()
                ),
            )
        return groups


def capacity(env, task, args):
    reset = env.event_manager.get_term_cfg("reset_from_bank")
    peaks = Peaks(env)
    # The production substep capture includes compute_substep() after every physics tick.
    env.metrics_manager.compute_substep = peaks.observe
    if env.sim.wp_device.is_cuda:
        configure_cuda_graph(env, "substeps")
    steps = args.steps or round(task.horizon_s / env.step_dt)
    generator = torch.Generator(device=env.device).manual_seed(args.seed + 1)
    noise_rng = torch.Generator(device=env.device).manual_seed(args.seed + 2)
    rows = torch.arange(args.worlds)
    labels = rows % reset.func.num_categories
    if len(labels.unique()) != reset.func.num_categories:
        raise ValueError("Capacity measurement needs at least one world for every bank category")
    result = {}
    for mode in ("expert", "random"):
        reset.params["category"] = 0 if mode == "expert" else labels
        env.reset()
        peaks.peak.zero_()
        expert = None
        if mode == "expert":
            expert = task.expert(env)
            expert.vary(1.0, (rows + args.seed).tolist())
            expert.reset()
        arm = arm_term(env)
        for _ in range(steps):
            if expert is None:
                action = torch.rand(args.worlds, 7, generator=generator, device=env.device) * 2 - 1
            else:
                absolute = expert.act()
                # Convert the absolute target into the relative policy coordinates of training.
                position, rotation = expert.ctx.position, expert.ctx.rotation
                delta_pos = (absolute[:, :3] - position) / arm.cfg.position_scale
                delta_rot = rotation_vector(rotation_from_vector(absolute[:, 3:6]) @ rotation.mT)
                action = torch.cat(
                    (delta_pos, delta_rot / arm.cfg.orientation_scale, absolute[:, 6:]), -1
                )
                action = action.clamp(-1, 1) + args.expert_noise * torch.randn(
                    action.shape, device=env.device, generator=noise_rng
                )
            env.step(action)
        categories = env.extras["reset_category"].cpu()
        expected = torch.zeros_like(labels) if mode == "expert" else labels
        torch.testing.assert_close(categories, expected)
        result[mode] = peaks.summary(categories)
        if expert:
            result["expert_finished"] = int(expert.finished.sum())
            result["expert_failed"] = int(expert.failed.sum())
    return dict(
        steps_per_rollout=steps,
        substeps_per_rollout=steps * env.cfg.decimation,
        expert_noise_std=args.expert_noise,
        **result,
    )


class EventTimes:
    def __init__(self):
        self.spans = []
        self.active = []

    def time(self, name, fn, *args, **kwargs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        parent = self.active[-1] if self.active else None
        self.spans.append((name, parent, start, end))
        self.active.append(name)
        start.record()
        try:
            return fn(*args, **kwargs)
        finally:
            end.record()
            self.active.pop()

    def hook(self, stack, obj, method, name):
        fn = getattr(obj, method)
        stack.enter_context(
            patch.object(obj, method, lambda *a, **kw: self.time(name, fn, *a, **kw))
        )

    def per_step(self, steps):
        times = Counter()
        counts = Counter()
        for name, parent, begin, end in self.spans:
            dt = begin.elapsed_time(end) / steps
            times[name] += dt
            counts[name] += 1
            if parent:
                times[parent] -= dt
        return dict(exclusive_ms={k: round(v, 3) for k, v in times.items()}, calls=dict(counts))


def phase_hooks(env):
    hooks = [
        (env.action_manager, "process_action", "action"),
        (env._clab_substep_graph, "replay", "control_and_scene"),
        (torch.linalg, "svd", "svd"),
        (env.termination_manager, "compute", "terminations"),
        (env.reward_manager, "compute", "rewards"),
        (env.metrics_manager, "compute", "capture_metrics"),
        (env.recorder_manager, "record_pre_reset", "autoreset"),
        (env, "_reset_idx", "autoreset"),
        (env.recorder_manager, "record_post_reset", "autoreset"),
        (env.sim, "forward", "forward_sense"),
        (env.sim, "sense", "forward_sense"),
        (env.observation_manager, "compute", "observations"),
    ]
    if hasattr(env, "_clab_endpoint"):
        hooks.extend(
            (
                (env._clab_endpoint.terminations, "replay", "terminations"),
                (env._clab_endpoint.rewards, "replay", "rewards"),
            )
        )
        if env._clab_endpoint.hinge_capture is not None:
            hooks.append((env._clab_endpoint.hinge_capture, "replay", "capture_metrics"))
    if hasattr(simulation, "_autoreset_masked"):
        hooks.append((simulation, "_autoreset_masked", "autoreset"))
        recorder = env._clab_masked_reset.recorder_graph
        if recorder is not None:
            hooks.append((recorder, "replay", "autoreset"))
    return hooks


def trace_step(env, action):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    torch.cuda.synchronize()
    with ExitStack() as stack, torch.profiler.profile(activities=activities) as trace:

        def annotate(owner, method, label):
            fn = getattr(owner, method)

            def wrapped(*a, **kw):
                with torch.profiler.record_function("collection/" + label):
                    return fn(*a, **kw)

            stack.enter_context(patch.object(owner, method, wrapped))

        for owner, method, label in phase_hooks(env):
            annotate(owner, method, label)
        annotate(arm_term(env), "reset", "arm_reset")
        with torch.profiler.record_function("collection_policy_step"):
            env.step(action)
            torch.cuda.synchronize()
    with TemporaryDirectory() as folder:
        path = Path(folder) / "trace.json"
        trace.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    scope = next(
        e
        for e in events
        if e.get("name") == "collection_policy_step" and e.get("cat") == "user_annotation"
    )
    first, end = scope["ts"], scope["ts"] + scope["dur"]
    annotations = sorted(
        (
            e
            for e in events
            if e.get("name", "").startswith("collection/")
            and e.get("cat") == "user_annotation"
            and e["tid"] == scope["tid"]
        ),
        key=lambda e: e["dur"],
    )
    merged = []
    counts = Counter()
    sync_scopes = Counter()
    d2h = {
        e["args"]["correlation"]
        for e in events
        if e.get("cat") == "gpu_memcpy" and "DtoH" in e["name"] and "correlation" in e["args"]
    }
    for event in sorted((e for e in events if e.get("ph") == "X"), key=lambda e: e["ts"]):
        lo, hi = max(first, event["ts"]), min(end, event["ts"] + event["dur"])
        if hi <= lo:
            continue
        name = event.get("name")
        if event["pid"] == scope["pid"] and event["tid"] == scope["tid"]:
            if (
                name in ("aten::nonzero", "aten::_local_scalar_dense", "aten::item")
                or "Synchronize" in name
                or (
                    event.get("cat") in ("cuda_runtime", "cuda_driver")
                    and event.get("args", {}).get("correlation") in d2h
                )
            ):
                counts[name] += 1
                group = next(
                    (a["name"] for a in annotations if a["ts"] <= lo and a["ts"] + a["dur"] >= hi),
                    "step wrapper",
                )
                sync_scopes[group + "/" + name] += 1
        if event.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        if event["args"].get("device") != torch.cuda.current_device():
            continue
        counts[event["cat"]] += 1
        if event["args"].get("graph node id", event["args"].get("graphNodeId", 0)):
            counts["graph_node_records"] += 1
        if merged and merged[-1][1] >= lo:
            merged[-1][1] = max(hi, merged[-1][1])
        else:
            merged.append([lo, hi])
    if not merged:
        raise RuntimeError("CUPTI did not record GPU activities inside the policy step")
    busy = sum(b - a for a, b in merged)
    return dict(
        wall_ms=(end - first) / 1000,
        gpu_busy_ms=busy / 1000,
        gpu_uncovered_ms=(end - first - busy) / 1000,
        reset_worlds=int(env.reset_buf.sum()),
        activity_counts=dict(counts),
        host_sync_by_scope=dict(sync_scopes),
    )


def native_svd_calibration(env):
    """Isolate ten captured solves on one measured Jacobian batch after the timed rollout."""
    from clab.cuda_graphs import CapturedJacobianSVD

    arm = arm_term(env)
    ctrl = arm.controller
    stream = env._clab_substep_graph.stream
    stream.wait_stream(torch.cuda.current_stream(env.device))
    with torch.cuda.stream(stream):
        frames = ctrl.arm.frames(ctrl.q_des)
        point, _ = ctrl.arm.tip_pose(frames)
        jac = ctrl.scale[None, :, None] * ctrl.arm.jacobian(frames, point)
        op = CapturedJacobianSVD(env.num_envs, stream)
        cycles = env.cfg.decimation // arm._host_substeps
        op(jac)
        graph = torch.cuda.CUDAGraph()
        # The environment's native-layout producer can still be servicing its
        # own stream while this independent diagnostic captures its solves.
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            for _ in range(cycles):
                op(jac)
        graph.replay()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(20):
            graph.replay()
        end.record()
        end.synchronize()
        ms = begin.elapsed_time(end) / 20
        op.close()
    return dict(calls_per_replay=cycles, timed_replays=20, cuda_ms_per_replay=ms)


def timed_step(env, task, args):
    configure_cuda_graph(env, "substeps")
    steps = args.steps or 20
    actions = (
        torch.rand(
            steps + 3,
            args.worlds,
            7,
            generator=torch.Generator(device=env.device).manual_seed(args.seed + 1),
            device=env.device,
        )
        * 2
        - 1
    )
    ages = torch.arange(args.worlds, device=env.device) * env.max_episode_length // args.worlds
    env.reset()
    env.episode_length_buf.copy_(ages)
    for action in actions[:3]:
        env.step(action)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for action in actions[3:]:
        env.step(action)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result = dict(
        scope="full training environment"
        if task.name in TASK_BINDINGS
        else "native scene, shared training terms",
        steps=steps,
        wall_policy_ms=elapsed * 1000 / steps,
        world_steps_s=args.worlds * steps / elapsed,
        env_seconds_per_10240=10240 * elapsed / (args.worlds * steps),
    )
    # Use Warp's stream for this separate profiling pass so all brackets are ordered.
    stream = env._clab_substep_graph.stream
    with torch.cuda.stream(stream), ExitStack() as stack:
        env.episode_length_buf.copy_(ages)
        timing = EventTimes()
        for obj, method, name in phase_hooks(env):
            timing.hook(stack, obj, method, name)
        launch = wp.capture_launch

        def timed_launch(graph, *a, **kw):
            if graph is env.sim.step_graph:
                return timing.time("physics", launch, graph, *a, **kw)
            return launch(graph, *a, **kw)

        stack.enter_context(patch.object(wp, "capture_launch", timed_launch))
        resets = torch.zeros((), dtype=torch.long, device=env.device)
        for action in actions[3:]:
            _, _, terminated, truncated, _ = timing.time("other", env.step, action)
            resets += (terminated | truncated).sum()
        torch.cuda.synchronize()
        result.update(timing.per_step(steps), reset_worlds=int(resets))
    if args.trace:
        result["trace"] = trace_step(env, actions[0])
    if env._clab_substep_graph.eager_ops == 0:
        result["standalone_native_svd"] = native_svd_calibration(env)
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=("step", "capacity"))
    parser.add_argument("task")
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--capacities", type=int, nargs=2, metavar=("NCON", "NJ"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument(
        "--expert-noise",
        type=float,
        default=0.1,
        help="Gaussian standard deviation in raw relative-action units",
    )
    args = parser.parse_args()
    task = load_task(args.task)
    cfg = make_cfg(args, task)
    env = ManagerBasedRlEnv(cfg, args.device)
    try:
        fn = capacity if args.mode == "capacity" else timed_step
        result = dict(
            task=task.name,
            mode=args.mode,
            worlds=args.worlds,
            seed=args.seed,
            bank=args.bank.name if args.bank else None,
            device=args.device,
            matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            nconmax=cfg.sim.nconmax,
            njmax=cfg.sim.njmax,
            **fn(env, task, args),
        )
    finally:
        env.close()
    out = json.dumps(result, indent=2)
    print(out, flush=True)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(out + "\n")


if __name__ == "__main__":
    main()
