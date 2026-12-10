"""Measure box_in_bin world-model accuracy and joint iteration time on one exclusive GPU.

From a synced checkout with the training reset bank and the GPU reservation, run e.g.

    uv run python tests/bench_speed_ablations.py wm-arch --save-replay runs/box-replay.pt
    uv run python tests/bench_speed_ablations.py wm-arch --replay runs/box-replay.pt --updates 1000
    uv run python tests/bench_speed_ablations.py throughput --presets baseline async-wm combined-full

Use --bank to select the training bank. Add --dry-run to either command for its Markdown
table without a GPU, bank or output files. Tables go to stdout, training logs to stderr.
Trials run sequentially in fresh interpreters so graph pools and compiler state are isolated.
Only --save-replay creates a persistent file (new path). Replay snapshots have data, count,
pointer and worlds, in vector-step × world order, with native SI coordinates in iiwa_link_0.

The combined presets use a 4,096-window model batch. combined-wm uses 3,072 worlds,
WM overlap, 5x1024 and one policy update. combined-full uses 4,096 worlds, full overlap,
4x1024 and two policy updates. fast-5x1024 and fast-4x1024 use 4,096 worlds, full
overlap and one policy update. All presets budget 10,240 new transitions per iteration
on average and 1,024,000 replay transitions rounded down to whole vector steps.

World-model ms/update excludes the first two updates for kernel warmup/capture (retains at
least one timed update). Each final loss weights valid steps in the same 4,096 windows.
Throughput collects with action noise 0.1 throughout. Joint iterations 1 and 2 warm up
both learners, then CUDA events measure iterations 3..11 of 12. Phase times can overlap.
Peak VRAM is the PyTorch allocated high-water mark. Free VRAM is the minimum device-wide
free memory sampled at measured iteration boundaries and includes simulator allocations.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

ARCHITECTURES = ((2048,) * 5, (1024,) * 5, (1024,) * 4, (512,) * 4)
BATCHES = (2048, 4096)
FIT_FIELDS = ("s", "s1", "a", "context")
WM_HEADER = (
    "config",
    "params",
    "val_step_loss",
    "train_eval_step_loss",
    "ms/update",
    "peak_vram_MiB",
)
SPEED_HEADER = (
    "preset",
    "sec/iter",
    "collection_s",
    "wm_s",
    "actor_s",
    "critic_s",
    "peak_vram_MiB",
    "free_vram_MiB",
)


@dataclass(frozen=True)
class Preset:
    worlds: int = 2048
    hidden: tuple = ARCHITECTURES[0]
    batch: int = 2048
    overlap: str = "none"
    utd: int = 1


PRESETS = {
    "baseline": Preset(),
    "async-wm": Preset(overlap="wm"),
    "async-full": Preset(overlap="full"),
    "envs-3072": Preset(worlds=3072),
    "envs-4096": Preset(worlds=4096),
    "wm-5x1024": Preset(hidden=ARCHITECTURES[1]),
    "wm-4x1024": Preset(hidden=ARCHITECTURES[2]),
    "wm-bs4096": Preset(batch=4096),
    "utd-2": Preset(utd=2),
    "combined-wm": Preset(worlds=3072, overlap="wm", hidden=ARCHITECTURES[1], batch=4096),
    "combined-full": Preset(
        worlds=4096, overlap="full", hidden=ARCHITECTURES[2], batch=4096, utd=2
    ),
    "fast-5x1024": Preset(worlds=4096, overlap="full", hidden=ARCHITECTURES[1], batch=4096),
    "fast-4x1024": Preset(worlds=4096, overlap="full", hidden=ARCHITECTURES[2], batch=4096),
}


def _gpu_slot():
    """Check the exclusive single-GPU slot outside the measured event spans."""

    def query(kind, field):
        return subprocess.check_output(
            ["nvidia-smi", f"--query-{kind}={field}", "--format=csv,noheader,nounits"], text=True
        ).strip()

    other = set(query("compute-apps", "pid").splitlines()) - {str(os.getpid())}
    if other:
        raise RuntimeError(f"GPU occupied by compute PID(s) {', '.join(sorted(other))}")
    free = int(query("gpu", "memory.free"))
    if free < 3072:
        raise RuntimeError(f"Only {free} MiB of GPU memory free (3 GiB headroom required)")
    return free


def _seed():
    import numpy as np
    import torch

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


@contextmanager
def _runner(worlds, bank, algorithm, run, output):
    from mjlab.envs import ManagerBasedRlEnv

    from clab.algorithms.supermimic.runner import SuperMimicRunner
    from clab.rl.adapter import KukaAdapter
    from clab.rl.env_cfg import make_train_env_cfg
    from clab.simulation import configure_cuda_graph

    cfg = make_train_env_cfg("box_in_bin", worlds, Path(bank).resolve(strict=True), seed=0)
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        adapter = KukaAdapter(env)
        configure_cuda_graph(env, "substeps")
        runner = SuperMimicRunner(
            env=env,
            adapter=adapter,
            config=algorithm,
            run_config=run,
            task="box_in_bin",
            output=output,
            logger="none",
        )
        try:
            yield runner
        finally:
            runner.close()
    finally:
        env.close()


def _verify_collection(runner):
    counters = (
        runner.diverged_transitions,
        runner.physics_overflow_world_steps,
        runner.contact_match_overflow_world_steps,
    )
    print(
        f"obs_err={runner.max_observation_error:.8g} compared={runner.reward_comparison_count} "
        f"diverged/physics_overflow/contact_overflow={counters}",
        flush=True,
    )
    if not (
        runner.reward_comparison_count
        and runner.max_observation_error <= 1e-5
        and not any(counters)
    ):
        raise RuntimeError("Native observation, divergence or overflow gate failed")


def _collect(bank, replay, workdir):
    import torch

    from clab.algorithms.supermimic.config import SuperMimicConfig
    from clab.algorithms.supermimic.runner import RunConfig

    run = RunConfig(
        buffer_steps=100,
        warmup_steps=100,
        compile_world_model=False,
        compile_policy_update=False,
        validation_fraction=0.05,
    )
    with _runner(2048, bank, SuperMimicConfig(), run, workdir) as runner:
        runner.collect(100, warmup=True)
        _verify_collection(runner)
        buffer = runner.buffer
        data = {k: v.cpu() for k, v in buffer.data.items()}
        with Path(replay).open("xb") as stream:
            torch.save(
                dict(data=data, count=buffer.size, pointer=buffer.ptr, worlds=buffer.num_envs),
                stream,
            )


def _offline_replay(replay, device):
    import torch

    from clab.algorithms.supermimic.buffer import ReplayBuffer
    from clab.cell.control import imp_action_cfg
    from clab.cell.robot import robot_spec
    from clab.rl.kinematics import GripperKinematics
    from clab.rl.kuka_mdp import Fields
    from clab.rl.tasks.box_in_bin.capture import BOX_CONTEXT_FIELDS
    from clab.rl.tasks.box_in_bin.mdp import BoxInBinMDP

    mdp = BoxInBinMDP(
        GripperKinematics(robot_spec(actuation="torque").compile(), prefix=""),
        Fields(BOX_CONTEXT_FIELDS),
        action_cfg=imp_action_cfg(input_mode="relative", dtype=torch.float32),
    )
    snap = torch.load(replay, map_location="cpu", weights_only=True, mmap=True)
    data = snap["data"]
    rows, worlds = data["s"].shape[:2]
    buffer = ReplayBuffer(
        rows, worlds, mdp.state_dim, mdp.action_dim, mdp.context_dim, data["obs"].shape[-1], device
    )
    # Offline fitting reads only these fields. Older snapshots can have a different actor observation.
    for key in (*FIT_FIELDS, "terminated", "truncated", "valid"):
        buffer.data[key].copy_(data[key])
    buffer.size, buffer.ptr = snap["count"], snap["pointer"] % rows
    return mdp, buffer


def _fit_moments(agent, buffer, training_worlds):
    import torch

    ok = torch.ones((), dtype=torch.bool, device=buffer.device)
    for t in range(0, buffer.size, 10):
        ages = torch.arange(t, min(t + 10, buffer.size), device=buffer.device)
        rows = (buffer.ptr - buffer.size + ages) % buffer.capacity_steps
        ok &= agent.observe_transitions(
            *(buffer.data[k][rows, :training_worlds] for k in (*FIT_FIELDS, "valid"))
        )
    if not ok:
        raise FloatingPointError("Non-finite training-world replay normalizer")


def _eval_loss(agent, windows):
    import torch

    # The fitting loss requires the configured batch shape. Combine chunk means using
    # valid-step counts, since native terminals mask different numbers of window tails.
    mass = []
    loss = []
    for offset in range(0, len(windows["s"]), agent.cfg.wm_batch_size):
        batch = {k: v[offset : offset + agent.cfg.wm_batch_size] for k, v in windows.items()}
        count = batch["mask"].sum()
        mass.append(count)
        loss.append(count * agent.world_model_step_loss(batch))
    return (torch.stack(loss).sum() / torch.stack(mass).sum()).item()


def _fit(replay, hidden, batch, updates):
    import torch

    from clab.algorithms.supermimic.agent import SuperMimicAgent
    from clab.algorithms.supermimic.config import SuperMimicConfig

    mdp, buffer = _offline_replay(replay, "cuda:0")
    split = buffer.num_envs - round(0.05 * buffer.num_envs)
    cfg = SuperMimicConfig(wm_hidden=tuple(hidden), wm_batch_size=batch)
    agent = SuperMimicAgent(mdp, cfg, buffer.device)
    _fit_moments(agent, buffer, split)
    agent.enable_world_model_compile()
    torch.manual_seed(1)  # Make training draws independent of the number of parameters initialized.
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    warmup = min(2, updates - 1)
    torch.cuda.reset_peak_memory_stats()
    for step in range(updates):
        if step == warmup:
            start.record()
        agent.update_world_model(buffer, env_range=(0, split))
    end.record()
    agent.check_world_model_updates()
    end.synchronize()
    ms = start.elapsed_time(end) / (updates - warmup)
    peak = torch.cuda.max_memory_allocated() / 2**20
    torch.manual_seed(2)
    losses = []
    for bounds in ((split, buffer.num_envs), (0, split)):
        windows = buffer.sample_windows(4096, cfg.wm_window, keys=FIT_FIELDS, env_range=bounds)
        losses.append(_eval_loss(agent, windows))
    if not all(map(math.isfinite, losses)):
        raise FloatingPointError(f"Non-finite replay evaluation losses {losses}")
    params = sum(p.numel() for p in agent.wm.parameters())
    return [params, *(f"{loss:.6g}" for loss in losses), f"{ms:.3f}", f"{peak:.0f}"]


def _throughput(name, bank, workdir):
    import torch

    from clab.algorithms.supermimic.config import SuperMimicConfig
    from clab.algorithms.supermimic.runner import RunConfig
    from clab.algorithms.supermimic.train import with_replay_budget

    spec = PRESETS[name]
    cfg = SuperMimicConfig(wm_hidden=spec.hidden, wm_batch_size=spec.batch)
    run = with_replay_budget(
        RunConfig(
            iterations=12,
            world_model_only_iterations=0,
            async_overlap=spec.overlap,
            policy_updates_per_iter=spec.utd,
            updates_per_sim_step=spec.worlds / 10_240,
        ),
        spec.worlds,
    )
    samples, free = [], []

    def record(iteration, seconds):
        free_mib = torch.cuda.mem_get_info()[0] // 2**20
        if free_mib < 3072:
            raise RuntimeError(f"Iteration {iteration} has only {free_mib} MiB of GPU memory free")
        free.append(free_mib)
        samples.append(seconds.copy())

    torch.cuda.reset_peak_memory_stats()
    with _runner(spec.worlds, bank, cfg, run, workdir) as runner, runner.compiler:
        runner.run(iteration_callback=record, timing_iterations=range(3, 12))
        _verify_collection(runner)
        peak = torch.cuda.max_memory_allocated() / 2**20
    keys = ("iteration", "collection", "world_model", "actor", "critic")
    return [*(f"{fmean(row[k] for row in samples):.4f}" for k in keys), f"{peak:.0f}", min(free)]


def _worker(result_path, request):
    _gpu_slot()
    _seed()
    mode, *args = json.loads(request)
    if mode == "collect":
        _collect(*args, result_path.parent)
        row = []
    elif mode == "wm-arch":
        row = _fit(*args)
    else:
        row = _throughput(*args, result_path.parent)
    _gpu_slot()
    result_path.write_text(json.dumps(row))


def _trial(workdir, mode, *args):
    # A completed process releases both Warp's pools and PyTorch's CUDA graphs.
    with TemporaryDirectory(dir=workdir) as case:
        result = Path(case) / "result.json"
        subprocess.run(
            [sys.executable, __file__, "--worker", str(result), json.dumps([mode, *args])],
            stdout=sys.stderr,
            check=True,
        )
        return json.loads(result.read_text())


def _row(values):
    print("| " + " | ".join(map(str, values)) + " |", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dry-run", action="store_true", help="print planned table on CPU")
    commands = parser.add_subparsers(required=True, dest="command")
    wm = commands.add_parser("wm-arch", help="fit four architectures at two batch sizes")
    source = wm.add_mutually_exclusive_group()
    source.add_argument("--replay", type=Path, help="existing box_in_bin tensor snapshot")
    source.add_argument(
        "--save-replay", type=Path, help="save the fresh 100-step replay to a new file"
    )
    wm.add_argument("--updates", type=int, default=1000)
    speed = commands.add_parser("throughput", help="time 12 joint-training iterations per preset")
    speed.add_argument("--presets", nargs="+", choices=PRESETS, default=list(PRESETS))
    for sub in (wm, speed):
        sub.add_argument("--bank", type=Path, default=Path("banks/box_in_bin/train.pt"))
        sub.add_argument(
            "--dry-run",
            action="store_true",
            default=argparse.SUPPRESS,
            help="print planned table on CPU",
        )
    args = parser.parse_args(argv)
    wm_mode = args.command == "wm-arch"
    if wm_mode and args.updates < 1:
        parser.error("--updates must be positive")
    header = WM_HEADER if wm_mode else SPEED_HEADER
    if wm_mode:
        cases = [(f"{len(h)}x{h[0]} / {b}", (h, b)) for h in ARCHITECTURES for b in BATCHES]
    else:
        cases = [(p, ()) for p in args.presets]
    _row(header)
    _row(["---"] * len(header))
    if args.dry_run:
        for label, _ in cases:
            _row([label, *(["—"] * (len(header) - 1))])
        return

    with TemporaryDirectory(prefix="clab-ablation-") as workdir:
        if wm_mode:
            replay = args.replay or args.save_replay or Path(workdir) / "replay.pt"
            if args.replay is None:
                replay.parent.mkdir(parents=True, exist_ok=True)
                _trial(workdir, "collect", str(args.bank), str(replay))
        for label, config in cases:
            if wm_mode:
                row = _trial(workdir, "wm-arch", str(replay), *config, args.updates)
            else:
                row = _trial(workdir, "throughput", label, str(args.bank))
            _row([label, *row])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _worker(Path(sys.argv[2]), sys.argv[3])
    else:
        main()
