"""Evaluate a saved actor on complete native KUKA episodes and report rates by reset category.

    clab eval policy --task box_in_bin --checkpoint model.pt --bank held_out.pt \
        --episodes-per-category 256 --clab-seeds 100

The CLab protocol uses layout seed 10,000,000 + i at both 1x and 2x
the native horizon. The controller uses FP64 and terminates individual worlds on
a safety stop. Prints JSON counts and rates and optionally writes them to --output.
"""

from __future__ import annotations

import json
from itertools import batched
from pathlib import Path

from clab.cli import add_control_latency


def add_arguments(parser):
    add_control_latency(parser, default=(0,))
    parser.add_argument("--task", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--episodes-per-category", type=int, default=100)
    parser.add_argument("--clab-seeds", type=int, default=100,
                        help="native category-zero seeds at both horizons (default 100, 0 skips)")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cuda-graph-mode", choices=("auto", "plain", "substeps"), default="substeps")
    parser.add_argument("--output", type=Path)


def _rollout(env, actor, assignments):
    """Each (category, seed) pair contributes its first episode, including early safety stops."""
    import torch

    from clab.env.make import reset_episodes

    cfg = env.event_manager.get_term_cfg("reset_from_bank")
    counts = {}
    for batch in batched(assignments, env.num_envs):
        categories, seeds = zip(*batch, strict=True)
        padded = categories + categories[-1:] * (env.num_envs - len(batch))
        cfg.params["category"] = torch.tensor(padded, device=env.device)
        reset_episodes(env, list(seeds))
        obs = env.obs_buf
        active = torch.arange(env.num_envs, device=env.device) < len(batch)
        succeeded = torch.zeros_like(active)
        diverged = torch.zeros_like(active)
        causes = {name: torch.zeros_like(active) for name in ("guard", "contact", "infeasible")}
        for _ in range(env.max_episode_length):
            obs, _, terminated, truncated, _ = env.step(actor(obs))
            finishing = active & (terminated | truncated)
            succeeded |= finishing & env.termination_manager.get_term("success")
            diverged |= finishing & env.termination_manager.get_term("nonfinite")
            for name, flagged in env.extras["stop_causes"].items():
                causes[name] |= finishing & flagged
            active &= ~finishing
            if not active.any():
                break
        if active.any():
            raise RuntimeError("Evaluation horizon ended before all requested episodes completed")
        # A physical stop and nonfinite IK can occur in the same finishing step.
        stopped = torch.stack(tuple(causes.values())).any(0)
        succeeded &= ~(stopped | diverged)
        results = torch.stack((succeeded, stopped, diverged, *causes.values()), dim=-1)[:len(batch)].tolist()
        for category, (success, stop, invalid, *flags) in zip(categories, results, strict=True):
            row = counts.setdefault(category, dict(episodes=0, successes=0, stops=0, nonfinite=0))
            row["episodes"] += 1
            row["successes"] += success
            row["stops"] += stop
            row["nonfinite"] += invalid
            for name, flagged in zip(causes, flags, strict=True):
                key = name + "_stops"
                row[key] = row.get(key, 0) + flagged
    for row in counts.values():
        row["success_rate"] = row["successes"] / row["episodes"]
        row["stop_rate"] = row["stops"] / row["episodes"]
        for name in ("guard", "contact", "infeasible"):
            row[name + "_stop_rate"] = row[name + "_stops"] / row["episodes"]
    return counts


def run(args):
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from clab.algorithms.supermimic.inference import load_policy
    from clab.rl.env_cfg import make_train_env_cfg
    from clab.simulation import configure_cuda_graph

    if min(args.episodes_per_category, args.num_envs) < 1 or args.clab_seeds < 0:
        raise ValueError("Expected positive bank episode/world counts and a nonnegative CLab seed count")
    bank = torch.load(args.bank, weights_only=True, map_location="cpu")
    names = ["full_task", *bank["categories"]]
    held = [(category, bank["meta"]["seeds"][0] + i if category == 0 else i)
            for i in range(args.episodes_per_category) for category in range(len(names))]
    protocol = [(0, 10_000_000 + i) for i in range(args.clab_seeds)]
    report = {"task": args.task, "checkpoint": str(args.checkpoint), "bank": str(args.bank)}
    if args.control_latency != (0,):
        report["latency_steps"] = list(args.control_latency)
    for multiplier in ((1, 2) if protocol else (1,)):
        worlds = min(args.num_envs, max(len(held) if multiplier == 1 else 0, len(protocol)))
        initial = (held if multiplier == 1 else protocol)[:worlds]
        categories, seeds = zip(*initial, strict=True)
        cfg = make_train_env_cfg(
            args.task, worlds, args.bank, play=True, latency_steps=args.control_latency,
            forced_category=categories + categories[-1:] * (worlds - len(initial)), episode_seeds=seeds,
        )
        cfg.episode_length_s *= multiplier
        env = ManagerBasedRlEnv(cfg, device=args.device)
        try:
            configure_cuda_graph(env, args.cuda_graph_mode)
            actor = load_policy(env, args.checkpoint, task_name=args.task)
            if multiplier == 1:
                results = _rollout(env, actor, held)
                report["held_out"] = {names[k]: results[k] for k in range(len(names))}
            if protocol:
                report[f"clab_seeds_{multiplier}x"] = _rollout(env, actor, protocol)[0]
        finally:
            env.close()
    encoded = json.dumps(report, indent=2)
    print(encoded, flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n")
    return report
