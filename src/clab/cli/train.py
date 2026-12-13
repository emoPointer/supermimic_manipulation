"""Train a KUKA SuperMimic actor from a reset bank and write checkpoints under runs/.

    clab train supermimic --task box_in_bin --reset-bank banks/box_in_bin/train.pt

Collection budgets count 20 Hz policy steps. The normal profile collects 10,240
real transitions per iteration, distributed across the requested parallel worlds.
Replay retains up to 1,024,000 transitions in complete parallel-world rows.
Resume restores the saved algorithm, run settings, seed and reset bank. Use
`--seed` or `--reset-bank` to override them, or to supply a custom setting for
a checkpoint saved before these fields were recorded. For example,
`clab train supermimic --resume model.pt --iterations 20 --action-noise-after-model-phase 0`
refills replay and trains for 20 additional iterations.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from clab.cli import add_control_latency


def _parse_widths(text: str) -> tuple[int, ...]:
    widths = tuple(int(part) for part in text.split(",") if part)
    if not widths:
        raise ValueError("Hidden layer widths must be a comma-separated list of positive integers")
    return widths


def add_arguments(parser):
    add_control_latency(parser, default=None)
    parser.add_argument("--task", help="training task (defaults to the saved task on resume)")
    parser.add_argument("--reset-bank", type=Path, help="training bank (defaults to the saved bank on resume)")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--num-envs", type=int,
                        help="parallel worlds (set explicitly for older checkpoints with a custom count)")
    parser.add_argument("--seed", type=int, help="experiment seed (default: saved seed on resume, otherwise 0)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cuda-graph-mode", choices=("auto", "plain", "substeps"), default="substeps")
    parser.add_argument("--smoke", action="store_true", help="train, save, reload and update a tiny model")
    parser.add_argument("--iterations", type=int, help="number of iterations, additional on resume")
    parser.add_argument("--learning-rate-decay-iterations", type=int,
                        help="cosine learning-rate decay horizon in iterations (default: 10000)")
    parser.add_argument("--log-interval", type=int)
    parser.add_argument("--buffer-transitions", type=int,
                        help="replay capacity in transitions, rounded down to complete world batches")
    parser.add_argument("--stagger-resets", action=argparse.BooleanOptionalAction, default=None,
                        help="randomize each world's initial episode step")
    parser.add_argument("--reset-start-fraction", type=float,
                        help="fraction of imagined rollouts sampled from replay episode starts")
    parser.add_argument("--exploration-fraction", type=float,
                        help="fraction of worlds with random gripper flips during collection")
    parser.add_argument("--exploration-steps", type=int, help="collection steps to hold each gripper flip")
    parser.add_argument("--pin-replay", action=argparse.BooleanOptionalAction, default=None,
                        help="retain the world-model warmup replay as a fixed segment")
    parser.add_argument("--wm-hidden", type=_parse_widths,
                        help="comma-separated world-model hidden widths (default: 2048,2048,2048,2048,2048)")
    parser.add_argument("--policy-hidden", type=_parse_widths,
                        help="comma-separated actor hidden widths (default: 2048,1024,512,256)")
    parser.add_argument("--wm-batch-size", type=int, help="windows per world-model update")
    parser.add_argument("--policy-batch-size", type=int, help="imagined trajectories per actor update")
    parser.add_argument(
        "--policy-microbatch-size", type=int, default=None,
        help="trajectories per imagination backward pass (must divide --policy-batch-size)",
    )
    parser.add_argument("--policy-learning-rate", type=float, help="initial actor and critic learning rate")
    parser.add_argument("--critic-huber-delta", type=float,
                        help="critic error threshold for linear tails (default: 5, 0 for MSE)")
    parser.add_argument("--critic-warmup-iterations", type=int, help="critic-only iterations after model warmup")
    parser.add_argument("--world-model-only-iterations", type=int)
    parser.add_argument("--world-model-epochs", type=float,
                        help="world-model passes per newly collected training transition (default: 4.0)")
    parser.add_argument("--transitions-per-iter", type=int,
                        help="real transitions collected per iteration (default: 10240)")
    parser.add_argument("--policy-updates-per-iter", type=int,
                        help="policy+critic updates per joint iteration (default: 1)")
    parser.add_argument("--async-overlap", choices=("none", "wm", "full"),
                        help="single-GPU CUDA stream overlap between collection and learning (default: none)")
    parser.add_argument("--trim-phase-memory", action="store_true",
                        help="release idle simulator and learning workspaces between phases")
    parser.add_argument("--no-compile", action="store_true", help="run model and policy updates eagerly")
    parser.add_argument("--resume", type=Path, help="restore a checkpoint and refill replay")
    parser.add_argument("--optimizer", choices=("muon", "adam", "hybrid"), help="learning optimizer (default: muon)")
    parser.add_argument("--action-noise", type=float, help="collection noise standard deviation (default: 0.1)")
    parser.add_argument("--action-noise-after-model-phase", type=float,
                        help="collection noise after world-model warmup (default: inherit --action-noise)")


def run(args):
    from dataclasses import replace

    from clab.algorithms.supermimic.config import SuperMimicConfig
    from clab.algorithms.supermimic.runner import RunConfig
    from clab.algorithms.supermimic.train import smoke_profile, train, with_replay_budget

    worlds = args.num_envs if args.num_envs is not None else (32 if args.smoke else 1024)
    task = args.task
    seed = args.seed
    bank = args.reset_bank
    latency_steps = args.control_latency
    if args.resume:
        import torch

        saved = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        algorithm = SuperMimicConfig(**saved["config"])
        run_cfg = RunConfig(**saved["run_config"])
        task = task or saved["task"]
        if args.num_envs is None:
            worlds = saved.get("num_envs", worlds)
        if seed is None:
            seed = saved.get("seed")
        if bank is None and saved.get("reset_bank") is not None:
            bank = Path(saved["reset_bank"])
        if latency_steps is None:
            latency_steps = tuple(saved.get("mdp_contract", {}).get("latency_steps", (0,)))
        replay_worlds = saved.get("num_envs", worlds)
        del saved
    else:
        if task is None:
            raise SystemExit("--task is required for a new training run")
        algorithm = SuperMimicConfig()
        transitions = 10_240 if args.transitions_per_iter is None else args.transitions_per_iter
        run_cfg = RunConfig(updates_per_sim_step=worlds / transitions)
        replay_worlds = 1024
        if args.smoke:
            algorithm, run_cfg = smoke_profile(algorithm, run_cfg)
            replay_worlds = worlds
    algo_overrides = {
        key: getattr(args, key)
        for key in (
            "wm_hidden", "policy_hidden", "wm_batch_size", "policy_batch_size", "optimizer",
            "policy_microbatch_size", "policy_learning_rate", "critic_huber_delta", "reset_start_fraction",
        )
        if getattr(args, key) is not None
    }
    if algo_overrides:
        algorithm = replace(algorithm, **algo_overrides)
    overrides = {
        key: getattr(args, key)
        for key in (
            "iterations", "learning_rate_decay_iterations", "log_interval",
            "world_model_only_iterations", "world_model_epochs",
            "policy_updates_per_iter", "async_overlap", "critic_warmup_iterations",
            "action_noise", "action_noise_after_model_phase", "stagger_resets",
            "exploration_fraction", "exploration_steps", "pin_replay",
        )
        if getattr(args, key) is not None
    }
    if args.resume and args.transitions_per_iter is not None:
        overrides["updates_per_sim_step"] = worlds / args.transitions_per_iter
    if worlds < 1:
        raise ValueError("--num-envs must be positive")
    run_cfg = with_replay_budget(
        run_cfg, worlds, source_num_envs=replay_worlds, buffer_transitions=args.buffer_transitions
    )
    if args.trim_phase_memory:
        overrides["trim_phase_memory"] = True
    if args.no_compile:
        overrides.update(compile_world_model=False, compile_policy_update=False)
    output = args.output or Path("runs") / f"{task}-{datetime.now():%Y%m%d-%H%M%S-%f}"
    return train(
        task,
        reset_bank=bank or Path("banks") / task / "train.pt",
        output=output,
        algorithm=algorithm,
        run=replace(run_cfg, **overrides),
        num_envs=worlds,
        seed=0 if seed is None else seed,
        latency_steps=latency_steps or (0,),
        device=args.device,
        resume=args.resume,
        cuda_graph_mode=args.cuda_graph_mode,
        smoke=args.smoke,
    )
