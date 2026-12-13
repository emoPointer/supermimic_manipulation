"""Collect KUKA expert states from 20 Hz trajectories and save a validated reset bank.

    clab resets collect --task box_in_bin --per-category 4000 --out banks/box_in_bin/train.pt

A completed bank replaces the batch checkpoint at OUT.partial. Use --resume to
continue an interrupted collection. Poses are in iiwa_link_0, in metres and radians.
"""

import itertools
from pathlib import Path

from clab.tasks import TIERS


def add_arguments(parser):
    """Configure the `clab resets collect` subcommand."""
    parser.add_argument(
        "--task", required=True,
        choices=(
            *TIERS["easy"], "square", "mug_hang", "drawer", "tee_place", "gear_mesh", "hook_pull",
            "sweep", "color_sort", "cup_stack", "shape_sorter",
        ),
    )
    parser.add_argument("--per-category", type=int, required=True)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=64, choices=range(1, 513), metavar="1..512")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu-lock", type=Path, help="Override the shared benchmark lock path")
    parser.add_argument("--resume", action="store_true", help="Continue from OUT.partial")
    parser.add_argument(
        "--cuda-graph-mode", choices=("auto", "plain"), default="auto",
        help="plain captures fixed-structure physics graphs for drivers older than CUDA 12.4",
    )


def run(args):
    """Collect or resume a bank and publish its checkpoint at the requested path."""
    import torch

    from clab.rl.collect import collect
    from clab.rl.reset_categories import categories_for

    if args.per_category < 1:
        raise ValueError("--per-category must be positive")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_suffix(args.out.suffix + ".partial")
    initial = torch.load(partial, weights_only=True) if args.resume else None
    first = initial["meta"]["seeds"][-1] + 1 if initial else args.seed_start
    bank = collect(
        args.task,
        categories_for(args.task),
        itertools.count(first),
        args.num_envs,
        args.device,
        per_category=args.per_category,
        checkpoint=partial,
        initial=initial,
        gpu_lock=args.gpu_lock,
        cuda_graph_mode=args.cuda_graph_mode,
    )
    partial.replace(args.out)
    count = sum(len(s["seed"]) for s in bank["states"].values())
    print(f"{args.out}: {count} rows, {count / bank['meta']['wall_s']:.2f} states/s", flush=True)
