"""Run KUKA experts, collect reset banks, train SuperMimic, evaluate and export actors.

    clab tasks
    clab expert box_in_bin --seeds 0 63 --num-envs 16

The seed interval is inclusive. Signed workspace margins are in metres in iiwa_link_0,
sampled at reset and after each completed policy step. Output goes to the terminal.
"""

from __future__ import annotations

import argparse
from itertools import batched

from clab.tasks import TASKS, TIERS, load_task


def add_control_latency(parser, *, default):
    """Register per-episode choices in units of one 50 ms policy step."""
    def parse(value):
        choices = [part.strip() for part in value.split(",")]
        if any(part not in ("0", "1") for part in choices):
            raise argparse.ArgumentTypeError("expected comma-separated steps drawn from 0 and 1")
        return tuple(map(int, choices))

    parser.add_argument("--control-latency", type=parse, default=default, metavar="STEPS",
                        help="latency choices per episode in 50 ms steps, e.g. 0,1 (default: off for new runs)")


def _report_batch(task, env, clearance, seeds):
    import torch

    from clab.cell.control import POLICY_DT
    from clab.control.actions import ImpedanceStop, arm_term
    from clab.env.make import reset_episodes, success_steps

    padded = reset_episodes(env, seeds)
    expert = task.expert(env)
    expert.vary(0.0, padded)
    expert.reset()
    arm = arm_term(env)

    def margins():
        q, _ = arm.joint_state()
        tcp, _ = arm.tcp_pose()
        return torch.stack(clearance.margins(arm.controller.arm.frames(q), tcp), dim=-1)

    minimum = margins()
    streak = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    success = torch.zeros_like(streak, dtype=torch.bool)
    for step in range(round(task.horizon_s / POLICY_DT)):
        try:
            env.step(expert.act())
        except ImpedanceStop as stop:
            print(f"Batch stopped at policy step {step + 1}: {stop}")
            break
        streak = torch.where(task.success(env), streak + 1, 0)
        success |= streak >= success_steps()
        minimum = torch.minimum(minimum, margins())

    for seed, ok, (tcp, body, finger) in zip(
        seeds, success[:len(seeds)].tolist(), minimum[:len(seeds)].tolist(), strict=True
    ):
        print(f"seed={seed} success={int(ok)} min_tcp_m={tcp:.6f} "
              f"min_body_floor_m={body:.6f} min_finger_floor_m={finger:.6f}")


def main(argv: list[str] | None = None) -> None:
    """Dispatch a command in the simulated KUKA cell."""
    parser = argparse.ArgumentParser(prog="clab")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tasks", help="list tasks by tier, horizon and instruction")
    run = commands.add_parser("expert", help="run the deterministic expert with impedance control")
    run.add_argument("task", choices=TASKS)
    run.add_argument("--seeds", type=int, nargs=2, default=(0, 0), metavar=("FIRST", "LAST"),
                     help="inclusive episode-seed interval (default: seed 0)")
    run.add_argument("--num-envs", type=int, default=16, help="maximum parallel worlds")
    run.add_argument("--device", default="cuda:0")
    from clab.cli import evaluate, export, resets, train

    for group, command, module in (
        ("train", "supermimic", train),
        ("eval", "policy", evaluate),
        ("export", "policy", export),
        ("resets", "collect", resets),
    ):
        sub = commands.add_parser(group).add_subparsers(required=True)
        action = sub.add_parser(command)
        module.add_arguments(action)
        action.set_defaults(handler=module.run)
    args = parser.parse_args(argv)
    if hasattr(args, "handler"):
        args.handler(args)
        return
    if args.command == "tasks":
        for tier, names in TIERS.items():
            print(f"{tier}:")
            for name in names:
                task = load_task(name)
                print(f"  {name:<13} {task.horizon_s:5.1f} s  {task.instruction}")
        return

    first, last = args.seeds
    if first > last or args.num_envs < 1:
        run.error("FIRST must be <= LAST and --num-envs must be positive")

    from clab.cell.workspace import ArmClearance
    from clab.env.make import make_env

    task = load_task(args.task)
    num_envs = min(args.num_envs, last - first + 1)
    env = make_env(task, num_envs=num_envs, device=args.device, controller="imp")
    try:
        clearance = ArmClearance(env.device)
        for batch in batched(range(first, last + 1), num_envs):
            _report_batch(task, env, clearance, list(batch))
    finally:
        env.close()
