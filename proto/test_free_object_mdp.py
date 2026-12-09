"""Validate the banana and shelf world models on native KUKA trajectories.

Use CLab-kuka's Python from proto/ with the upstream assets and CUDA available.
`python -m pytest --rootdir=. -s -q test_free_object_mdp.py` runs the mixed
traces, expert audits and 16-step gradients. Pytest's temporary directory holds
per-batch real POSTs and native flags, mixed transitions, and a disagreement CSV.
Use a fresh `--basetemp=../runs/<name>` to keep these files. For the 4,096-row
timings use a fresh TORCHINDUCTOR_CACHE_DIR under runs/ and execute
`TRITON_DEFAULT_FP_FUSION=0 python test_free_object_mdp.py bench banana`
(or shelf_place). The benchmark writes compiled kernels to that cache. To
re-evaluate saved expert batches and replace their disagreements.csv, run
`python test_free_object_mdp.py audit <directory>`. Units are SI in iiwa_link_0.
"""

import argparse
import csv
import importlib
from collections import Counter
from pathlib import Path

import pytest
import torch
from clab.control.actions import arm_term
from clab.env.make import reset_episodes, success_steps
from clab.eval.graph_step import GraphStep
from mjlab.envs import ManagerBasedRlEnv
from test_kuka_mdp import (
    _check_imagined_gradients,
    _check_mixed,
    _expert_action,
    _mixed_trace,
    _relative_env_cfg,
    _rollout_inputs,
    benchmark_imagination,
)
from test_task_geometry import ENTITIES, native_shelf, native_simple

from clab.tasks import load_task

TASKS = ("shelf_place", "banana")


def _mdp(name):
    from capture import _mdp_class, context_fields_for
    from clab.cell.robot import robot_spec
    from kinematics import GripperKinematics

    gripper = GripperKinematics(robot_spec(actuation="torque").compile(), prefix="")
    return _mdp_class(name)(
        gripper,
        context_fields_for(name),
        controller_dtype=torch.float32,
        max_steps=round(load_task(name).horizon_s / 0.05),
    )


@pytest.mark.parametrize("task_name", TASKS)
@torch.inference_mode()
def test_free_object_mixed(task_name, tmp_path):
    from capture import KukaAdapter

    task = load_task(task_name)
    env = ManagerBasedRlEnv(_relative_env_cfg(task), device="cuda:0")
    try:
        adapter = KukaAdapter(env, task_name=task_name)
        readings = []
        trace = _mixed_trace(env, task, adapter, ENTITIES[task_name], readings)
        torch.save(
            tuple(torch.stack(column).cpu() for column in zip(*readings, strict=True)),
            tmp_path / f"{task_name}_direct_actor_inputs.pt",
        )
        torch.save(tuple(x.cpu() for x in trace), tmp_path / f"{task_name}_mixed.pt")
        tf32 = torch.backends.cuda.matmul.allow_tf32
        try:
            for enabled in (False, True):
                torch.backends.cuda.matmul.allow_tf32 = enabled
                print(f"{task_name} MLP TF32={enabled}", flush=True)
                _check_mixed(adapter.mdp, trace)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
    finally:
        env.close()


def _collect_experts(task_name, directory):
    from capture import KukaAdapter

    task = load_task(task_name)
    native_module = importlib.import_module(f"clab.tasks.{task_name}.task")
    env = ManagerBasedRlEnv(_relative_env_cfg(task), device="cuda:0")
    try:
        arm = arm_term(env)
        adapter = KukaAdapter(env, task_name=task_name)
        # Banana's support sensor uses the last 50 physics substeps. GraphStep
        # forbids history-bearing sensors, so run its native eager step throughout.
        step_env = env.step if task_name == "banana" else GraphStep(env).step
        for first in range(0, 256, env.num_envs):
            seeds = list(range(first, first + env.num_envs))
            reset_episodes(env, seeds)
            expert = task.expert(env)
            _, context = adapter.read()
            active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
            fields = {k: [] for k in ("post", "active", "native", "checks", "speed")}
            obj = env.scene[task.objects[0]].data
            for _step in range(round(task.horizon_s / env.step_dt)):
                step_env(_expert_action(expert, arm))
                post = adapter.post_step()
                native = adapter.native_candidate.clone()
                terms = (
                    native_shelf(env, expert)
                    if task_name == "shelf_place"
                    else native_simple(env, task_name, native_module)
                )
                labels = [key.removeprefix("ref_") for key in terms]
                checks = torch.stack(tuple(terms.values()), -1)
                speeds = torch.stack(
                    (obj.root_link_lin_vel_w.norm(dim=-1), obj.root_link_ang_vel_w.norm(dim=-1)), -1
                )
                for name, value in (
                    ("post", post),
                    ("active", active),
                    ("native", native),
                    ("checks", checks),
                    ("speed", speeds),
                ):
                    fields[name].append(value)
                active = active & (
                    adapter.mdp.state.get(post, "success_count").squeeze(-1) < success_steps()
                )
                if not active.any():
                    break
            batch = {k: torch.stack(v).cpu() for k, v in fields.items()}
            torch.testing.assert_close(batch["checks"].all(-1), batch["native"])
            won = int((~active).sum())
            torch.save(
                dict(
                    task=task_name,
                    seeds=seeds,
                    labels=labels,
                    context=context.cpu(),
                    successes=won,
                    **batch,
                ),
                directory / f"expert_{first:03d}.pt",
            )
            print(
                f"{task_name} seeds {first}..{seeds[-1]}: {won}/64 native success, "
                f"{_step + 1} policy steps; saved native conditions and endpoints",
                flush=True,
            )
    finally:
        env.close()


def _audit(directory, device="cuda"):
    batches = sorted(directory.glob("expert_*.pt"))
    assert len(batches) == 4
    rows, totals = [], Counter()
    task = torch.load(batches[0], weights_only=True)["task"]
    mdp = _mdp(task)
    for path in batches:
        batch = torch.load(path, weights_only=True)
        post = batch["post"]
        _, worlds, _ = post.shape
        labels = batch["labels"]
        n = post.shape[0] * worlds
        flat = post.flatten(0, 1)
        ctx = batch["context"].to(device)
        predictions, margins = [], []
        for start in range(0, n, 256):
            s = flat[start : start + 256].to(device)
            c = ctx[torch.arange(start, start + len(s), device=device) % worlds]
            predictions.append((mdp._candidate(s, c) > 0.5).cpu())
            m = mdp.candidate_margins(s, c)
            margins.append(torch.stack([m[key] for key in labels], -1).cpu())
        surrogate = torch.cat(predictions).reshape_as(batch["native"])
        margin = torch.cat(margins).reshape(*post.shape[:2], -1)
        strict = (
            {"xy", "above", "below", "released"} if task == "banana" else {"x", "y", "released"}
        )
        surrogate_checks = torch.stack(
            [
                (margin[..., i] > 0 if key in strict else margin[..., i] >= 0)
                for i, key in enumerate(labels)
            ],
            -1,
        )
        torch.testing.assert_close(surrogate_checks.all(-1), surrogate)
        native, active = batch["native"], batch["active"]
        for label, mask in (
            ("neither", ~surrogate & ~native),
            ("surrogate_only", surrogate & ~native),
            ("native_only", ~surrogate & native),
            ("both", surrogate & native),
        ):
            totals[label] += int((active & mask).sum())
        totals["native_successes"] += batch["successes"]
        for step, world in (active & (native != surrogate)).nonzero().tolist():
            native_flags, imagined_flags = (
                batch["checks"][step, world],
                surrogate_checks[step, world],
            )
            direction = "native_only" if native[step, world] else "surrogate_only"
            failed = imagined_flags if direction == "native_only" else native_flags
            combination = "+".join(
                key for key, flag in zip(labels, failed.tolist(), strict=True) if not flag
            )
            rows.append(
                (
                    batch["seeds"][world],
                    step + 1,
                    direction,
                    combination,
                    *batch["speed"][step, world].tolist(),
                    *native_flags.int().tolist(),
                    *imagined_flags.int().tolist(),
                    *margin[step, world].tolist(),
                )
            )
    assert sum(totals[k] for k in ("native_only", "surrogate_only")) == len(rows)
    with (directory / "disagreements.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            (
                "episode_seed",
                "policy_step",
                "direction",
                "failed_conditions",
                "linear_speed_m_s",
                "angular_speed_rad_s",
                *(f"native_{k}" for k in labels),
                *(f"surrogate_{k}" for k in labels),
                *(f"margin_{k}" for k in labels),
            )
        )
        writer.writerows(rows)
    print(f"{task}: {dict(totals)}", flush=True)
    for direction in ("native_only", "surrogate_only"):
        combos = Counter(row[3] for row in rows if row[2] == direction)
        marginals = {
            k: sum(v for combo, v in combos.items() if k in combo.split("+")) for k in labels
        }
        print(f"{direction} exclusive {dict(combos)}, inclusive {marginals}", flush=True)
    print(
        f"Native and surrogate component mismatches vs their conjunctions: 0; audit {directory}",
        flush=True,
    )


@pytest.mark.parametrize("task_name", TASKS)
@torch.inference_mode()
def test_free_object_expert_candidates(task_name, tmp_path):
    _collect_experts(task_name, tmp_path)
    _audit(tmp_path)


@pytest.mark.parametrize("task_name", TASKS)
@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_free_object_gradients(task_name, device):
    _check_imagined_gradients(_rollout_inputs(4, device, _mdp(task_name)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("bench").add_argument("task", choices=TASKS)
    commands.add_parser("audit").add_argument("directory", type=Path)
    args = parser.parse_args()
    with torch.inference_mode():
        if args.command == "audit":
            _audit(args.directory)
        else:
            torch.cuda.reset_peak_memory_stats()
            benchmark_imagination(_mdp(args.task))
            print(f"Peak PyTorch allocation: {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB")
