"""Collect reset banks from successful, seeded CLab expert trajectories at 20 Hz.

With the project environment installed, run from the checkout root, for example
`clab resets collect --task box_in_bin --seed-start 0 --num-envs 64 --per-category 4000 --out banks/box.pt`.
The output is a torch bank of validated base-frame physical states (SI, wxyz).
The CLI checkpoints each completed batch to OUT.partial and resumes with --resume.
Category zero uses live task resets and has no rows in the file. Current banks
record validation_hold="zero_relative" for a 0.5 s hold. WP-C banks without this
field held the absolute restored TCP target for 0.5 s. When resuming one of those
partials, absolute_hold_rows records the size of the old prefix in each category.
"""

from __future__ import annotations

import itertools
import json
import time
from collections import Counter
from pathlib import Path

import torch

from clab.control.actions import ImpedanceStop, arm_term
from clab.env.make import make_env, reset_episodes, success_steps
from clab.rl.reset_categories import categories_for, hinge_midpoint_trigger
from clab.rl.reset_validation import validate_detailed
from clab.rl.resets import capture_episode_context, snapshot
from clab.simulation import configure_cuda_graph
from clab.tasks import load_task

UPSTREAM_COMMIT = "d3ebeebba22d80ebd3704b771d8871905f7f08ff"
MAX_REQUEUES = 3  # clab.data.collect's seeded policy for stops caused by another world


def wait_for_gpu(lock):
    """Let the exclusive benchmark run between batches. Return wall seconds spent waiting."""
    if lock is None or not lock.exists():
        return 0.0
    started = time.perf_counter()
    print(f"Waiting for benchmark to release {lock}", flush=True)
    while lock.exists():
        time.sleep(30)
    waited = time.perf_counter() - started
    print(f"Benchmark lock released after {waited:.1f} s", flush=True)
    return waited


def _rows(fields, ids):
    return {k: v[ids] for k, v in fields.items()}


def _join(chunks):
    return {k: torch.cat([chunk[k] for chunk in chunks]) for k in chunks[0]} if chunks else {}


class _Captures:
    """Resolve end-of-phase boundaries and per-world elapsed-time midpoints."""

    def __init__(self, env, expert, task_name, categories, seeds):
        self.env = env
        self.names = [p.name for p in expert.phases] + ["finished"]
        self.seeds = torch.tensor(seeds)
        self.source = {}
        self.mid_carry = {}
        self.delayed = {}
        self.hinge_phases = {}
        self.saved = {name: [] for name in categories}
        self.crossed = hinge_midpoint_trigger(env, task_name)
        for name, spec in categories.items():
            if isinstance(spec.phase, tuple):
                self.source[name] = torch.tensor([self.names.index(p) for p in spec.phase])[None]
                continue
            phase = torch.full_like(self.seeds, self.names.index(spec.phase))
            if spec.after_steps:
                self.delayed[name] = spec.after_steps, torch.full_like(self.seeds, -1)
            if spec.midpoint:
                self.mid_carry[name] = (torch.ones_like(self.seeds, dtype=torch.bool), {})
            elif spec.alternate_midpoint:
                odd = self.seeds % 2 == 1
                phase[odd] = self.names.index(spec.alternate_midpoint)
                self.mid_carry[name] = (odd, {})
            if spec.hinge_midpoint:
                self.hinge_phases[name] = torch.zeros_like(self.seeds, dtype=torch.bool)
            self.source[name] = phase

    def read(self, ids, phase, step):
        fields = {k: v.cpu() for k, v in snapshot(self.env, ids.to(self.env.device)).items()}
        return fields | dict(
            world=ids, seed=self.seeds[ids], step=torch.full_like(ids, step), phase=phase[ids]
        )

    def observe(self, previous, current, active, step):
        for name, source in self.source.items():
            if name in self.hinge_phases:
                seen = self.hinge_phases[name]
                # The hinge can slip relative to the wrist. Use measured angle progress.
                take = active & ~seen & (current == source) & self.crossed().cpu()
                ids = take.nonzero().flatten()
                if len(ids):
                    self.saved[name].append(self.read(ids, current, step))
                    seen |= take
                continue

            if source.ndim == 2:
                end = active & ((previous[:, None] <= source) & (current[:, None] > source)).any(1)
            else:
                end = active & (previous <= source) & (current > source)
            if name in self.delayed:
                delay, due = self.delayed[name]
                due[end] = step + delay
                end = active & (due == step)
            if name in self.mid_carry:
                midpoint, history = self.mid_carry[name]
                ids = (active & midpoint & (current == source)).nonzero().flatten()
                if len(ids):
                    fields = self.read(ids, current, step)
                    for i, world in enumerate(ids.tolist()):
                        history.setdefault(world, []).append((fields, i))
                for world in (end & midpoint).nonzero().flatten().tolist():
                    path = history.pop(world)
                    fields, i = path[len(path) // 2]
                    self.saved[name].append(_rows(fields, slice(i, i + 1)))
                end &= ~midpoint

            ids = end.nonzero().flatten()
            if len(ids):
                self.saved[name].append(self.read(ids, current, step))

    def successful(self, won):
        result = {}
        for name, chunks in self.saved.items():
            if chunks:
                rows = _join(chunks)
                worlds = rows.pop("world")
                mask = won[worlds]
                if self.source[name].ndim == 2:
                    latest = torch.full_like(self.seeds, -1)
                    latest.scatter_reduce_(0, worlds, rows["step"], "amax")
                    mask &= rows["step"] == latest[worlds]
                result[name] = _rows(rows, mask)
        return result


def _episode_batch(env, task, categories, seeds):
    t0 = time.perf_counter()
    padded = reset_episodes(env, seeds)
    capture_episode_context(env)
    expert = task.expert(env)
    expert.vary(1.0, padded)
    expert.reset()
    print(f"{task.name} seeded reset and plan: {time.perf_counter() - t0:.1f} s", flush=True)
    capture_type = _Captures
    if task.name == "sweep":
        from clab.rl.tasks.sweep.bridges import SweepCaptures

        capture_type = SweepCaptures
    elif task.name == "color_sort":
        from clab.rl.tasks.color_sort.bridges import ColorSortCaptures

        capture_type = ColorSortCaptures
    captures = capture_type(env, expert, task.name, categories, padded)
    active = torch.arange(env.num_envs) < len(seeds)
    won = torch.zeros_like(active)
    streak = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    last_action = None
    previous = expert.index.cpu().clone()
    outcomes = Counter()
    retry = []
    for step in range(round(task.horizon_s / env.step_dt)):
        action = expert.act()
        current = expert.index.cpu().clone()
        captures.observe(previous, current, active, step)
        previous = current
        if last_action is not None:
            action = torch.where(active.to(env.device)[:, None], action, last_action)
        last_action = action
        try:
            env.step(action)
        except ImpedanceStop:
            stopped = arm_term(env).stopped().cpu()
            outcomes["stopped"] += int((active & stopped).sum())
            retry = [seeds[i] for i in (active & ~stopped).nonzero().flatten().tolist()]
            break
        physical = task.success(env)  # exactly one check per completed policy step
        streak = torch.where(physical, streak + 1, 0)
        failed = active & expert.failed.cpu()
        newly_won = active & ~failed & (streak >= success_steps()).cpu()
        won |= newly_won
        outcomes["failed"] += int(failed.sum())
        active &= ~(newly_won | failed)
        if (step + 1) % 100 == 0:
            print(
                f"{task.name} step {step + 1}, {int(active.sum())} active, {int(won.sum())} successful",
                flush=True,
            )
        if not active.any():
            break
    else:
        outcomes["timeout"] += int(active.sum())
    outcomes["success"] += int(won.sum())
    rows = captures.successful(won)
    if task.name == "sweep" and "last_push" in rows:
        captures.select_last_push(rows["last_push"])
    return rows, outcomes, retry, captures.names


def _save(bank, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(bank, temporary)
    temporary.replace(path)


@torch.no_grad()
def collect(
    task_name,
    categories,
    seeds,
    num_envs,
    device,
    *,
    per_category=None,
    checkpoint=None,
    initial=None,
    gpu_lock=None,
    cuda_graph_mode="auto",
):
    """Collect all eligible states from an iterable of distinct episode seeds, or stop at a quota."""
    if initial is not None:
        if initial["task"] != task_name or list(initial["categories"]) != list(categories):
            raise ValueError("The requested task and categories differ from the checkpoint")
        if per_category is not None:
            counts = [len(s.get("seed", ())) for s in initial["states"].values()]
            if max(counts) > per_category:
                raise ValueError("The checkpoint contains more rows than the requested quota")
            if min(counts) == per_category:
                return initial  # The final batch was saved just before the worker stopped.
    task = load_task(task_name)
    definitions = categories_for(task_name)
    selected = {k: definitions[k] for k in categories}
    started = time.perf_counter()
    lock = None
    if torch.device(device).type == "cuda":
        lock = Path("runs/gpu_exclusive.lock") if gpu_lock is None else Path(gpu_lock)
    waited = wait_for_gpu(lock)
    env = make_env(task, num_envs=num_envs, controller="imp", device=device)
    env.cfg.auto_reset = False
    if cuda_graph_mode != "auto":
        configure_cuda_graph(env, cuda_graph_mode)
    try:
        bank = initial or dict(
            task=task_name,
            categories=list(selected),
            states={k: {} for k in selected},
            meta=dict(
                upstream_commit=UPSTREAM_COMMIT,
                seeds=[],
                controller="imp",
                physics_dt=env.physics_dt,
                policy_dt=env.step_dt,
                validation_hold="zero_relative",
                expert_outcomes={},
                acceptance={k: dict(tested=0, passed=0) for k in selected},
                wall_s=0.0,
                requeues={},
                pending=[],
            ),
        )
        meta = bank["meta"]
        if "validation_hold" not in meta:
            meta["absolute_hold_rows"] = {k: len(fields.get("seed", ())) for k, fields in bank["states"].items()}
            meta["validation_hold"] = "zero_relative"
        previous_seconds = meta["wall_s"]
        waited += meta.get("gpu_exclusive_wait_s", 0.0)
        states = bank["states"]
        pending = meta["pending"]
        outcomes = Counter(meta["expert_outcomes"])
        requeues = Counter(meta["requeues"])
        seeds = iter(seeds)
        while True:
            counts = {k: len(s.get("seed", ())) for k, s in states.items()}
            if per_category is not None and min(counts.values()) >= per_category:
                break
            # Run interrupted peers together before adding fresh seeds to their batch.
            if pending:
                batch = pending[:num_envs]
                del pending[: len(batch)]
            else:
                batch = list(itertools.islice(seeds, num_envs))
                meta["seeds"].extend(batch)
            if not batch:
                break
            waited += wait_for_gpu(lock)
            print(
                f"{task_name} expert batch {batch[0]}..{batch[-1]} ({len(batch)} worlds)",
                flush=True,
            )
            rows, summary, interrupted, phases = _episode_batch(
                env, task, selected, batch
            )
            outcomes.update(summary)
            for seed in interrupted:
                if requeues[seed] == MAX_REQUEUES:
                    outcomes["collateral_exhausted"] += 1
                else:
                    requeues[seed] += 1
                    pending.append(seed)
            for name, fields in rows.items():
                if not len(fields["seed"]) or (
                    per_category is not None and counts[name] == per_category
                ):
                    continue
                detail = validate_detailed(env, fields, selected[name])
                good = detail["accepted"].cpu()
                stats = meta["acceptance"][name]
                for key in ("stopped", "penetrated", "condition_failed"):
                    stats[key] = stats.get(key, 0) + int(detail[key].sum())
                stats["tested"] += len(good)
                stats["passed"] += int(good.sum())
                take = good.nonzero().flatten()
                # Phase transitions arrive in speed order. Fill the quota in seed order.
                take = take[fields["seed"][take].argsort()]
                if per_category is not None:
                    take = take[: per_category - counts[name]]
                chunks = [states[name]] if states[name] else []
                states[name] = _join(chunks + [_rows(fields, take)])
                counts[name] += len(take)
            meta.update(
                expert_outcomes=dict(outcomes),
                requeues=dict(requeues),
                phase_names=phases,
                gpu_exclusive_wait_s=waited,
                wall_s=previous_seconds + time.perf_counter() - started,
            )
            if checkpoint:
                _save(bank, checkpoint)
            print(
                json.dumps(
                    dict(
                        counts=counts,
                        outcomes=dict(outcomes),
                        acceptance=meta["acceptance"],
                        wall_s=round(meta["wall_s"], 2),
                    )
                ),
                flush=True,
            )
        return bank
    finally:
        env.close()
