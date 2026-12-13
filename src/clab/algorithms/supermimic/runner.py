"""Task-independent real collection / world-model / imagined BPTT workflow.

The task adapter captures native POST states before autoreset. Real task rewards,
controller execution and observation history are never replaced by predictions.
Checkpoints exclude simulator/replay state: resume always refills replay first.
Use `runner.run()` with a `RunConfig` to select the collection schedule.
Timings are seconds; replay retains the adapter's SI coordinates in iiwa_link_0.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from clab.cuda_graphs import trim_idle_graph_memory
from clab.logging.metrics import MetricsLogger
from clab.simulation import CONTACT_MATCH_OVERFLOW

from .agent import SuperMimicAgent
from .buffer import ReplayBuffer
from .config import SuperMimicConfig
from .networks import ACTOR_INPUT_NORMALIZATION
from .timing import CompileTiming, DiagnosticTiming


@dataclass(frozen=True, kw_only=True)
class RunConfig:
    iterations: int = 10_000
    buffer_steps: int = 1_000
    warmup_steps: int = 64
    world_model_batches: int = 30
    world_model_only_iterations: int = 1_000
    critic_warmup_iterations: int = 0
    updates_per_sim_step: float = 0.4
    learning_rate_decay_iterations: int = 10_000
    save_interval: int = 1_000
    log_interval: int = 50
    action_noise: float = 0.1
    action_noise_after_model_phase: float | None = None
    compile_world_model: bool = True
    compile_policy_update: bool = True
    stagger_resets: bool = False
    # At the first policy-update iteration keep the replay as a fixed segment
    # (WM-only data from the unchanged initial policy) and continue collection
    # in a new ring of streaming_buffer_steps; sampling is uniform over both.
    pin_replay: bool = False
    streaming_buffer_steps: int = 1_000
    # "batches": world_model_batches updates per iteration. "epochs": updates
    # such that sampled windows ~= world_model_epochs x newly collected
    # training-world transitions, i.e. expected window-start passes per
    # transition over its replay lifetime in steady state.
    world_model_schedule: str = "epochs"
    world_model_epochs: float = 4.0
    # Held-out worlds (the last fraction of indices) never enter WM fitting;
    # their data flows through the replay and is evaluated at log iterations.
    validation_fraction: float = 0.05
    validation_batches: int = 1
    validation_recent_steps: int = 100
    # Exploration worlds (the first fraction of indices, disjoint from held-out
    # validation worlds) follow the policy, but at random times flip its binary
    # gripper decision and hold the flipped command for exploration_steps steps.
    exploration_fraction: float = 0.0
    exploration_start_probability: float = 0.05
    exploration_steps: int = 10
    # Actor/critic update every policy_update_interval iterations after WM-only.
    policy_update_interval: int = 1
    policy_updates_per_iter: int = 1
    # "wm" shares the current actor; "full" collects with the previous iteration's actor.
    async_overlap: str = "none"
    # Real-transition diagnostics (native observation reconstruction, surrogate
    # versus native reward and success predicates) run every diagnostic_interval
    # vector steps; the host reads accumulated results at the collection boundary.
    diagnostic_interval: int = 50
    trim_phase_memory: bool = False

    def validate(self, algorithm: SuperMimicConfig) -> None:
        for name in ("compile_world_model", "compile_policy_update", "pin_replay", "stagger_resets"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be an explicit boolean")
        streaming = self.streaming_buffer_steps
        if type(streaming) is not int or streaming < algorithm.wm_window:
            raise ValueError("streaming_buffer_steps must be an integer of at least wm_window")
        if self.world_model_schedule not in ("batches", "epochs"):
            raise ValueError("world_model_schedule must be 'batches' or 'epochs'")
        for name in ("world_model_epochs", "validation_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a real number")
        if not math.isfinite(self.world_model_epochs) or self.world_model_epochs <= 0:
            raise ValueError("world_model_epochs must be finite and positive")
        if not math.isfinite(self.validation_fraction) or not 0 <= self.validation_fraction < 1:
            raise ValueError("validation_fraction must be in [0, 1)")
        if type(self.validation_batches) is not int or self.validation_batches < 1:
            raise ValueError("validation_batches must be a positive integer")
        recent = self.validation_recent_steps
        if type(recent) is not int or recent < algorithm.wm_window:
            raise ValueError("validation_recent_steps must be an integer of at least wm_window")
        for name in ("exploration_fraction", "exploration_start_probability"):
            value = getattr(self, name)
            real = isinstance(value, (int, float)) and not isinstance(value, bool)
            if not real or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite real number")
        if not 0 <= self.exploration_fraction < 1:
            raise ValueError("exploration_fraction must be in [0, 1)")
        if self.exploration_fraction + self.validation_fraction >= 1:
            raise ValueError("Exploration and validation worlds must leave policy training worlds")
        if not 0 < self.exploration_start_probability <= 1:
            raise ValueError("exploration_start_probability must be in (0, 1]")
        if type(self.critic_warmup_iterations) is not int or self.critic_warmup_iterations < 0:
            raise ValueError("critic_warmup_iterations must be a nonnegative integer")
        if self.async_overlap not in ("none", "wm", "full"):
            raise ValueError("async_overlap must be 'none', 'wm' or 'full'")
        for name in ("exploration_steps", "policy_update_interval", "policy_updates_per_iter"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in (
            "iterations",
            "buffer_steps",
            "warmup_steps",
            "world_model_batches",
            "learning_rate_decay_iterations",
            "save_interval",
            "log_interval",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            type(self.world_model_only_iterations) is not int
            or self.world_model_only_iterations < 0
        ):
            raise ValueError("world_model_only_iterations must be a nonnegative integer")
        if (
            isinstance(self.updates_per_sim_step, bool)
            or not math.isfinite(self.updates_per_sim_step)
            or self.updates_per_sim_step <= 0
        ):
            raise ValueError("updates_per_sim_step must be finite and positive")
        if not self.buffer_steps >= self.warmup_steps >= algorithm.wm_window:
            raise ValueError("Require buffer_steps >= warmup_steps >= wm_window")
        if not math.isfinite(self.action_noise) or self.action_noise < 0:
            raise ValueError("action_noise must be finite and nonnegative")
        noise = self.action_noise_after_model_phase
        if noise is not None and (not math.isfinite(noise) or noise < 0):
            raise ValueError("action_noise_after_model_phase must be finite and nonnegative")
        if type(self.diagnostic_interval) is not int or self.diagnostic_interval < 1:
            raise ValueError("diagnostic_interval must be a positive integer")


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensors(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _tensors(item)


def finite_tensors(value) -> bool:
    """All tensors in a nested value are finite; one synchronization per device."""
    flags = {}
    for tensor in _tensors(value):
        flags.setdefault(tensor.device, []).append(torch.isfinite(tensor).all())
    return all(bool(torch.stack(values).all()) for values in flags.values())


class _IterationTimer:
    """Per-stream phase spans and a fork-to-join iteration span, in seconds."""

    def __init__(self, device, enabled):
        self.device, self.enabled = device, enabled
        self.spans = []

    def mark(self):
        if not self.enabled:
            return None
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            return stream.record_event(torch.cuda.Event(enable_timing=True))
        return time.perf_counter()

    def finish(self, phase, start):
        end = self.mark()
        if self.enabled:
            self.spans.append((phase, start, end))
        return end

    def seconds(self):
        result = {}
        if self.enabled and self.device.type == "cuda":
            self.spans[-1][2].synchronize()  # Last event follows the stream join.
        for phase, start, end in self.spans:
            elapsed = start.elapsed_time(end) * 0.001 if self.device.type == "cuda" else end - start
            result[phase] = result.get(phase, 0.0) + elapsed
        return result


class SuperMimicRunner:
    def __init__(self, *, env, adapter, config, run_config, output, task, logger="tensorboard"):
        run_config.validate(config)
        if not env.cfg.auto_reset:
            raise ValueError("SuperMimic collection requires native autoreset")
        self.env, self.adapter, self.mdp = env, adapter, adapter.mdp
        self.reward_matches_native = getattr(self.mdp, "reward_matches_native", True)
        if type(self.reward_matches_native) is not bool:
            raise ValueError("MDP reward_matches_native must be an explicit boolean")
        self.config, self.run_config = config, run_config
        self.training_worlds = env.num_envs - round(run_config.validation_fraction * env.num_envs)
        self.output, self.task = Path(output), task
        self.device = torch.device(env.device)
        self.agent = SuperMimicAgent(self.mdp, config, self.device)
        self._learn_stream = (
            torch.cuda.Stream(device=self.device)
            if run_config.async_overlap != "none" and self.device.type == "cuda" else None
        )
        self._collection_policy = (
            deepcopy(self.agent.policy) if run_config.async_overlap == "full" else None
        )
        if run_config.compile_world_model:
            self.agent.enable_world_model_compile()
        self.buffer = ReplayBuffer(
            run_config.buffer_steps,
            env.num_envs,
            self.mdp.state_dim,
            self.mdp.action_dim,
            self.mdp.context_dim,
            self.mdp.obs_dim,
            self.device,
        )
        self.logger = MetricsLogger(self.output / "tensorboard", logger)
        self.observations, _ = env.reset()
        if run_config.stagger_resets and env.max_episode_length > 1:
            # Spread the first timeouts so new episode starts enter replay at different steps.
            env.episode_length_buf.copy_(torch.randint(
                0, env.max_episode_length, env.episode_length_buf.shape,
                dtype=env.episode_length_buf.dtype, device=env.episode_length_buf.device,
            ))
        self.iteration = self.sim_steps = self.real_transitions = 0
        self.collection_fraction = 0.0
        self.episode_records: list[torch.Tensor] = []
        self.phase_seconds: dict[str, float] = {}
        self.compiler = CompileTiming()
        self.first_learning_seconds: dict[str, float] = {}
        self.logging_seconds = 0.0
        self.collection_diagnostic_seconds = 0.0
        self.timed_iterations = 0
        self.max_reward_error = 0.0
        self.reward_comparison_count = 0
        self.surrogate_native_reward_abs_sum = 0.0
        self.surrogate_native_reward_max_abs_gap = 0.0
        self.surrogate_native_done_mismatch_count = 0
        # Optional task hook: per-step success predicates, independent of counters.
        self.candidate_counts = {"surrogate": 0, "native": 0, "surrogate_only": 0, "native_only": 0}
        self.max_observation_error = 0.0
        self.episode_group_counts = {"policy": [0, 0], "exploration": [0, 0]}
        self.terminal_transitions = self.diverged_transitions = 0
        self.contact_match_overflow_world_steps = 0
        self.physics_overflow_world_steps = 0

    def _diagnostic_row(self, state, context, action, post, reward, terminated, valid, observation_errors):
        """Reduce native/model comparisons on-device, excluding invalid transitions."""
        predicted, done, candidate = self.mdp.reward_and_candidate(state, action, post, context)
        if predicted.shape != reward.shape or done.shape != terminated.shape:
            raise RuntimeError("Model reward/done shape differs from its native counterpart")
        bad = ~torch.isfinite(predicted) | ~torch.isfinite(done) | (done < 0) | (done > 1)
        gap = torch.where(valid, (predicted - reward).abs(), 0.0)
        mismatch = valid & (done.bool() != terminated)
        if self.reward_matches_native:
            bad |= mismatch | ~torch.isclose(predicted, reward, atol=2e-5, rtol=2e-5)
        totals = [valid.sum(), gap.sum(dtype=torch.float64), mismatch.sum()]
        if hasattr(self.adapter, "candidate_comparison"):
            surrogate, native = self.adapter.candidate_comparison(post, context, surrogate=candidate)
            totals.extend((flags & valid).sum() for flags in (
                surrogate, native, surrogate & ~native, native & ~surrogate,
            ))
        maxima = (*observation_errors, gap.amax(), ((bad & valid).any() | ~torch.isfinite(gap).all()))
        return torch.stack(totals), torch.stack(maxima)

    def _finish_diagnostics(self, values):
        count, gap, mismatches, *candidates = values[:-4]
        observation, noise, gap_max, bad = values[-4:]
        if not observation <= 1e-5 or not noise <= 1e-5:
            raise RuntimeError(f"Actor frame max error {observation:.9g}, excess observation noise {noise:.9g}")
        if bad:
            raise RuntimeError("Invalid model reward/done or native contract mismatch during collection")
        self.max_observation_error = max(self.max_observation_error, observation)
        self.reward_comparison_count += int(count)
        self.surrogate_native_reward_abs_sum += gap
        self.surrogate_native_reward_max_abs_gap = max(self.surrogate_native_reward_max_abs_gap, gap_max)
        self.surrogate_native_done_mismatch_count += int(mismatches)
        if candidates:
            for key, value in zip(self.candidate_counts, candidates, strict=True):
                self.candidate_counts[key] += int(value)
        if self.reward_matches_native:
            self.max_reward_error = max(self.max_reward_error, gap_max)

    def reward_comparison_metrics(self) -> dict[str, float | int]:
        """Real-transition diagnostics since startup, including replay warmup."""
        count = self.reward_comparison_count
        metrics = {
            "surrogate_native_reward_mean_abs_gap": (
                self.surrogate_native_reward_abs_sum / count if count else 0.0
            ),
            "surrogate_native_reward_max_abs_gap": self.surrogate_native_reward_max_abs_gap,
            "surrogate_native_done_mismatch_rate": (
                self.surrogate_native_done_mismatch_count / count if count else 0.0
            ),
            "surrogate_native_comparison_count": count,
        }
        if hasattr(self.adapter, "candidate_comparison"):
            for key, value in self.candidate_counts.items():
                metrics[f"candidate_{key}_rate"] = value / count if count else 0.0
            disagreements = self.candidate_counts["surrogate_only"] + self.candidate_counts["native_only"]
            metrics["candidate_agreement_rate"] = (count - disagreements) / count if count else 0.0
        if self.reward_matches_native:
            metrics["native_reward_max_error"] = self.max_reward_error
        return metrics

    @torch.no_grad()
    def collect(
        self, steps: int, *, warmup: bool = False, defer_wm_norm: bool = False,
        defer_obs_norm: bool = False, policy=None,
    ) -> Callable[[], None] | None:
        """Collect real steps. In deferred mode call the returned closure after the learner joins."""
        def report_warmup(completed: int) -> None:
            metrics = {
                "Warmup/vector_steps_completed": completed,
                "Warmup/vector_steps_target": steps,
                "Warmup/sim_steps": self.sim_steps,
                "Warmup/real_transitions": self.real_transitions,
            }
            # Warmup has its own local step axis; do not advance W&B's shared
            # outer-iteration clock or invent optimizer/episode measurements.
            if self.logger.writer is not None:
                for name, value in metrics.items():
                    self.logger.writer.add_scalar(name, value, completed)
                self.logger.writer.flush()
            print(
                f"SuperMimic warmup={completed}/{steps} "
                f"sim_steps={self.sim_steps} real_transitions={self.real_transitions}",
                flush=True,
            )

        if warmup:
            report_warmup(0)
        noise = self.run_config.action_noise
        after = self.run_config.action_noise_after_model_phase
        if self.iteration >= self.run_config.world_model_only_iterations and after is not None:
            noise = after
        if not steps:
            return
        if (defer_wm_norm or defer_obs_norm) and steps > self.buffer.capacity_steps:
            raise ValueError("Deferred collection must fit its normalization rows in the streaming ring")
        if policy is None:
            policy = self.agent.policy
        actor_norm = self.agent.policy.obs_norm
        original_std = actor_norm._std
        start_ptr = self.buffer.ptr
        deferred_rows = []
        timing = DiagnosticTiming(self.device)
        safety, diagnostics = [], []
        norm_ok = torch.ones((), device=self.device, dtype=torch.bool)
        pending = 0
        for index in range(steps):
            state, context = self.adapter.read(self.observations)
            obs = self.observations["actor"]
            diagnose = self.sim_steps % self.run_config.diagnostic_interval == 0
            if diagnose:
                errors = timing.measure(self.adapter.observation_errors, state, context, obs)
            action = policy(obs)
            action = self._explore(action + noise * torch.randn_like(action))
            action_finite = torch.isfinite(action)
            # Keep simulator inputs finite and report bad actions at the collection boundary.
            action = torch.where(action_finite, action, 0.0)
            observations, reward, terminated, truncated, extras = self.env.step(action)
            post = self.adapter.post_step()
            overflow = self.adapter.step_overflow
            physics = torch.bitwise_and(overflow, ~CONTACT_MATCH_OVERFLOW) != 0
            finite = (torch.isfinite(post).all(-1) & torch.isfinite(reward)
                      & ~self.env.termination_manager.get_term("nonfinite"))
            inputs_finite = (torch.isfinite(state).all(-1) & torch.isfinite(context).all(-1)
                             & torch.isfinite(obs).all(-1) & action_finite.all(-1)
                             & torch.isfinite(observations["actor"]).all(-1))
            valid = finite & ~physics & inputs_finite
            # A recoverable physics failure retains its finite PRE state as padding.
            post = torch.where(valid[:, None], post, state)
            reward = torch.where(valid, reward, 0.0)
            safety.append(torch.stack((~inputs_finite, physics, (overflow != 0) & ~physics,
                                       ~finite, terminated, terminated | truncated), -1))
            if diagnose:
                diagnostics.append(timing.measure(
                    self._diagnostic_row, state, context, action, post, reward, terminated, valid, errors,
                ))
            self.buffer.add({
                "s": state, "s1": post, "a": action, "context": context, "obs": obs,
                "reward": reward, "terminated": terminated, "truncated": truncated, "valid": valid,
            }, check_values=False)
            if not defer_obs_norm:
                self.agent.observe_actor_observation(observations["actor"])
            # WM moments do not affect collection. Use bounded, contiguous replay
            # slices, including the final partial slice and wrap at the ring end.
            pending += 1
            if pending == 10 or not self.buffer.ptr or index + 1 == steps:
                end = self.buffer.ptr or self.buffer.capacity_steps
                rows = slice(end - pending, end)
                if defer_wm_norm:
                    deferred_rows.append(rows)
                else:
                    norm_ok &= self._observe_rows(rows)
                pending = 0
            episode_totals = extras.get("log", {}).get("episode_totals")
            if episode_totals is not None:
                self.episode_records.append(episode_totals)
            self.observations = observations
            self.sim_steps += 1
            self.real_transitions += self.env.num_envs
            if warmup and (index + 1 == steps or (index + 1) % 10 == 0):
                report_warmup(index + 1)

        def finish():
            if defer_obs_norm:
                # The next real observation is the following PRE row, including autoresets.
                for offset in range(1, steps):
                    row = (start_ptr + offset) % self.buffer.capacity_steps
                    self.agent.observe_actor_observation(self.buffer.data["obs"][row])
                self.agent.observe_actor_observation(self.observations["actor"])
            # RSL rebinds _std on every update. A captured actor must still see the
            # new moments at the original address on its next learner-stream replay.
            actor_norm._std = original_std.copy_(actor_norm._std)
            for rows in deferred_rows:
                norm_ok.logical_and_(self._observe_rows(rows))
            self._collection_report(safety, diagnostics, norm_ok, timing, warmup)

        if defer_wm_norm or defer_obs_norm:
            return finish
        finish()

    def _observe_rows(self, rows):
        data = self.buffer.data
        return self.agent.observe_transitions(
            *(data[k][rows, :self.training_worlds] for k in ("s", "s1", "a", "context", "valid"))
        )

    def _collection_report(self, safety, diagnostics, norm_ok, timing, warmup):
        flags = torch.stack(safety)
        per_step = flags.sum(1)
        n_explore = round(self.run_config.exploration_fraction * self.env.num_envs)
        explored = flags[:, :n_explore, -2:].sum((0, 1))
        norm_ok &= torch.isfinite(self.agent.policy.obs_norm._std).all()
        report = torch.cat((per_step.sum(0), explored, per_step[:, 1].amax().view(1), norm_ok.long().view(1)))
        if diagnostics:
            totals, maxima = zip(*diagnostics, strict=True)
            report = torch.cat((report, torch.stack(totals).sum(0), torch.stack(maxima).amax(0)))
        values = report.tolist()
        if not warmup:
            self.collection_diagnostic_seconds += timing.seconds()
        bad, physics, contact, diverged, terminated, done = map(int, values[:6])
        exp_term, exp_done, max_overflow, finite_norm = map(int, values[6:10])
        if bad or not finite_norm:
            raise RuntimeError(
                f"Non-finite real action, observation, transition or moments in collection ending at step {self.sim_steps}"
            )
        if max_overflow > max(1, self.env.num_envs // 100):
            raise RuntimeError(
                f"Physics capacity overflow in {max_overflow} worlds in one step; raise the task's nconmax or njmax"
            )
        self.physics_overflow_world_steps += physics
        self.contact_match_overflow_world_steps += contact
        self.diverged_transitions += diverged
        self.terminal_transitions += done
        self.episode_group_counts["exploration"][0] += exp_term
        self.episode_group_counts["exploration"][1] += exp_done
        self.episode_group_counts["policy"][0] += terminated - exp_term
        self.episode_group_counts["policy"][1] += done - exp_done
        if diagnostics:
            self._finish_diagnostics(values[10:])

    def _explore(self, action: torch.Tensor) -> torch.Tensor:
        """Flip the gripper decision in exploration worlds for held random intervals.

        At each start, the opposite of the policy's current binary decision is
        held for exploration_steps vector steps, so a force-limited gripper can
        actually open (or close). Arm axes and all other worlds are unchanged.
        """
        cfg = self.run_config
        if not cfg.exploration_fraction:
            return action
        index = getattr(self.mdp, "gripper_action_index", None)
        if type(index) is not int:
            raise ValueError("Gripper exploration requires the task MDP's gripper_action_index")
        count = round(cfg.exploration_fraction * action.shape[0])
        if not count:
            return action
        if getattr(self, "_exploration_remaining", None) is None:
            self._exploration_remaining = torch.zeros(count, dtype=torch.long, device=action.device)
            self._exploration_target = torch.zeros(count, device=action.device)
        remaining = self._exploration_remaining
        start = (remaining == 0) & (
            torch.rand(count, device=action.device) < cfg.exploration_start_probability
        )
        flipped = torch.where(action[:count, index] >= 0, -1.0, 1.0)
        self._exploration_target = torch.where(start, flipped, self._exploration_target)
        remaining = torch.where(start, cfg.exploration_steps, remaining)
        active = remaining > 0
        action = action.clone()
        action[:count, index] = torch.where(active, self._exploration_target, action[:count, index])
        self._exploration_remaining = remaining - active.long()
        return action

    def _episode_group_metrics(self) -> dict[str, float]:
        """Terminated and completed episodes per exploration/policy group since the last log."""
        result = {}
        for name, (terminal, completed) in self.episode_group_counts.items():
            if completed:
                result[f"Train/{name}_worlds_terminated_episode_rate"] = terminal / completed
                result[f"Train/{name}_worlds_completed_episodes"] = completed
            self.episode_group_counts[name] = [0, 0]
        return result

    def _log_values(self, metrics):
        """Fetch scalar learner metrics and per-category episode totals in one transfer."""
        keys = [key for key, value in metrics.items() if isinstance(value, torch.Tensor)]
        packed = [torch.stack([metrics[key].detach() for key in keys])] if keys else []
        if self.episode_records:
            by_category = torch.stack(self.episode_records).sum(0)
            totals = torch.cat((by_category, by_category.sum(0, keepdim=True)))
            packed.append(totals.reshape(-1))
        if not packed:
            return metrics
        values = torch.cat(packed).cpu()
        metrics.update(zip(keys, values[:len(keys)].tolist(), strict=True))
        if not self.episode_records:
            return metrics
        rows = values[len(keys):].reshape(totals.shape).tolist()
        rates = ("success_rate", "would_stop_rate", "would_stop_guard_rate", "would_stop_contact_rate",
                 "would_stop_infeasible_rate", "mean_return")
        # Count categories on the device at reset. Read their totals only at log time.
        for kind, row in enumerate(rows):
            count, *totals = row
            if count:
                overall = kind == len(rows) - 1
                root = "Episode_Metrics/" if overall else f"Episode_Metrics/type_{kind}_"
                metrics[root + "episodes"] = int(count)
                for metric, total in zip(rates, totals, strict=True):
                    metrics[root + metric] = total / count
                    if overall and metric.startswith("would_stop"):
                        metrics["Train/" + metric] = total / count
        return metrics

    def save(self) -> Path:
        path = self.output / f"model_{self.iteration:06d}.pt"
        if path.exists():
            raise FileExistsError(path)
        numpy_state = np.random.get_state()
        reset = self.env.cfg.events["reset_from_bank"].params
        bank = reset["bank_path"]
        checkpoint = {
            "algorithm": "supermimic",
            "actor_input_normalization": ACTOR_INPUT_NORMALIZATION,
            "task": self.task,
            "num_envs": self.env.num_envs,
            "seed": reset["seed"],
            "reset_bank": str(Path(bank).resolve()) if bank is not None else None,
            "config": asdict(self.config),
            "run_config": asdict(self.run_config),
            "mdp_contract": self.mdp.contract(),
            "agent": self.agent.state_dict(),
            "iteration": self.iteration,
            "sim_steps": self.sim_steps,
            "real_transitions": self.real_transitions,
            "collection_fraction": self.collection_fraction,
            "world_model_fraction": getattr(self, "world_model_fraction", 0.0),
            "resume_is_exact": False,
            "replay_included": False,
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else [],
                "python": random.getstate(),
                "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
            },
        }
        if not finite_tensors(checkpoint):
            raise RuntimeError("Refusing to save non-finite checkpoint")
        temporary = path.with_suffix(".pt.tmp")
        if temporary.exists():
            raise FileExistsError(temporary)
        torch.save(checkpoint, temporary)
        temporary.replace(path)
        return path

    def load(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if checkpoint.get("algorithm") != "supermimic" or checkpoint.get("task") != self.task:
            raise ValueError("Checkpoint algorithm/task mismatch")
        if checkpoint.get("actor_input_normalization") != ACTOR_INPUT_NORMALIZATION:
            raise ValueError("Resume requires matching PPO actor observation normalization")
        if checkpoint.get("mdp_contract") != self.mdp.contract():
            raise ValueError("Checkpoint world-model state/context contract mismatch")
        saved_config = {
            "policy_learning_rate": None,
            "critic_huber_delta": self.config.critic_huber_delta,
            **checkpoint["config"],
            # Execution granularity can change on resume, including for older checkpoints.
            "policy_microbatch_size": self.config.policy_microbatch_size,
        }
        if saved_config != asdict(self.config):
            raise ValueError("Resume requires the saved algorithm configuration")
        if not finite_tensors(checkpoint):
            raise ValueError("Checkpoint contains non-finite tensors")
        self.agent.load_state_dict(checkpoint["agent"])
        self._refresh_collection_policy()
        self.iteration = checkpoint["iteration"]
        self.sim_steps = checkpoint["sim_steps"]
        self.real_transitions = checkpoint["real_transitions"]
        self.collection_fraction = checkpoint["collection_fraction"]
        self.world_model_fraction = checkpoint.get("world_model_fraction", 0.0)
        rng = checkpoint["rng"]
        torch.set_rng_state(rng["torch"].cpu())
        if rng["cuda"]:
            if len(rng["cuda"]) != torch.cuda.device_count():
                raise ValueError("Resume requires the same visible CUDA device count")
            torch.cuda.set_rng_state_all([value.cpu() for value in rng["cuda"]])
        random.setstate(rng["python"])
        np_state = rng["numpy"]
        np.random.set_state((np_state[0], np.asarray(np_state[1], dtype=np.uint32), *np_state[2:]))
        # Simulator and ring are intentionally new. run() always collects the
        # configured warmup even when weights/optimizers/RNG have been loaded.

    def _world_model_diagnostics(self, cfg, train_envs, val_envs) -> dict[str, torch.Tensor]:
        """Detached per-valid-step WM loss on replay subsets; no optimizer state changes.

        With held-out worlds: eval-mode loss on training worlds, on held-out
        worlds, on held-out worlds' newest streaming rows, and per segment when
        pinned. Without them, only the per-segment losses over all worlds.
        """
        specs = {}
        if val_envs is not None:
            specs["train_eval"] = {"env_range": train_envs}
            specs["val"] = {"env_range": val_envs}
            specs["val_recent"] = {"env_range": val_envs, "newest": cfg.validation_recent_steps}
        if self.buffer.pinned is not None:
            for segment in ("pinned", "streaming"):
                if val_envs is None:
                    specs[segment] = {"segment": segment}
                else:
                    specs[f"train_{segment}"] = {"segment": segment, "env_range": train_envs}
                    specs[f"val_{segment}"] = {"segment": segment, "env_range": val_envs}
        batches = cfg.validation_batches if val_envs is not None else 1
        result = {}
        for name, kwargs in specs.items():
            losses = []
            for _ in range(batches):
                try:
                    windows = self.buffer.sample_windows(
                        self.config.wm_batch_size, self.config.wm_window,
                        keys=("s", "s1", "a", "context"), **kwargs,
                    )
                except ValueError:
                    break  # Subset not yet one window long (e.g. a fresh streaming ring).
                losses.append(self.agent.world_model_step_loss(windows))
            if losses:
                result[f"Model/wm_{name}_step_loss"] = torch.stack(losses).mean()
        return result

    def _refresh_collection_policy(self):
        if self._collection_policy is not None:
            self._collection_policy.load_state_dict(self.agent.policy.state_dict())

    def _fit_model(self, updates, train_envs, metrics, timer):
        start = timer.mark()
        self.compiler.begin("world_model")
        kwargs = {} if train_envs is None else {"env_range": train_envs}
        for _ in range(updates):
            update = self.agent.update_world_model(self.buffer, **kwargs)
            if metrics is not None:
                for key, value in update.items():
                    name = "Model/" + key
                    metrics[name] = metrics.get(name, 0.0) + value / updates
        if updates:
            self.compiler.finish()
        timer.finish("world_model", start)

    def _fit_policy(self, updates, metrics, timer):
        # Hybrid optimizers step AdamW last. Its hook separates actor and critic
        # on the stream doing the work, including every update at UTD > 1.
        def actor_finished(*_):
            nonlocal start
            start = timer.finish("actor", start)

        opt = self.agent.policy_optimizer
        opt = getattr(opt, "adamw", opt)
        hook = opt.register_step_post_hook(actor_finished) if timer.enabled else nullcontext()
        cfg = self.run_config
        warmup = self.iteration < cfg.world_model_only_iterations + cfg.critic_warmup_iterations
        if not warmup and cfg.compile_policy_update and self.agent._compiled_imagine_step is None:
            self.agent.enable_policy_update_compile()
        update_fn = self.agent.update_critic_only if warmup else self.agent.update_policy
        self.compiler.begin("critic_warmup" if warmup else "policy")
        with hook:
            for _ in range(updates):
                start = timer.mark()
                update = update_fn(self.buffer)
                timer.finish("critic", start)
                if metrics is not None:
                    for key, value in update.items():
                        prefix = "Critic/" if key.startswith("critic_") else "Policy/"
                        if key.startswith("imagined_"):
                            prefix = "Imagination/"
                        name = prefix + key
                        metrics[name] = metrics.get(name, 0.0) + value / updates
        self.compiler.finish()

    def _train_iteration(self, steps, wm_updates, policy_updates, train_envs, metrics, timer):
        cfg = self.run_config
        full = cfg.async_overlap == "full"
        trim = cfg.trim_phase_memory and self.device.type == "cuda"
        required = self.config.wm_window if wm_updates else 1
        overlap = (
            cfg.async_overlap != "none" and 0 < steps <= self.buffer.capacity_steps
            and (wm_updates or (full and policy_updates))
            and max(self.buffer.pinned_size, self.buffer.available_streaming_rows(steps)) >= required
        )
        if trim:
            torch.cuda.empty_cache()

        if overlap:
            learner = self._learn_stream
            on_learner = torch.cuda.stream(learner) if learner is not None else nullcontext()
            if learner is not None:
                collector = torch.cuda.current_stream(self.device)
                learner.wait_event(collector.record_event())
            with self.buffer.exclude_oldest_rows(steps):
                try:
                    with on_learner:
                        self._fit_model(wm_updates, train_envs, metrics, timer)
                    start = timer.mark()
                    self.compiler.begin("collection")
                    finish = self.collect(
                        steps, defer_wm_norm=True, defer_obs_norm=full, policy=self._collection_policy,
                    )
                    self.compiler.finish()
                    timer.finish("collection", start)
                    if full and policy_updates:
                        # Eager policy updates have host reads. Queue the real steps before
                        # those reads, and leave their own safety transfer until the join.
                        with on_learner:
                            self._fit_policy(policy_updates, metrics, timer)
                finally:
                    if learner is not None:
                        collector.wait_event(learner.record_event())
            start = timer.mark()
            finish()
            if trim:
                trim_idle_graph_memory(self.device)
            timer.finish("collection", start)
        else:
            start = timer.mark()
            self.compiler.begin("collection")
            self.collect(steps)
            self.compiler.finish()
            if trim:
                trim_idle_graph_memory(self.device)
            timer.finish("collection", start)
            self._fit_model(wm_updates, train_envs, metrics, timer)

        if wm_updates:
            self.agent.check_world_model_updates()
        if policy_updates and not (overlap and full):
            self._fit_policy(policy_updates, metrics, timer)
        self._refresh_collection_policy()

    def run(
        self, *, stop_requested=lambda: False, iteration_callback=None, timing_iterations=None,
    ) -> tuple[Path, bool]:
        """Pass (1-based iteration, phase seconds) to the callback on selected training iterations."""
        cfg = self.run_config
        if cfg.pin_replay and self.iteration > cfg.world_model_only_iterations:
            # Replay is not checkpointed; refilled warmup would come from the
            # resumed policy, not the initial-policy data the segment must hold.
            raise ValueError(
                "pin_replay cannot be resumed after its pin iteration; replay is not checkpointed"
            )
        worlds = self.buffer.num_envs
        held_out = worlds - self.training_worlds
        if cfg.validation_fraction > 0 and not 0 < held_out < worlds:
            raise ValueError("validation_fraction must hold out at least one world and keep one")
        if round(cfg.exploration_fraction * worlds) + held_out >= worlds:
            raise ValueError("Exploration and validation worlds must leave policy training worlds")
        train_envs = (0, worlds - held_out) if held_out else None
        val_envs = (worlds - held_out, worlds) if held_out else None
        self.world_model_fraction = getattr(self, "world_model_fraction", 0.0)
        log_windows = log_new_transitions = 0
        start = time.monotonic()
        self.collect(cfg.warmup_steps, warmup=True)
        self._refresh_collection_policy()
        last_checkpoint = None
        end = self.iteration + cfg.iterations
        for iteration in range(self.iteration, end):
            record = (iteration + 1) % cfg.log_interval == 0 or iteration + 1 == end
            fraction = min(iteration / cfg.learning_rate_decay_iterations, 1.0)
            learning_rate = self.config.learning_rate * (
                0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * fraction))
            )
            self.agent.set_learning_rate(learning_rate)
            if cfg.pin_replay and iteration == cfg.world_model_only_iterations:
                self.buffer.pin(cfg.streaming_buffer_steps)
            self.collection_fraction += 1.0 / cfg.updates_per_sim_step
            collect_steps = int(self.collection_fraction)
            self.collection_fraction -= collect_steps
            new_transitions = collect_steps * (worlds - held_out)
            if cfg.world_model_schedule == "epochs":
                self.world_model_fraction += (
                    cfg.world_model_epochs * new_transitions / self.config.wm_batch_size
                )
                wm_updates = int(self.world_model_fraction)
                self.world_model_fraction -= wm_updates
            else:
                wm_updates = cfg.world_model_batches
            log_windows += wm_updates * self.config.wm_batch_size
            log_new_transitions += new_transitions
            metrics: dict[str, float | torch.Tensor] = {}
            policy_phase = iteration - cfg.world_model_only_iterations
            actor_phase = policy_phase - cfg.critic_warmup_iterations
            warmup = 0 <= policy_phase < cfg.critic_warmup_iterations
            joint = actor_phase >= 0 and actor_phase % cfg.policy_update_interval == 0
            policy_updates = cfg.policy_updates_per_iter if warmup or joint else 0
            first_wm = wm_updates > 0 and "world_model" not in self.first_learning_seconds
            first_policy = joint and "actor" not in self.first_learning_seconds
            sample = iteration_callback is not None and (
                timing_iterations is None or iteration + 1 in timing_iterations
            )
            timed = first_wm or first_policy or iteration + 1 == end or sample
            timer = _IterationTimer(self.device, timed)
            iteration_start = timer.mark()
            self._train_iteration(
                collect_steps, wm_updates, policy_updates, train_envs, metrics if record else None, timer,
            )
            timer.finish("iteration", iteration_start)
            seconds = timer.seconds()
            if first_wm:
                self.first_learning_seconds["world_model"] = seconds["world_model"]
            if first_policy:
                self.first_learning_seconds.update(actor=seconds["actor"], critic=seconds["critic"])
            if iteration + 1 == end:
                self.phase_seconds = seconds
            self.iteration = iteration + 1
            self.timed_iterations += 1
            if sample:
                iteration_callback(self.iteration, seconds)
            if record:
                self.compiler.begin("diagnostics")
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                logging_start = time.perf_counter()
                # Reference logging divides the same optimized sum by fixed H;
                # wm_step_loss instead divides by the number of valid positions.
                if "Model/wm_loss" in metrics:
                    metrics["Model/wm_loss_per_step"] = (
                        metrics["Model/wm_loss"] / self.config.wm_window
                    )
                # Expected passes per newly collected training transition (epochs).
                metrics["Train/wm_windows_per_new_transition"] = (
                    log_windows / log_new_transitions if log_new_transitions else 0.0
                )
                metrics["Train/world_model_updates"] = getattr(self.agent, "world_model_updates", 0)
                metrics["Train/policy_updates"] = self.agent.policy_updates
                log_windows = log_new_transitions = 0
                diagnostics = self._world_model_diagnostics(cfg, train_envs, val_envs)
                metrics.update(diagnostics)
                self._log_values(metrics)
                if not all(math.isfinite(metrics[key]) for key in diagnostics):
                    raise FloatingPointError("Non-finite world model diagnostic loss")
                if "Model/wm_val_step_loss" in metrics and metrics.get("Model/wm_train_eval_step_loss"):
                    metrics["Model/wm_val_train_ratio"] = (
                        metrics["Model/wm_val_step_loss"] / metrics["Model/wm_train_eval_step_loss"]
                    )
                metrics.update(self._episode_group_metrics())
                if self.buffer.pinned is not None:
                    metrics["Train/pinned_replay_steps"] = self.buffer.pinned_size
                    metrics["Train/streaming_replay_steps"] = self.buffer.size
                self.episode_records.clear()
                metrics.update(
                    {
                        "Model/" + key: value
                        for key, value in self.reward_comparison_metrics().items()
                    }
                )
                metrics.update(
                    {
                        "Train/learning_rate": learning_rate,
                        "Train/real_transitions": self.real_transitions,
                        "Train/diverged_transitions": self.diverged_transitions,
                        "Train/contact_match_overflow_world_steps": (
                            self.contact_match_overflow_world_steps
                        ),
                        "Train/physics_overflow_world_steps": self.physics_overflow_world_steps,
                        "Train/wall_seconds": time.monotonic() - start,
                        "Model/native_observation_max_error": self.max_observation_error,
                        "Model/native_observation_rotation_coordinate_max_error": getattr(
                            self.adapter, "observation_rotation_coordinate_max_error", 0.0
                        ),
                    }
                )
                if timed:
                    metrics.update({f"Timing/{k}_seconds": v for k, v in seconds.items()})
                metrics.update({f"Timing/{k}": v for k, v in self.compiler.metrics().items()})
                self.logger.log(metrics, step=self.iteration)
                print(f"SuperMimic iteration={self.iteration} metrics={metrics}", flush=True)
                self.compiler.finish()
                elapsed = time.perf_counter() - logging_start
                self.logging_seconds += elapsed
                if timed:
                    seconds["diagnostics_and_logging"] = elapsed
            stopped = stop_requested()
            if self.iteration % cfg.save_interval == 0 or self.iteration == end or stopped:
                last_checkpoint = self.save()
            if stopped:
                return last_checkpoint, False
        return last_checkpoint, True

    def close(self) -> None:
        self.logger.close()
