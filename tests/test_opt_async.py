"""Exercise replay reservations and asynchronous SuperMimic schedules on CPU.

Run `uv run pytest tests/test_opt_async.py`. Ring tests use dimensionless
time/world IDs. The runner uses native box_in_bin observations in iiwa_link_0
and SI units, and writes checkpoints only to pytest's temporary directory.
"""

from __future__ import annotations

import copy
import math
import runpy
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.algorithms.supermimic.buffer import ReplayBuffer
from clab.algorithms.supermimic.config import SuperMimicConfig
from clab.algorithms.supermimic.runner import RunConfig, SuperMimicRunner
from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg


@pytest.fixture(autouse=True)
def cpu_only():
    assert not torch.cuda.is_initialized()
    yield
    assert not torch.cuda.is_initialized()


def add_row(buffer, time):
    ids = time * 10 + torch.arange(buffer.num_envs)
    x = ids.float().unsqueeze(1)
    buffer.add({
        "s": x, "a": -x, "s1": x + 10, "context": x, "obs": x,
        "reward": x[:, 0], "valid": ids % 5 != 0, "truncated": ids % 7 == 0,
        "terminated": ids % 11 == 0, "episode_step": (ids % 3 != 0).long(),
    })


@pytest.mark.parametrize(("written", "reserved"), [(4, 3), (7, 3), (8, 3), (15, 3)])
def test_exclusion_holds_old_snapshot_while_rows_are_written(written, reserved):
    torch.manual_seed(31)
    capacity, worlds = 8, 3
    buffer = ReplayBuffer(capacity, worlds, 1, 1, 1, 1, "cpu")
    for time in range(written):
        add_row(buffer, time)
    physical_writes = {(buffer.ptr + i) % capacity for i in range(reserved)}
    safe_times = set(range(max(0, written - capacity), written))
    safe_times = {t for t in safe_times if t % capacity not in physical_writes}
    safe_ids = {10 * t + w for t in safe_times for w in range(worlds)}

    def check_snapshot():
        windows = buffer.sample_windows(512, 2, keys=("s",))["s"].squeeze(-1).long()
        assert (windows.diff() == 10).all()
        assert set(windows.flatten().tolist()) == safe_ids
        for fraction in (0.0, 0.5, 1.0):
            ids = buffer.sample_starts(512, fraction, keys=("s",))["s"].flatten().long()
            resets = round(512 * fraction)
            if resets:
                assert set(ids[:resets].tolist()) == {i for i in safe_ids if i % 3 == 0}
            if resets < len(ids):
                assert set(ids[resets:].tolist()) == safe_ids

    with buffer.exclude_oldest_rows(reserved):
        check_snapshot()
        for time in range(written, written + reserved):
            add_row(buffer, time)
        check_snapshot()
    newest = buffer.sample_windows(64, 1, newest=1, keys=("s",))["s"]
    assert (newest.long() // 10 == written + reserved - 1).all()


def test_short_excluded_ring_and_immutable_pinned_rows():
    torch.manual_seed(9)
    buffer = ReplayBuffer(4, 3, 1, 1, 1, 1, "cpu")
    for t in range(4):
        add_row(buffer, t)
    # The only reset is on the row about to be overwritten. Reset-start sampling
    # must fall back to uniform eligible rows.
    buffer.data["episode_step"].fill_(1)
    buffer.data["episode_step"][buffer.ptr, 0] = 0
    with buffer.exclude_oldest_rows(1):
        ids = buffer.sample_starts(128, 1.0, keys=("s",))["s"]
        assert set((ids.long() // 10).flatten().tolist()) == {1, 2, 3}
    for t in range(4):
        add_row(buffer, t)
    with buffer.exclude_oldest_rows(3), pytest.raises(ValueError):
        buffer.sample_windows(4, 2)
    with buffer.exclude_oldest_rows(4), pytest.raises(ValueError):
        buffer.sample_starts(4, 1.0)
    buffer.pin(4)
    for t in range(4, 10):
        add_row(buffer, t)
    with buffer.exclude_oldest_rows(2):
        sampled = buffer.sample_windows(256, 2, keys=("s",))["s"].squeeze(-1)
        assert set((sampled.long() // 10).flatten().tolist()) == {0, 1, 2, 3, 8, 9}
        assert (sampled.diff() == 10).all()
        ids = buffer.sample_starts(256, 1.0, keys=("s",))["s"].flatten().long()
        eligible = {10 * t + w for t in (0, 1, 2, 3, 8, 9) for w in range(3)}
        assert set(ids.tolist()) == {i for i in eligible if i % 3 == 0}
    with buffer.exclude_oldest_rows(4):
        pinned = buffer.sample_windows(128, 4, segment="pinned")["s"]
        assert (pinned[:, 0, 0] < 3).all()
        assert ((pinned[:, -1, 0] >= 30) & (pinned[:, -1, 0] < 33)).all()


@pytest.mark.parametrize("graph_fields_only", [False, True])
def test_sample_windows_into_existing_storage(graph_fields_only):
    buffer = ReplayBuffer(8, 3, 1, 1, 1, 1, "cpu")
    for t in range(14):
        add_row(buffer, t)
    keys = ("s", "s1", "a", "context") if graph_fields_only else None
    with buffer.exclude_oldest_rows(2):
        torch.manual_seed(13)
        expected = buffer.sample_windows(64, 3, keys=keys, env_range=(1, 3))
        fields = (*keys, "mask") if graph_fields_only else expected
        out = {k: torch.empty_like(expected[k]) for k in fields}
        original = dict(out)
        for seed in (13, 19):
            torch.manual_seed(seed)
            expected = buffer.sample_windows(64, 3, keys=keys, env_range=(1, 3))
            torch.manual_seed(seed)
            gathered = buffer.sample_windows(64, 3, keys=keys, env_range=(1, 3), out=out)
            for key, tensor in original.items():
                assert gathered[key] is tensor
                assert torch.equal(tensor, expected[key])


def test_run_config_overlap_defaults_and_limits():
    config = SuperMimicConfig()
    assert RunConfig().async_overlap == "none"
    assert RunConfig().policy_updates_per_iter == 1
    for invalid in ({"async_overlap": "invalid"}, {"policy_updates_per_iter": 0},
                    {"policy_updates_per_iter": 1.5}):
        with pytest.raises(ValueError):
            RunConfig(**invalid).validate(config)


@pytest.mark.parametrize("mode", ["none", "wm", "full"])
def test_runner_overlap_training_and_resume(mode, tmp_path, monkeypatch):
    torch.manual_seed(8)
    worlds = 2
    config = SuperMimicConfig(
        amp="none", wm_hidden=(16,), policy_hidden=(16,), critic_hidden=(8,), wm_batch_size=4,
        policy_batch_size=4, wm_window=2, horizon=2, critic_epochs=1, critic_minibatches=1,
        reset_start_fraction=0.5,
    )
    run = RunConfig(
        async_overlap=mode, policy_updates_per_iter=2, policy_update_interval=2,
        iterations=4, world_model_only_iterations=1, world_model_schedule="batches",
        world_model_batches=1, buffer_steps=5, warmup_steps=4, updates_per_sim_step=0.5,
        action_noise=0.0, validation_fraction=0, diagnostic_interval=2, log_interval=1,
        compile_world_model=False, compile_policy_update=False,
    )

    with ExitStack() as stack:
        def build(name, run_cfg):
            output = tmp_path / name
            output.mkdir()
            env = ManagerBasedRlEnv(make_train_env_cfg("box_in_bin", worlds, seed=8), device="cpu")
            stack.callback(env.close)
            runner = SuperMimicRunner(
                env=env, adapter=KukaAdapter(env), output=output, task="box_in_bin",
                config=config, run_config=run_cfg, logger="none",
            )
            stack.callback(runner.close)
            return runner

        runner = build("source", run)
        captured_std = runner.agent.policy.obs_norm._std
        metrics = []
        monkeypatch.setattr(runner.logger, "log", lambda values, *, step: metrics.append(values.copy()))
        next_observations, wm_counts, policy_counts = [], [], []
        real_features, real_targets = [], []
        add = runner.buffer.add

        def remember_transition(row, **kwargs):
            real_features.append(runner.mdp.inputs(row["s"], row["a"], row["context"])[row["valid"]])
            real_targets.append(runner.mdp.targets(row["s"], row["s1"])[row["valid"]])
            return add(row, **kwargs)

        monkeypatch.setattr(runner.buffer, "add", remember_transition)
        step, fit, update = runner.env.step, runner.agent.update_world_model, runner.agent.update_policy
        frozen_actor = None

        def fit_model(*args, **kwargs):
            nonlocal frozen_actor
            wm_counts.append(runner.agent.wm.in_norm.count.item())
            if mode == "full":
                frozen_actor = copy.deepcopy(runner.agent.policy)
            return fit(*args, **kwargs)

        def update_policy(*args, **kwargs):
            assert runner.agent.policy.obs_norm._std is captured_std
            policy_counts.append(runner.agent.policy.obs_norm.count.item())
            return update(*args, **kwargs)

        def step_env(action):
            if frozen_actor is not None:
                expected_action = frozen_actor(runner.observations["actor"])
                torch.testing.assert_close(action, expected_action, atol=0, rtol=0)
            result = step(action)
            next_observations.append(result[0]["actor"].clone())
            return result

        monkeypatch.setattr(runner.agent, "update_world_model", fit_model)
        monkeypatch.setattr(runner.agent, "update_policy", update_policy)
        monkeypatch.setattr(runner.env, "step", step_env)
        timings = {}
        checkpoint, completed = runner.run(
            iteration_callback=lambda i, seconds: timings.update({i: seconds.copy()}),
            timing_iterations=range(2, 5),
        )
        assert completed and checkpoint.is_file()
        before = [worlds * (run.warmup_steps + 2 * i) for i in range(run.iterations)]
        after = [n + 2 * worlds for n in before]
        assert wm_counts == (after if mode == "none" else before)
        policy_expected = before if mode == "full" else after
        assert policy_counts == [policy_expected[i] for i in (1, 3) for _ in range(2)]
        assert runner.agent.policy_updates == runner.agent.world_model_updates == 4
        assert runner.agent.wm.in_norm.count == runner.agent.wm.out_norm.count == after[-1]
        for moment, samples in ((runner.agent.wm.in_norm, real_features),
                                (runner.agent.wm.out_norm, real_targets)):
            torch.testing.assert_close(moment.mean, torch.cat(samples).mean(0), atol=1e-5, rtol=1e-5)
        norm = runner.agent.policy.obs_norm
        assert norm.count == after[-1]
        assert norm._std is captured_std
        torch.testing.assert_close(norm._std, norm._var.sqrt(), atol=0, rtol=0)
        torch.testing.assert_close(norm.mean, torch.cat(next_observations).mean(0), atol=1e-6, rtol=1e-5)
        assert len(metrics) == run.iterations
        assert [row["Train/policy_updates"] for row in metrics] == [0, 2, 2, 4]
        for i, row in enumerate(metrics):
            assert all(math.isfinite(v) for v in row.values())
            assert "Model/wm_step_loss" in row
            assert ("Policy/policy_loss" in row) == (i in (1, 3))
            assert ("Critic/critic_loss" in row) == (i in (1, 3))
            assert row["Model/native_observation_max_error"] <= 1e-5
            assert row["Train/diverged_transitions"] == row["Train/physics_overflow_world_steps"] == 0
            assert row["Train/contact_match_overflow_world_steps"] == 0
        assert set(timings) == {2, 3, 4}
        for phase in ("collection", "world_model", "actor", "critic"):
            assert timings[4][phase] > 0
            assert runner.phase_seconds[phase] > 0

        # Three writes into a full four-row replay leave fewer than two rows
        # for a WM window. The runner must collect before fitting on this iteration.
        resumed = build("resumed", replace(run, iterations=1, buffer_steps=4, updates_per_sim_step=1 / 3))
        resumed.load(checkpoint)
        assert resumed.iteration == 4
        source, restored = runner.agent.state_dict(), resumed.agent.state_dict()
        for network in ("world_model", "policy", "critic"):
            torch.testing.assert_close(restored[network], source[network], atol=0, rtol=0)
            key = network + "_optimizer"
            for kind in ("muon", "adamw"):
                actual, expected = restored[key][kind], source[key][kind]
                assert actual["param_groups"] == expected["param_groups"]
                torch.testing.assert_close(actual["state"], expected["state"], atol=0, rtol=0)
        if mode == "full":
            torch.testing.assert_close(
                resumed._collection_policy.state_dict(), runner.agent.policy.state_dict(), atol=0, rtol=0,
            )
        checkpoint, completed = resumed.run()
        assert completed and resumed.iteration == 5 and checkpoint.is_file()
        assert resumed.agent.world_model_updates == 5 and resumed.agent.policy_updates == 4
        expected_count = after[-1] + (run.warmup_steps + 3) * worlds
        assert resumed.agent.policy.obs_norm.count == resumed.agent.wm.in_norm.count == expected_count


def test_benchmark_dry_run(capsys, tmp_path):
    main = runpy.run_path(str(Path(__file__).with_name("bench_speed_ablations.py")))["main"]
    main(["wm-arch", "--dry-run", "--replay", str(tmp_path / "unused.pt"), "--updates", "7"])
    output = capsys.readouterr().out
    assert "| config | params | val_step_loss | train_eval_step_loss | ms/update | peak_vram_MiB |" in output
    for hidden in ("5x2048", "5x1024", "4x1024", "4x512"):
        for batch in (2048, 4096):
            assert f"| {hidden} / {batch} |" in output
    main(["throughput", "--dry-run", "--presets", "baseline", "async-wm", "utd-2"])
    output = capsys.readouterr().out
    assert "| preset | sec/iter | collection_s | wm_s | actor_s | critic_s | peak_vram_MiB | free_vram_MiB |" in output
    assert all(f"| {preset} |" in output for preset in ("baseline", "async-wm", "utd-2"))
    assert "| async-full |" not in output


@pytest.mark.parametrize("mode", ["none", "full"])
def test_critic_warmup_across_resume(mode, tmp_path):
    torch.manual_seed(8)
    config = SuperMimicConfig(
        wm_hidden=(16,), policy_hidden=(16,), critic_hidden=(8,), wm_batch_size=4,
        policy_batch_size=4, wm_window=2, horizon=2, critic_epochs=1, critic_minibatches=1,
        amp="none", policy_learning_rate=1e-4,
    )
    run = RunConfig(
        async_overlap=mode, critic_warmup_iterations=2, world_model_only_iterations=0,
        world_model_schedule="batches", world_model_batches=1, buffer_steps=8,
        warmup_steps=4, updates_per_sim_step=0.5, validation_fraction=0,
        compile_world_model=False, compile_policy_update=False,
    )

    def weights(module):
        return torch.cat([p.detach().flatten() for p in module.parameters()])

    checkpoint = policy = critic = None
    for iterations in (1, 2):
        env = ManagerBasedRlEnv(make_train_env_cfg("box_in_bin", 2, seed=8), device="cpu")
        with ExitStack() as stack:
            stack.callback(env.close)
            runner = SuperMimicRunner(
                env=env, adapter=KukaAdapter(env), output=tmp_path, task="box_in_bin",
                config=config, run_config=replace(run, iterations=iterations), logger="none",
            )
            stack.callback(runner.close)
            if checkpoint:
                runner.load(checkpoint)
                assert runner.iteration == 1
                assert torch.equal(weights(runner.agent.critic), critic)
                assert torch.equal(weights(runner.agent.policy), policy)
            policy, critic = weights(runner.agent.policy), weights(runner.agent.critic)

            def check(iteration, _seconds, runner=runner, policy=policy):
                nonlocal critic
                current = weights(runner.agent.critic)
                assert not torch.equal(current, critic)
                critic = current
                assert torch.equal(weights(runner.agent.policy), policy) == (iteration <= 2)
                assert runner.agent.policy_updates == max(0, iteration - 2)
                if iteration <= 2:
                    assert all(p.grad is None for p in runner.agent.policy.parameters())

            checkpoint, _ = runner.run(iteration_callback=check)
