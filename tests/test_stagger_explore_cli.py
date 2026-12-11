"""Exercise staggered replay starts, CPU updates and SuperMimic CLI resume settings.

Run `uv run pytest tests/test_stagger_explore_cli.py`. The box task uses a short
episode in 50 ms policy steps and the native iiwa_link_0 state and actions.
"""

import math
from contextlib import ExitStack
from dataclasses import asdict, replace
from unittest.mock import Mock

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.algorithms.supermimic import train as training
from clab.algorithms.supermimic.config import SuperMimicConfig
from clab.algorithms.supermimic.runner import RunConfig, SuperMimicRunner
from clab.cli import main
from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg


@pytest.fixture
def box_runner(tmp_path):
    with ExitStack() as cleanup:
        def build(name, **overrides):
            env_cfg = make_train_env_cfg("box_in_bin", 4, seed=7)
            env_cfg.episode_length_s = 0.4  # Eight steps, longer than the replay ring.
            env = ManagerBasedRlEnv(env_cfg, device="cpu")
            cleanup.callback(env.close)
            output = tmp_path / name
            output.mkdir()
            config = SuperMimicConfig(
                optimizer="adam", amp="none", wm_hidden=(16,), policy_hidden=(16,),
                critic_hidden=(8,), wm_batch_size=4, policy_batch_size=4, wm_window=2,
                horizon=2, critic_epochs=1, critic_minibatches=1, reset_start_fraction=0.25,
            )
            run = RunConfig(
                buffer_steps=7, warmup_steps=6, iterations=1, world_model_only_iterations=0,
                world_model_schedule="batches", world_model_batches=1, updates_per_sim_step=0.5,
                validation_fraction=0.25, compile_world_model=False, compile_policy_update=False,
            )
            runner = SuperMimicRunner(
                env=env, adapter=KukaAdapter(env), config=config, run_config=replace(run, **overrides),
                output=output, task="box_in_bin", logger="none",
            )
            cleanup.callback(runner.close)
            return runner

        yield build


def test_staggered_timeouts_keep_episode_starts_in_wrapped_replay(box_runner, monkeypatch):
    reset = ManagerBasedRlEnv.reset
    rng_after_reset = None

    def capture_reset_rng(env):
        nonlocal rng_after_reset
        result = reset(env)
        rng_after_reset = torch.get_rng_state()
        return result

    monkeypatch.setattr(ManagerBasedRlEnv, "reset", capture_reset_rng)
    default = box_runner("default")
    assert torch.all(default.env.episode_length_buf == 0)
    assert torch.equal(torch.get_rng_state(), rng_after_reset)

    runner = box_runner("staggered", stagger_resets=True)
    offsets = runner.env.episode_length_buf.clone()
    horizon = runner.env.max_episode_length
    generator = torch.Generator().set_state(rng_after_reset)
    torch.testing.assert_close(offsets, torch.randint(horizon, (4,), generator=generator))
    assert torch.all((0 <= offsets) & (offsets < horizon))
    assert offsets.unique().numel() > 1

    for end in (horizon, 2 * horizon, 3 * horizon):
        runner.collect(horizon)
        ring = runner.buffer
        steps = torch.arange(end - ring.capacity_steps, end)
        starts = ring.data["episode_step"][steps % ring.capacity_steps] == 0
        assert starts.any()
        torch.testing.assert_close(starts, (steps[:, None] + offsets) % horizon == 0)


def test_stagger_explore_training_resumes_on_cpu(box_runner, monkeypatch):
    options = dict(
        stagger_resets=True, exploration_fraction=0.25, exploration_steps=4,
        exploration_start_probability=1.0,
    )
    source = box_runner("source", **options)

    def train_once(runner, updates):
        log = Mock()
        monkeypatch.setattr(runner.logger, "log", log)
        checkpoint, completed = runner.run()
        assert completed and checkpoint.is_file()
        metrics = log.call_args.args[0]
        assert all(math.isfinite(value) for value in metrics.values())
        assert {"Model/wm_loss", "Policy/policy_loss", "Critic/critic_loss"} <= metrics.keys()
        assert metrics["Train/world_model_updates"] == metrics["Train/policy_updates"] == updates
        assert metrics["Train/policy_worlds_completed_episodes"] == 3
        assert metrics["Train/policy_worlds_terminated_episode_rate"] == 0.0
        return checkpoint

    checkpoint = train_once(source, 1)
    resumed = box_runner("resumed", **options)
    resumed.load(checkpoint)
    assert resumed.iteration == 1 and resumed.buffer.size == 0
    train_once(resumed, 2)


@pytest.mark.parametrize("mode", ["new", "resume", "disable", "legacy"])
def test_cli_stagger_explore_overrides(tmp_path, monkeypatch, mode):
    algorithm = SuperMimicConfig(reset_start_fraction=0.25)
    run = RunConfig(stagger_resets=True, exploration_fraction=0.25, exploration_steps=4, pin_replay=True)
    train = Mock()
    monkeypatch.setattr(training, "train", train)
    if mode == "new":
        args = ["--task", "box_in_bin", "--stagger-resets", "--reset-start-fraction", "0.25",
                "--exploration-fraction", "0.25", "--exploration-steps", "4", "--pin-replay"]
    else:
        checkpoint = tmp_path / "model.pt"
        saved_run = asdict(run)
        if mode == "legacy":
            del saved_run["stagger_resets"]
        torch.save({"task": "box_in_bin", "config": asdict(algorithm), "run_config": saved_run}, checkpoint)
        args = ["--resume", str(checkpoint)]
        if mode == "disable":
            args += ["--no-stagger-resets", "--no-pin-replay"]

    main(["train", "supermimic", "--device", "cpu", *args])

    train.assert_called_once()
    kwargs = train.call_args.kwargs
    assert kwargs["algorithm"].reset_start_fraction == 0.25
    run = kwargs["run"]
    assert (run.exploration_fraction, run.exploration_steps) == (0.25, 4)
    assert run.stagger_resets is (mode in ("new", "resume"))
    assert run.pin_replay is (mode != "disable")
