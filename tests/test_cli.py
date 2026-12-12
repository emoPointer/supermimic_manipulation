"""Exercise the KUKA command interface and per-episode evaluation reports on CPU.

    pytest tests/test_cli.py
"""

import subprocess
import sys

import pytest

from clab.cli import main
from clab.tasks import TASKS


def test_policy_evaluation_module_entry_point():
    result = subprocess.run(
        [sys.executable, "-m", "clab.cli", "eval", "policy", "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "clab eval policy" in result.stdout and "--episodes-per-category" in result.stdout


@pytest.mark.parametrize("command", ["tasks", "expert"])
def test_help(command, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([command, "--help"])
    assert exit_info.value.code == 0 and "usage: clab" in capsys.readouterr().out


def test_tasks_lists_the_suite(capsys):
    main(["tasks"])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines if line.startswith("  ")] == list(TASKS)
    assert "  square         20.0 s  Put the green square nut onto the red peg" in lines


def test_expert_seed_batches_and_success_hold(monkeypatch, capsys):
    from unittest.mock import Mock

    import torch

    import clab.cli
    from clab.cell import workspace
    from clab.control import actions
    from clab.env import make

    env = Mock(device="cpu", num_envs=2, extras={})
    seeds_at_reset = []

    def reset(seed):
        seeds_at_reset.append(env.extras[make.EPISODE_SEEDS].tolist())
        env.step.reset_mock()

    env.reset.side_effect = reset
    monkeypatch.setattr(make, "make_env", lambda *args, **kwargs: env)
    arm = Mock()
    arm.joint_state.return_value = (None, None)
    arm.tcp_pose.return_value = (None, None)
    monkeypatch.setattr(actions, "arm_term", lambda _: arm)
    clearance = Mock()
    clearance.margins.return_value = tuple(torch.full((2,), value) for value in [0.3, 0.2, 0.1])
    monkeypatch.setattr(workspace, "ArmClearance", lambda _: clearance)

    def success(env):
        # Even seeds succeed for ten steps, odd seeds for nine; both are false at the horizon.
        return env.step.call_count <= 10 - env.extras[make.EPISODE_SEEDS] % 2

    task = Mock(horizon_s=11 * make.POLICY_DT, success=Mock(side_effect=success))
    monkeypatch.setattr(clab.cli, "load_task", lambda _: task)
    main(["expert", "box_in_bin", "--seeds", "4", "6", "--num-envs", "2", "--device", "cpu"])

    assert seeds_at_reset == [[4, 5], [6, 6]]
    assert task.success.call_count == 2 * 11
    env.close.assert_called_once()
    assert capsys.readouterr().out.splitlines() == [
        f"seed={seed} success={ok} min_tcp_m=0.300000 min_body_floor_m=0.200000 "
        "min_finger_floor_m=0.100000" for seed, ok in [(4, 1), (5, 0), (6, 1)]
    ]


def test_smoke_builds_box_training_profile(monkeypatch):
    from clab.algorithms.supermimic import train as training

    calls = []
    monkeypatch.setattr(training, "train", lambda task, **settings: calls.append((task, settings)))
    main(["train", "supermimic", "--task", "box_in_bin", "--smoke"])
    task, settings = calls.pop()
    assert task == "box_in_bin" and settings["num_envs"] <= 64
    assert str(settings["reset_bank"]) == "banks/box_in_bin/train.pt"
    assert settings["run"].iterations > settings["run"].world_model_only_iterations
    assert settings["smoke"]


@pytest.mark.parametrize(("options", "optimizer", "noise", "after"), [
    (["--optimizer", "hybrid"], "hybrid", 0.1, None),
    ([], "muon", 0.1, None),
    (["--optimizer", "muon", "--action-noise", "0.25"], "muon", 0.25, None),
    (["--optimizer", "adam", "--action-noise", "0.2", "--action-noise-after-model-phase", "0"],
     "adam", 0.2, 0.0),
])
def test_train_optimizer_and_noise_options(monkeypatch, options, optimizer, noise, after):
    from clab.algorithms.supermimic import train as training

    calls = []
    monkeypatch.setattr(training, "train", lambda task, **settings: calls.append(settings))
    main(["train", "supermimic", "--task", "box_in_bin", *options])
    settings, = calls
    assert settings["algorithm"].optimizer == optimizer
    assert settings["run"].action_noise == noise
    assert settings["run"].action_noise_after_model_phase == after


def test_train_learning_rate_decay_iterations_option(monkeypatch):
    from clab.algorithms.supermimic import train as training

    calls = []
    monkeypatch.setattr(training, "train", lambda task, **settings: calls.append(settings))
    main([
        "train", "supermimic", "--task", "box_in_bin",
        "--iterations", "6000", "--learning-rate-decay-iterations", "6000",
    ])
    settings, = calls
    assert settings["run"].iterations == 6000
    assert settings["run"].learning_rate_decay_iterations == 6000


def test_train_architecture_and_speed_options(monkeypatch):
    from clab.algorithms.supermimic import train as training

    calls = []
    monkeypatch.setattr(training, "train", lambda task, **settings: calls.append(settings))
    main([
        "train", "supermimic", "--task", "box_in_bin", "--num-envs", "2048",
        "--wm-hidden", "1024,1024,1024,1024", "--policy-hidden", "1024,512,256",
        "--wm-batch-size", "4096", "--world-model-epochs", "2.0",
        "--transitions-per-iter", "5120", "--policy-updates-per-iter", "2",
        "--async-overlap", "wm", "--critic-warmup-iterations", "2", "--policy-learning-rate", "3e-5",
        "--critic-huber-delta", "0",
    ])
    settings, = calls
    assert settings["algorithm"].wm_hidden == (1024, 1024, 1024, 1024)
    assert settings["algorithm"].policy_hidden == (1024, 512, 256)
    assert settings["algorithm"].wm_batch_size == 4096
    assert settings["run"].world_model_epochs == 2.0
    assert settings["run"].updates_per_sim_step == pytest.approx(2048 / 5120)
    assert settings["run"].policy_updates_per_iter == 2
    assert settings["run"].async_overlap == "wm"
    assert settings["run"].critic_warmup_iterations == 2
    assert settings["algorithm"].policy_learning_rate == 3e-5
    assert settings["algorithm"].critic_huber_delta == 0.0


@pytest.mark.parametrize("flags, expected", [([], (0,)), (["--control-latency", "0,1"], (0, 1))])
def test_train_and_eval_control_latency(monkeypatch, flags, expected):
    from clab.algorithms.supermimic import train as training
    from clab.cli import evaluate

    settings = {}
    monkeypatch.setattr(training, "train", lambda task, **kw: settings.update(kw))
    main(["train", "supermimic", "--task", "box_in_bin", *flags])
    assert settings["latency_steps"] == expected

    monkeypatch.setattr(evaluate, "run", lambda args: settings.update(eval_latency=args.control_latency))
    main(["eval", "policy", "--task", "box_in_bin", "--checkpoint", "model.pt", "--bank", "bank.pt", *flags])
    assert settings["eval_latency"] == expected


def test_resume_restores_control_latency(tmp_path, monkeypatch):
    import torch

    from clab.algorithms.supermimic import train as training

    checkpoint = tmp_path / "model.pt"
    torch.save({"task": "box_in_bin", "config": {}, "run_config": {},
                "mdp_contract": {"latency_steps": [1]}}, checkpoint)
    settings = {}
    monkeypatch.setattr(training, "train", lambda task, **kw: settings.update(kw))
    main(["train", "supermimic", "--resume", str(checkpoint)])
    assert settings["latency_steps"] == (1,)


@pytest.mark.parametrize(("metadata", "flags", "expected_bank"), [
    ({}, [], "banks/box_in_bin/train.pt"),
    ({"seed": 7, "reset_bank": "first.pt"}, ["--seed", "0", "--reset-bank", "second.pt"], "second.pt"),
])
def test_resume_seed_and_bank_defaults_and_overrides(tmp_path, monkeypatch, metadata, flags, expected_bank):
    import torch

    from clab.algorithms.supermimic import train as training

    checkpoint = tmp_path / "model.pt"
    torch.save({"task": "box_in_bin", "config": {}, "run_config": {}, **metadata}, checkpoint)
    calls = []
    monkeypatch.setattr(training, "train", lambda task, **settings: calls.append(settings))
    main(["train", "supermimic", "--resume", str(checkpoint), *flags])
    settings, = calls
    assert settings["seed"] == 0 and str(settings["reset_bank"]) == expected_bank


def test_eval_counts_first_episode_only(monkeypatch):
    from types import SimpleNamespace

    import torch

    from clab.cli.evaluate import _rollout
    from clab.env import make

    class Env:
        device, num_envs, max_episode_length = "cpu", 2, 3

        def __init__(self):
            self.event_manager = SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(params={}))
            self.termination_manager = SimpleNamespace(get_term=lambda name: self.terms[name])

        def step(self, action):
            self.t += 1
            # World zero stops immediately. Its next episode succeeds while world one runs.
            self.terms["impedance_stopped"][:] = torch.tensor([self.t == 1, False])
            self.terms["success"][:] = torch.tensor([self.t == 2, self.t == 3])
            self.extras = {"stop_causes": {
                "guard": self.terms["impedance_stopped"],
                "contact": torch.zeros(2, dtype=torch.bool),
                "infeasible": torch.zeros(2, dtype=torch.bool),
            }}
            return {}, None, self.terms["success"] | self.terms["impedance_stopped"], False, {}

    def reset(env, seeds):
        env.t = 0
        env.obs_buf = {}
        env.terms = {key: torch.zeros(2, dtype=torch.bool) for key in
                     ("impedance_stopped", "success", "nonfinite")}

    env = Env()
    monkeypatch.setattr(make, "reset_episodes", reset)
    result = _rollout(env, lambda _: None, [(0, 10_000_000), (1, 0)])
    assert result[0]["guard_stops"] == result[0]["stops"] == 1 and result[0]["successes"] == 0
    assert result[1]["successes"] == 1 and result[1]["stop_rate"] == 0


def test_eval_compound_stop_and_pure_nonfinite():
    import torch
    from mjlab.envs import ManagerBasedRlEnv

    from clab.cli.evaluate import _rollout
    from clab.control.actions import arm_term
    from clab.rl.env_cfg import make_train_env_cfg

    cfg = make_train_env_cfg("box_in_bin", 2, play=True, forced_category=0, episode_seeds=[0, 1])
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        def actor(obs):
            arm = arm_term(env)
            arm.would_stop_guard[0] = arm.would_stop_contact[0] = True
            arm.controller.posture[:, 0] = float("nan")
            return torch.zeros(2, 7)

        row = _rollout(env, actor, [(0, 0), (0, 1)])[0]
        assert row["episodes"] == row["nonfinite"] == 2
        assert row["stops"] == row["guard_stops"] == row["contact_stops"] == 1
        assert row["successes"] == row["infeasible_stops"] == 0
        assert row["stop_rate"] == 0.5
    finally:
        env.close()


def test_replay_budget_counts_transitions_across_world_counts(monkeypatch):
    from clab.algorithms.supermimic import train as training

    counts = []
    monkeypatch.setattr(training, "train", lambda task, **kw: counts.append(kw["run"].buffer_steps))
    for worlds, options in [(1024, []), (2048, []), (2048, ["--buffer-transitions", "270339"])]:
        main(["train", "supermimic", "--task", "box_in_bin", "--num-envs", str(worlds), *options])
    assert counts == [1000, 500, 132]


def test_resume_preserves_saved_replay_transition_budgets(tmp_path, monkeypatch):
    import torch

    from clab.algorithms.supermimic import train as training

    checkpoint = tmp_path / "model.pt"
    torch.save({
        "task": "box_in_bin", "config": {}, "num_envs": 512,
        "run_config": {"buffer_steps": 800, "streaming_buffer_steps": 640},
    }, checkpoint)
    settings = {}
    monkeypatch.setattr(training, "train", lambda task, **kw: settings.update(kw))
    main(["train", "supermimic", "--resume", str(checkpoint), "--num-envs", "2048"])
    assert settings["run"].buffer_steps == 200
    assert settings["run"].streaming_buffer_steps == 160
