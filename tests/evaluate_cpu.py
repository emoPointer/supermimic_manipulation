"""Exercise the policy evaluator on the real easy-suite banks and a temporary CPU actor.

From a dev checkout with completed <task>/held_out.pt files under CLAB_BANK_ROOT:

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CLAB_BANK_ROOT=banks \
        uv run pytest -q tests/evaluate_cpu.py --durations=5

Pytest creates temporary checkpoints and reports. This explicitly selected check keeps
the native 50 ms policy step, SI units and iiwa_link_0 frames. It shortens the 1x/2x
horizons to one/two steps to exercise resets and reporting with an untrained actor.
"""

import json
import os
from pathlib import Path

import pytest
import torch

from clab.algorithms.supermimic.networks import ACTOR_INPUT_NORMALIZATION, Policy
from clab.cli import main
from clab.env import make
from clab.rl import env_cfg


@pytest.mark.parametrize("task", ["box_in_bin", "banana", "shelf_place", "knob_turn", "door_open"])
def test_held_out_policy(task, monkeypatch, tmp_path):
    bank = Path(os.environ["CLAB_BANK_ROOT"]) / task / "held_out.pt"
    data = torch.load(bank, map_location="cpu", weights_only=True)
    torch.manual_seed(7)
    actor = Policy(255, 7, (8,), amp="none")
    checkpoint, report = tmp_path / "model.pt", tmp_path / "report.json"
    torch.save(
        {
            "algorithm": "supermimic",
            "task": task,
            "actor_input_normalization": ACTOR_INPUT_NORMALIZATION,
            "config": {"policy_hidden": (8,), "amp": "none"},
            "agent": {"policy": actor.state_dict()},
        },
        checkpoint,
    )
    build = env_cfg.make_train_env_cfg
    native_reset = make.reset_episodes
    starts = []
    protocol_layouts = []

    def short_horizon(*args, **kwargs):
        cfg = build(*args, **kwargs)
        arm = cfg.actions["arm"]
        assert arm.stop_mode == "terminate" and arm.dtype == torch.float64
        cfg.episode_length_s = make.POLICY_DT
        return cfg

    def record_reset(env, seeds):
        padded = native_reset(env, seeds)
        assert env.obs_buf["actor"].shape == (env.num_envs, 255)
        assert set(env.extras["stop_causes"]) == {"guard", "contact", "infeasible"}
        assert env.extras[make.EPISODE_SEEDS].tolist() == padded
        categories = env.extras["reset_category"].tolist()[:len(seeds)]
        for world, (category, seed) in enumerate(zip(categories, seeds, strict=True)):
            starts.append((env.max_episode_length, category, seed))
            if category:
                state = data["states"][data["categories"][category - 1]]
                torch.testing.assert_close(env.sim.data.qpos[world], state["qpos"][seed])
                if task == "knob_turn":
                    torch.testing.assert_close(
                        env.extras["knob_start_q"][world], state["knob_start_q"][seed]
                    )
        if seeds[0] == 10_000_000:
            protocol_layouts.append(tuple(
                getattr(env.sim.data, key)[:len(seeds)].clone()
                for key in ("qpos", "mocap_pos", "mocap_quat")
            ))
        return padded

    monkeypatch.setattr(env_cfg, "make_train_env_cfg", short_horizon)
    monkeypatch.setattr(make, "reset_episodes", record_reset)
    main([
        "eval", "policy", "--task", task, "--checkpoint", str(checkpoint), "--bank", str(bank),
        "--device", "cpu", "--cuda-graph-mode", "auto", "--episodes-per-category", "2",
        "--clab-seeds", "2", "--num-envs", "4", "--output", str(report),
    ])
    held = [
        (1, category, data["meta"]["seeds"][i] if category == 0 else i)
        for i in range(2) for category in range(1 + len(data["categories"]))
    ]
    protocol = [(horizon, 0, 10_000_000 + i) for horizon in (1, 2) for i in range(2)]
    assert starts == held + protocol
    torch.testing.assert_close(protocol_layouts[0], protocol_layouts[1], rtol=0, atol=0)

    metrics = json.loads(report.read_text())
    assert list(metrics["held_out"]) == ["full_task", *data["categories"]]
    for row in [*metrics["held_out"].values(), metrics["clab_seeds_1x"], metrics["clab_seeds_2x"]]:
        assert row["episodes"] == 2 and row["nonfinite"] == 0
        assert row["successes"] + row["stops"] <= row["episodes"]
        assert set(row) >= {"guard_stop_rate", "contact_stop_rate", "infeasible_stop_rate"}
