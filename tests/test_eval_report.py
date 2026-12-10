"""Exercise checkpoint resumption and E1/E2 reports from native JSON and real scalar events.

Run `uv run pytest -q tests/test_eval_report.py`. Inputs and outputs are temporary;
rates are fractions, TensorBoard steps are iterations, and wall time is in seconds.
"""

import json
import subprocess
import sys
from pathlib import Path

import eval_report
import pytest
from PIL import Image
from torch.utils.tensorboard import SummaryWriter


def outcomes(episodes, successes, stops, guard, contact, infeasible):
    counts = dict(successes=successes, stops=stops, guard_stops=guard, contact_stops=contact,
                  infeasible_stops=infeasible, nonfinite=0)
    return {
        **counts, "episodes": episodes, "success_rate": successes / episodes,
        "stop_rate": stops / episodes, "guard_stop_rate": guard / episodes,
        "contact_stop_rate": contact / episodes, "infeasible_stop_rate": infeasible / episodes,
    }


def native_report():
    return {
        "held_out": {
            "full_task": outcomes(4, 0, 2, 2, 1, 0),
            "over_bin": outcomes(8, 6, 1, 0, 0, 1),
        },
        "clab_seeds_1x": outcomes(2, 0, 1, 0, 1, 0),
        "clab_seeds_2x": outcomes(2, 1, 0, 0, 0, 0),
    }


def test_eval_run_resumes_in_iteration_order(tmp_path, monkeypatch):
    for name in ("model_12.pt", "model_3.pt", "model_000010.pt"):
        (tmp_path / name).touch()
    output = tmp_path / "eval"
    output.mkdir()
    cached = output / "model_000010.json"
    existing = json.dumps(native_report(), indent=2)
    cached.write_text(existing)
    calls = []

    def evaluate(command, *, check):
        assert check and command[:5] == [sys.executable, "-m", "clab.cli", "eval", "policy"]
        args = dict(zip(command[5::2], command[6::2], strict=True))
        calls.append(Path(args.pop("--checkpoint")).name)
        path = Path(args.pop("--output"))
        assert args == {
            "--task": "box_in_bin", "--bank": "banks/box_in_bin/held_out.pt",
            "--episodes-per-category": "256", "--clab-seeds": "100", "--num-envs": "128",
            "--device": "cuda:0", "--cuda-graph-mode": "substeps",
        }
        if len(calls) == 2:
            path.write_text("{")
            raise subprocess.CalledProcessError(1, command)
        path.write_text(json.dumps(native_report()))

    monkeypatch.setattr(eval_report.subprocess, "run", evaluate)
    argv = ["eval-run", "--run-dir", str(tmp_path), "--task", "box_in_bin"]
    with pytest.raises(subprocess.CalledProcessError):
        eval_report.main(argv)
    assert calls == ["model_3.pt", "model_12.pt"]
    assert not (output / "model_000012.json").exists()
    summary = (output / "summary.md").read_text()
    assert "model_000003" in summary and "model_000010" in summary

    eval_report.main(argv)
    (tmp_path / "model_000010.pt").unlink()
    eval_report.main(argv)
    assert calls == ["model_3.pt", "model_12.pt", "model_12.pt"]
    assert cached.read_text() == existing
    summary = (output / "summary.md").read_text()
    assert summary.index("model_000003") < summary.index("model_000010") < summary.index("model_000012")
    assert "full_task | over_bin" in summary and "0 | 0.75 | 0.5 | 0.25 | 0 | 0.5 | 0.5 | 0 |" in summary


def test_compare_events_evaluations_and_in_progress_run(tmp_path):
    baseline, live, output = (tmp_path / name for name in ("baseline", "live", "comparison"))
    losses = "Model/wm_val_step_loss"
    tags = (
        "Model/wm_val_recent_step_loss", "Model/wm_step_loss", "Model/candidate_surrogate_only_rate",
        "Model/candidate_native_only_rate", "Model/surrogate_native_reward_mean_abs_gap",
        "Imagination/imagined_reward", "Train/would_stop_rate", "Episode_Metrics/success_rate",
        *(f"Episode_Metrics/type_{i}_success_rate" for i in range(5)), "Train/wall_seconds",
    )
    with SummaryWriter(str(baseline / "tensorboard")) as writer:
        writer.add_scalar(losses, 1.25, 999)
        writer.add_scalar(losses, 8.5, 1001)
        for tag in tags:
            writer.add_scalar(tag, .125, 1000)
        writer.add_scalar("Warmup/sim_steps", 9000, 9000)
    with SummaryWriter(str(live / "tensorboard")) as writer:
        writer.add_scalar(losses, 2.5, 1000)
    (baseline / "eval").mkdir()
    (baseline / "eval/model_001000.json").write_text(json.dumps(native_report()))
    (baseline / "model_001500.pt").touch()
    (baseline / "completion.json").write_text(json.dumps({"iteration": 2000, "wall_seconds": 7200}))

    subprocess.run([
        sys.executable, str(Path(eval_report.__file__)), "compare",
        f"A={baseline}", f"B={live}", "--out-dir", str(output),
    ], check=True)
    report = (output / "comparison.md").read_text()
    at_1000, at_1500 = report.split("## Iteration 1500")
    assert "| A | 2000 | Present | 7200 |" in report and "| B | 1000 | Pending | — |" in report
    assert "| Model/wm_val_step_loss | 1.25 | 2.5 |" in at_1000
    for tag in tags:
        assert f"| {tag} | 0.125 | — |" in at_1000
    expected = {
        "held_out/full_task/success_rate": 0, "held_out/over_bin/success_rate": .75,
        "held_out/mean_success_rate": .375, "held_out/success_rate": .5, "held_out/stop_rate": .25,
        "held_out/guard_stop_rate": "0.166667", "held_out/contact_stop_rate": "0.0833333",
        "held_out/infeasible_stop_rate": "0.0833333", "clab_seeds_1x/success_rate": 0,
        "clab_seeds_1x/stop_rate": .5, "clab_seeds_2x/success_rate": .5, "clab_seeds_2x/stop_rate": 0,
    }
    for metric, value in expected.items():
        assert f"| {metric} | {value} | — |" in at_1000
    assert "| Model/wm_val_step_loss | 8.5 | — |" in at_1500
    assert "| held_out/mean_success_rate | — | — |" in at_1500
    assert "## Iteration 2000" in report and "## Iteration 9000" not in report
    with Image.open(output / "curves.png") as curves:
        assert curves.format == "PNG" and curves.width > curves.height
        curves.verify()
