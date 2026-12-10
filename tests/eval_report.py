"""Evaluate saved KUKA actors and compare native outcomes with E1/E2 training scalars.

After `uv sync --extra dev`, run from the checkout root:

    uv run python tests/eval_report.py eval-run --run-dir runs/e1b --task box_in_bin
    uv run python tests/eval_report.py compare E1-A=runs/e1a E1-B=runs/e1b --out-dir runs/e1

eval-run reads model_*.pt and the held-out bank, creates one JSON per checkpoint in
<run-dir>/eval and updates summary.md. --episodes-per-category and --clab-seeds set
the two sample sizes. compare reads the runs' TensorBoard logs, evaluations and optional
completion records. It replaces comparison.md and curves.png in --out-dir. Rates are
fractions of episodes or transitions, time is in seconds, and steps are training iterations.
Use --device cpu --cuda-graph-mode auto for CPU evaluation. --eval-step controls the
comparison interval (1,000 iterations by default). Actual checkpoints are always included.
"""

import argparse
import json
import subprocess
import sys
from bisect import bisect_right
from dataclasses import dataclass
from operator import itemgetter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

SCALAR_TAGS = (
    "Model/wm_val_step_loss",
    "Model/wm_val_recent_step_loss",
    "Model/wm_step_loss",
    "Model/candidate_surrogate_only_rate",
    "Model/candidate_native_only_rate",
    "Model/surrogate_native_reward_mean_abs_gap",
    "Imagination/imagined_reward",
    "Train/would_stop_rate",
    "Episode_Metrics/success_rate",
    *(f"Episode_Metrics/type_{i}_success_rate" for i in range(5)),
    "Train/wall_seconds",
)

STOP_CAUSES = ("guard", "contact", "infeasible")
PROTOCOLS = ("clab_seeds_1x", "clab_seeds_2x")
EVAL_TAGS = (
    "held_out/mean_success_rate",
    "held_out/success_rate",
    "held_out/stop_rate",
    *(f"held_out/{cause}_stop_rate" for cause in STOP_CAUSES),
    *(f"{protocol}/{rate}" for protocol in PROTOCOLS for rate in ("success_rate", "stop_rate")),
)


def model_step(path):
    return int(path.stem.removeprefix("model_"))


def checkpoints_in(directory):
    return sorted((p for p in directory.iterdir() if p.match("model_*.pt")), key=model_step)


def evaluation_metrics(report):
    held = report["held_out"]
    values = {f"held_out/{name}/success_rate": row["success_rate"] for name, row in held.items()}
    values["held_out/mean_success_rate"] = mean(values.values())
    total = sum(row["episodes"] for row in held.values())
    counts = {"success_rate": "successes", "stop_rate": "stops"}
    counts.update({f"{cause}_stop_rate": f"{cause}_stops" for cause in STOP_CAUSES})
    for rate, count in counts.items():
        values[f"held_out/{rate}"] = sum(row[count] for row in held.values()) / total
    for protocol in PROTOCOLS:
        if protocol in report:
            for rate in ("success_rate", "stop_rate"):
                values[f"{protocol}/{rate}"] = report[protocol][rate]
    return values


def display_value(value):
    return "—" if value is None else f"{value:.6g}"


def markdown_row(cells):
    return "| " + " | ".join(str(cell) for cell in cells) + " |"


def write_summary(task, out_dir, reports):
    columns = {
        f"held_out/{category}/success_rate": category
        for report in reports.values() for category in report["held_out"]
    }
    columns.update({
        "held_out/success_rate": "Held-out success",
        "held_out/stop_rate": "Held-out stop",
        "clab_seeds_1x/success_rate": "CLab 1× success",
        "clab_seeds_1x/stop_rate": "CLab 1× stop",
        "clab_seeds_2x/success_rate": "CLab 2× success",
        "clab_seeds_2x/stop_rate": "CLab 2× stop",
    })
    lines = [
        f"# {task} checkpoint evaluation",
        "",
        "Category columns show native success. All rates are fractions of episodes.",
        "",
        markdown_row(["Checkpoint", *columns.values()]),
        markdown_row(["---", *["---:"] * len(columns)]),
    ]
    for path in sorted(reports, key=model_step):
        metrics = evaluation_metrics(reports[path])
        values = [display_value(metrics.get(key)) for key in columns]
        lines.append(markdown_row([f"[{path.stem}]({path.name})", *values]))
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


def run_evaluations(args):
    bank = args.bank or Path("banks") / args.task / "held_out.pt"
    out_dir = args.out_dir or args.run_dir / "eval"
    checkpoints = checkpoints_in(args.run_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reports = {path: json.loads(path.read_text()) for path in out_dir.glob("model_*.json")}
    write_summary(args.task, out_dir, reports)
    for checkpoint in checkpoints:
        path = out_dir / f"model_{model_step(checkpoint):06d}.json"
        if path in reports:
            continue
        # Publish a result only after the child exits successfully so an interruption is resumable.
        with TemporaryDirectory(dir=out_dir) as staging:
            output = Path(staging) / path.name
            subprocess.run([
                sys.executable, "-m", "clab.cli", "eval", "policy",
                "--task", args.task, "--checkpoint", str(checkpoint), "--bank", str(bank),
                "--episodes-per-category", str(args.episodes_per_category),
                "--clab-seeds", str(args.clab_seeds), "--num-envs", str(args.num_envs),
                "--device", args.device, "--cuda-graph-mode", args.cuda_graph_mode,
                "--output", str(output),
            ], check=True)
            reports[path] = json.loads(output.read_text())
            output.replace(path)
        write_summary(args.task, out_dir, reports)


@dataclass
class Run:
    label: str
    scalars: dict[str, list[tuple[int, float]]]
    evaluations: dict[int, dict[str, float]]
    completion: dict | None
    steps: list[int]


def read_run(label, directory, interval):
    steps = {model_step(path) for path in checkpoints_in(directory)}
    evaluations = {
        model_step(path): evaluation_metrics(json.loads(path.read_text()))
        for path in sorted((directory / "eval").glob("model_*.json"), key=model_step)
    }
    steps.update(evaluations)
    scalars = {}
    logs = directory / "tensorboard"
    if logs.is_dir():
        events = EventAccumulator(str(logs), size_guidance={"scalars": 0})
        events.Reload()
        for tag in events.Tags()["scalars"]:
            if tag in SCALAR_TAGS:
                points = [(point.step, point.value) for point in events.Scalars(tag)]
                scalars[tag] = sorted(points, key=itemgetter(0))
        if scalars:
            steps.add(max(points[-1][0] for points in scalars.values()))

    completion_file = directory / "completion.json"
    completion = json.loads(completion_file.read_text()) if completion_file.is_file() else None
    if completion:
        steps.add(completion["iteration"])
    steps.update(range(interval, max(steps, default=0) + 1, interval))
    return Run(label, scalars, evaluations, completion, sorted(steps))


def values_at(run, step):
    if not run.steps or step > run.steps[-1]:
        return {}
    values = run.evaluations.get(step, {}).copy()
    for tag, points in run.scalars.items():
        index = bisect_right(points, step, key=itemgetter(0))
        if index:
            values[tag] = points[index - 1][1]
    return values


def comparison_markdown(runs):
    lines = [
        "# E1/E2 comparison", "",
        "| Run | Latest iteration | Completion record | Completion wall time (s) |",
        "| --- | ---: | --- | ---: |",
    ]
    for run in runs:
        completion = run.completion
        lines.append(markdown_row([
            run.label, run.steps[-1] if run.steps else "—",
            "Present" if completion else "Pending",
            display_value(completion["wall_seconds"] if completion else None),
        ]))
    lines.extend([
        "", "TensorBoard values use the latest sample at or before the iteration. Evaluation "
        "values use the checkpoint at that exact iteration. A dash means no measurement is available.",
        "", "Rates are fractions. Held-out mean success weights each reset category equally. "
        "Held-out success and stop rates pool episode counts across categories. "
        "A stop can have multiple causes.",
    ])
    eval_tags = dict.fromkeys(tag for run in runs for row in run.evaluations.values() for tag in row)
    eval_tags.update(dict.fromkeys(EVAL_TAGS))
    for step in sorted({step for run in runs for step in run.steps}):
        rows = [values_at(run, step) for run in runs]
        lines.extend([
            "", f"## Iteration {step}", "",
            markdown_row(["Metric", *(run.label for run in runs)]),
            markdown_row(["---", *["---:"] * len(runs)]),
        ])
        for tag in (*eval_tags, *SCALAR_TAGS):
            lines.append(markdown_row([tag, *(display_value(row.get(tag)) for row in rows)]))
    return "\n".join(lines) + "\n"


def plot_curves(runs, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    panels = (
        ("World-model validation", "Step loss", "Model/wm_val_step_loss"),
        ("Collection success", "Fraction of episodes", "Episode_Metrics/success_rate"),
        ("Held-out mean success", "Fraction of episodes", "held_out/mean_success_rate"),
        ("Collection would-stop", "Fraction of episodes", "Train/would_stop_rate"),
        ("Surrogate-only candidate", "Fraction of transitions", "Model/candidate_surrogate_only_rate"),
        ("Native-only candidate", "Fraction of transitions", "Model/candidate_native_only_rate"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), layout="constrained")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for ax, (title, units, tag) in zip(axes.flat, panels, strict=True):
        for index, run in enumerate(runs):
            if tag == "held_out/mean_success_rate":
                points = [(step, row[tag]) for step, row in run.evaluations.items()]
            else:
                points = run.scalars.get(tag, [])
            if points:
                steps, values = zip(*points, strict=True)
                marker = "o" if len(points) == 1 or tag == "held_out/mean_success_rate" else None
                ax.plot(steps, values, marker=marker, ms=4, color=colors[index % len(colors)])
        ax.set(title=title, xlabel="Training iteration", ylabel=units)
        if not ax.lines:
            ax.text(.5, .5, "Awaiting measurements", ha="center", va="center", transform=ax.transAxes)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Line2D([], [], color=colors[i % len(colors)], label=run.label)
               for i, run in enumerate(runs)]
    fig.legend(handles=handles, loc="outside upper center", ncols=min(len(runs), 5), frameon=False)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def compare(args):
    runs = []
    for entry in args.runs:
        label, directory = entry.split("=", 1)
        runs.append(read_run(label, Path(directory), args.eval_step))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "comparison.md").write_text(comparison_markdown(runs))
    plot_curves(runs, args.out_dir / "curves.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    evaluate = commands.add_parser("eval-run", help="Evaluate saved actors and resume completed JSONs")
    evaluate.add_argument("--run-dir", type=Path, required=True)
    evaluate.add_argument("--task", required=True)
    evaluate.add_argument("--bank", type=Path, help="default: banks/<task>/held_out.pt")
    evaluate.add_argument("--episodes-per-category", type=int, default=256)
    evaluate.add_argument("--clab-seeds", type=int, default=100)
    evaluate.add_argument("--num-envs", type=int, default=128)
    evaluate.add_argument("--device", default="cuda:0")
    evaluate.add_argument("--cuda-graph-mode", choices=("auto", "plain", "substeps"), default="substeps")
    evaluate.add_argument("--out-dir", type=Path, help="default: <run-dir>/eval")
    evaluate.set_defaults(func=run_evaluations)
    comparison = commands.add_parser("compare", help="Compare E1/E2 training and evaluation results")
    comparison.add_argument("runs", metavar="LABEL=RUN_DIR", nargs="+")
    comparison.add_argument("--out-dir", type=Path, required=True)
    comparison.add_argument("--eval-step", type=int, default=1000, help="comparison interval in iterations")
    comparison.set_defaults(func=compare)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
