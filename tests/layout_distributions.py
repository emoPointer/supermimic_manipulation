"""Compare restored and directly randomized prop poses in iiwa_link_0 (m, rad).

After `uv sync --extra dev`, run e.g.
`uv run python tests/layout_distributions.py box_in_bin banana --banks banks --samples 4096
--output runs/layouts.json` (one command). Sampling uses at most 64 simulation worlds
on --device (CPU by default). --banks uses mixed training resets for tasks with a
train.pt there, otherwise category zero. Prints per-coordinate KS distances and
writes equal-width per-prop X/Y/Z/yaw histogram counts and edges to --output,
creating its parent directory and overwriting that JSON and sibling PNG/PDF plots.
No physics is stepped.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import ks_2samp

from clab.env.make import make_env
from clab.rl.resets import ResetFromBank
from clab.tasks import load_task


def plot(result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    props = [(task, prop, entry) for task, row in result.items() for prop, entry in row["props"].items()]
    fig, axes = plt.subplots(len(props), 4, figsize=(12, 1.45 * len(props) + 1.2), squeeze=False)
    fig.subplots_adjust(left=.17, right=.98, bottom=.04, top=.93, hspace=.58, wspace=.35)
    for i, (task, prop, entry) in enumerate(props):
        for j, (name, units) in enumerate((("x", "m"), ("y", "m"), ("z", "m"), ("yaw", "rad"))):
            ax, data = axes[i, j], entry[name]
            for sample, color, line, label in (("pool", "#22639f", "-", "Reset pool"),
                                               ("live", "#be4e35", "--", "Live sampling")):
                counts = np.asarray(data[sample])
                ax.stairs(100 * counts / counts.sum(), data["edges"], color=color, lw=1.8, ls=line,
                          label=label, baseline=None)
            if i == 0:
                ax.set_title(f"{name.upper()} ({units})", loc="left", weight="bold", fontsize=11)
            if j == 0:
                ax.set_ylabel(f"{task}\n{prop}", rotation=0, ha="right", va="center", labelpad=9)
            if name == "z" and np.count_nonzero(data["pool"]) == np.count_nonzero(data["live"]) == 1:
                height = np.mean(data["edges"])
                ax.set_xticks([height], labels=[f"{height:.4f}"])
            ax.set_ylim(bottom=0)
            ax.tick_params(labelsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", frameon=False, ncols=2)
    fig.text(.17, .977, "Fraction of layouts per bin (%)", fontsize=11)
    for suffix in (".png", ".pdf"):
        fig.savefig(output.with_suffix(suffix), dpi=240)
    plt.close(fig)


def poses(env, names, ids):
    values = []
    for name in names:
        entity = env.scene[name]
        data, indices = env.sim.data, entity.data.indexing
        if entity.is_fixed_base:
            xyz = data.mocap_pos[:, indices.mocap_id].reshape(env.num_envs, 3)
            quat = data.mocap_quat[:, indices.mocap_id].reshape(env.num_envs, 4)
        else:
            xyzwxyz = data.qpos[:, indices.free_joint_q_adr]
            xyz, quat = xyzwxyz[:, :3], xyzwxyz[:, 3:]
        w, x, y, z = quat.unbind(-1)
        yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
        values.append(torch.cat((xyz, yaw[:, None]), 1)[ids])
    return torch.stack(values, 1).cpu().numpy()


def compare(task_name, device, samples, bank_dir):
    task = load_task(task_name)
    names = tuple(task.entities())
    env = make_env(task, num_envs=min(64, samples), device=device)
    bank = bank_dir / task_name / "train.pt" if bank_dir else None
    bank = bank if bank and bank.is_file() else None
    ids = torch.arange(env.num_envs, device=device)
    try:
        env.reset()
        params = dict(task=task, bank_path=bank, seed=19)
        event = ResetFromBank(SimpleNamespace(params=params), env)
        event.prepare_masked_pool(task, params["seed"])
        mask = torch.ones(len(ids), dtype=torch.bool, device=device)
        generator = torch.Generator(device=device).manual_seed(97)
        pooled, live = [], []
        count = 0
        while count < samples:
            event.maintain_masked_pool()
            event.reset_masked(env, mask)
            accepted = poses(env, names, ids[event.category == 0])
            pooled.append(accepted)
            count += len(accepted)
        for _ in range(0, samples, len(ids)):
            task.randomize(env, ids, generator)
            live.append(poses(env, names, ids))
        pairs = np.concatenate(pooled)[:samples], np.concatenate(live)[:samples]
        hist = {}
        for prop, name in enumerate(names):
            hist[name] = {}
            for axis, label in enumerate(("x", "y", "z", "yaw")):
                a, b = (row[:, prop, axis] for row in pairs)
                both = np.concatenate((a, b))
                edges = np.histogram_bin_edges(both, bins=10)
                if both.min() == both.max():
                    # Show the fixed height at millimetre scale.
                    edges = np.linspace(float(both[0]) - .001, float(both[0]) + .001, 11)
                distance = float(ks_2samp(a, b).statistic)
                hist[name][label] = dict(
                    edges=edges.tolist(), pool=np.histogram(a, edges)[0].tolist(),
                    live=np.histogram(b, edges)[0].tolist(), ks=distance,
                )
            print(task_name, name, "KS(x,y,z,yaw)", [round(d["ks"], 4) for d in hist[name].values()], flush=True)
        return dict(samples_per_arm=samples, bank=bank is not None, pooled_seed=19, live_seed=97, props=hist)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+")
    parser.add_argument("--banks", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {task: compare(task, args.device, args.samples, args.banks) for task in args.tasks}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    plot(result, args.output)
