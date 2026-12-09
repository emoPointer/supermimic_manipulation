r"""Compare the sim-domain impedance expert in this checkout and CLab-kuka d3ebeeb.

From the branch root, with both projects installed in their own virtual environments:

    .venv/bin/python tests/expert_parity.py run --upstream-python ../CLab-kuka/.venv/bin/python \
        --out runs/expert-parity
    .venv/bin/python tests/expert_parity.py compare --out runs/expert-parity

The driver runs the five easy tasks, Square, MugHang and Drawer serially in a temporary directory, once per
interpreter. Each run uses per-world seeds 0..63, the deterministic expert and the native
horizon. Use --tasks to select tasks. The default device is cuda:0. CPU and smaller
batches can be selected with --device cpu --count 8 for a diagnostic run.

Each run overwrites OUT/{upstream,branch}/TASK reports, final states and logs. The
upstream rollout also writes its native replay. The saved poses cover the first eight
seeds in iiwa_link_0 (metres, wxyz), including the arm joints (radians) and full qpos.
The driver exits with status 1 for mismatched outcomes, horizons, states or models.
Floating-point differences are reported at full precision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

TASKS = ("box_in_bin", "banana", "shelf_place", "knob_turn", "door_open", "square", "mug_hang", "drawer")
SCRIPT = Path(__file__).resolve()


def model_fingerprint(model):
    """Hash compiled numeric arrays. Resolve mesh paths because MJB embeds its checkout root."""
    digest = hashlib.sha256()
    count = 0
    for name in sorted(dir(model)):
        array = getattr(model, name)
        # _sizes duplicates dimensions and includes the path buffer's byte length.
        if name in ("_sizes", "mesh_pathadr") or not isinstance(array, np.ndarray):
            continue
        if array.dtype.kind in "fiub":
            digest.update(repr((name, array.shape, array.dtype.str)).encode())
            digest.update(np.ascontiguousarray(array).tobytes())
            count += 1
    meshes = []
    for offset in model.mesh_pathadr:
        path = model.paths[offset:].split(b"\0", 1)[0].decode() if offset >= 0 else None
        if path is not None and Path(path).is_absolute():
            _, marker, relative = path.partition("/src/clab/")
            if marker:
                path = marker[1:] + relative
        meshes.append(path)
    return {
        "sha256": digest.hexdigest(),
        "arrays": count,
        "mesh_paths": meshes,
        "names_sha256": hashlib.sha256(model.names).hexdigest(),
        "options": {k: np.asarray(getattr(model.opt, k)).tolist()
                    for k in dir(model.opt) if not k.startswith("_")},
    }


def measure(role, output, task_name, count, device):
    """Run one installed implementation and snapshot the live state before closing its env."""
    import mujoco

    import clab
    from clab.control.actions import arm_term
    from clab.env.make import make_env, reset_episodes
    from clab.tasks import load_task

    task = load_task(task_name)
    seeds = list(range(count))
    dest = output / role / task_name
    dest.mkdir(parents=True, exist_ok=True)
    print(f"python={sys.executable} clab={clab.__file__} cwd={Path.cwd()}", flush=True)

    def observed_env(*args, **kwargs):
        env = make_env(*args, **kwargs)
        reset, close = env.reset, env.close

        def seeded_reset():
            # rollout() calls reset() once with a shared layout generator by default.
            env.reset = reset
            reset_episodes(env, seeds)

        def save_and_close():
            env.close = close
            try:
                arm, _ = arm_term(env).joint_state()
                poses = {name: env.scene[name].data.root_link_pose_w for name in task.entities()}
                fields = {"arm": arm, "qpos": env.sim.data.qpos, **poses}
                np.savez(dest / "final.npz", **{k: v[:8].cpu().numpy() for k, v in fields.items()})
                if role == "branch":  # the upstream rollout already writes its compiled model
                    mujoco.mj_saveModel(env.sim.mj_model, str(dest / "model.mjb"))
                print(f"completed_steps={env.common_step_counter}", flush=True)
            finally:
                close()

        if role == "upstream":
            env.reset = seeded_reset
        env.close = save_and_close
        return env

    if role == "upstream":
        from clab.data import rollout

        with patch.object(rollout, "make_env", observed_env):
            rollout.rollout(task, num_envs=count, device=device, seed=0, noise=0.0,
                            out=output / role, controller="imp")
    else:
        from clab.cli import main as cli

        with patch("clab.env.make.make_env", observed_env):
            cli(["expert", task_name, "--seeds", "0", str(count - 1),
                 "--num-envs", str(count), "--device", device])


def task_body_poses(model, final, entities):
    """Rebuild the world poses of every task body, including hinged and sliding children."""
    import mujoco

    body_ids = []
    mocap_roots = {}
    for body in range(model.nbody):
        entity = model.body(body).name.partition("/")[0]
        if entity in entities:
            body_ids.append(body)
            mocap = model.body_mocapid[body]
            if mocap >= 0:
                mocap_roots[mocap] = entity

    data = mujoco.MjData(model)
    poses = []
    for seed, qpos in enumerate(final["qpos"]):
        data.qpos[:] = qpos
        for mocap, entity in mocap_roots.items():
            root = final[entity][seed]
            data.mocap_pos[mocap] = root[:3]
            data.mocap_quat[mocap] = root[3:]
        mujoco.mj_kinematics(model, data)
        poses.append(np.concatenate((data.xpos[body_ids], data.xquat[body_ids]), axis=1))
    return np.stack(poses)


def compare(output, task):
    """Compare the native upstream score with the CLI rows and check full-horizon final state."""
    import mujoco

    from clab.tasks import load_task

    upstream, branch = (output / role / task for role in ("upstream", "branch"))
    with np.load(upstream / "rollout.npz") as replay:
        expected = replay["first_success"] > 0
        reference_steps = replay["success"].shape[0]
        dt = float(replay["dt"])
    report = json.loads((upstream / "report.json").read_text())
    log = (branch.parent / f"{task}.log").read_text()
    steps = [reference_steps, int(re.search(r"\bcompleted_steps=(\d+)", log)[1])]
    rows = re.findall(r"^seed=(\d+) success=([01]) ", log, re.MULTILINE)
    observed = {int(seed): win == "1" for seed, win in rows}
    seeds = range(len(expected))
    disagreements = [i for i in seeds if observed.get(i) != expected[i]]
    horizon = round(report["horizon_s"] / dt)
    models = [mujoco.MjModel.from_binary_path(str(dest / "model.mjb")) for dest in (upstream, branch)]
    fingerprints = [model_fingerprint(model) for model in models]
    with np.load(upstream / "final.npz") as a, np.load(branch / "final.npz") as b:
        entities = load_task(task).entities()
        fields = ("arm", "qpos", *entities)
        errors = {name: float(np.max(np.abs(a[name] - b[name]))) for name in fields}
        poses = [task_body_poses(model, final, entities) for model, final in zip(models, (a, b), strict=True)]
        delta = np.abs(poses[0] - poses[1])
        errors["task_body_position_m"] = float(delta[..., :3].max())
        errors["task_body_quat_wxyz"] = float(delta[..., 3:].max())

    print(f"{task}  steps={steps} (horizon={horizon})  successes={expected.sum()}/{sum(observed.values())} "
          f"of {len(expected)}  mismatched_seeds={disagreements}\n"
          f"  max_abs={errors}\n"
          f"  equal_model={fingerprints[0] == fingerprints[1]}  numeric_arrays={fingerprints[0]['arrays']}  "
          f"sha256={fingerprints[0]['sha256']}")
    return (
        steps == [horizon, horizon]
        and len(rows) == len(expected) and set(observed) == set(seeds) and not disagreements
        and all(error == 0.0 for error in errors.values()) and fingerprints[0] == fingerprints[1]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("run", help="run both installed environments, then compare")
    read = modes.add_parser("compare", help="compare existing runs")
    worker = modes.add_parser("measure", help="measure a single task with the current interpreter")
    for mode in (run, read, worker):
        mode.add_argument("--out", type=Path, required=True)
    for mode in (run, read):
        mode.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    for mode in (run, worker):
        mode.add_argument("--count", type=int, default=64)
        mode.add_argument("--device", default="cuda:0")
    run.add_argument("--upstream-python", type=Path, required=True)
    run.add_argument("--branch-python", type=Path, default=Path(sys.executable))
    worker.add_argument("role", choices=("upstream", "branch"))
    worker.add_argument("task", choices=TASKS)
    args = parser.parse_args()
    output = args.out.resolve()
    if args.mode == "measure":
        measure(args.role, output, args.task, args.count, args.device)
        return 0
    if args.mode == "run":
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1"}
        env.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as cwd:
            for task in args.tasks:
                for role, python in (("upstream", args.upstream_python), ("branch", args.branch_python)):
                    directory = output / role
                    directory.mkdir(parents=True, exist_ok=True)
                    log = directory / f"{task}.log"
                    print(f"Running {role} {task}, log at {log}", flush=True)
                    # Keep the venv's symlink to the interpreter intact.
                    command = [python.absolute(), SCRIPT, "measure", role, task, "--out", output,
                               "--device", args.device, "--count", str(args.count)]
                    with log.open("w") as stream:
                        subprocess.run(command, cwd=cwd, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT, check=True)
    results = [compare(output, task) for task in args.tasks]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
