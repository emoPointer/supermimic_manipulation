# SuperMimic for Robot Manipulation (KUKA iiwa 7)

English · [简体中文](README.zh-CN.md)

Train a 20 Hz state policy for **KUKA LBR iiwa 7 + Robotiq 2F-85** in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp).
[SuperMimic](https://arxiv.org/abs/2610.28480) learns differentiable dynamics from simulation.
[OmniReset](https://arxiv.org/abs/2603.15789) inspires the reset curriculum built from scripted experts for 15 CLab tasks.
Twelve policies have passed native FP64 joint impedance evaluation. No camera input is required.

> The earlier ARX implementation lives on `main`. After the merge, see its pre-merge history.

<table>
  <tr>
    <td align="center" width="33%"><img src="docs/media/box_in_bin.gif" width="100%" alt="Put the red box into the yellow bin"><br><code>box_in_bin</code></td>
    <td align="center" width="33%"><img src="docs/media/banana.gif" width="100%" alt="Put the banana on the red plate"><br><code>banana</code></td>
    <td align="center" width="33%"><img src="docs/media/knob_turn.gif" width="100%" alt="Turn the knob so the red mark points toward the robot"><br><code>knob_turn</code></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="docs/media/shelf_place.gif" width="100%" alt="Put the blue bowl on top of the wooden box"><br><code>shelf_place</code></td>
    <td align="center" width="33%"><img src="docs/media/door_open.gif" width="100%" alt="Open the door of the toy microwave"><br><code>door_open</code></td>
    <td align="center" width="33%"><img src="docs/media/tee_place.gif" width="100%" alt="Put the red T block into the T outline"><br><code>tee_place</code></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="docs/media/hook_pull.gif" width="100%" alt="Use the hook to pull the purple cube out from under the arch"><br><code>hook_pull</code></td>
    <td align="center" width="33%"><img src="docs/media/square.gif" width="100%" alt="Put the green square nut onto the red peg"><br><code>square</code></td>
    <td align="center" width="33%"><img src="docs/media/mug_hang.gif" width="100%" alt="Hang the red mug on the wooden mug tree"><br><code>mug_hang</code></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="docs/media/gear_mesh.gif" width="100%" alt="Put the green gear onto the pin so it meshes with the purple gear"><br><code>gear_mesh</code></td>
    <td align="center" width="33%"><img src="docs/media/drawer.gif" width="100%" alt="Put the green pod into the open drawer and push the drawer closed"><br><code>drawer</code></td>
    <td align="center" width="33%"><img src="docs/media/cup_stack.gif" width="100%" alt="Nest the red cup in the green cup, then the brown cup in the red cup"><br><code>cup_stack</code></td>
  </tr>
</table>

Each GIF shows three selected successful deterministic `full_task` episodes at 2× speed. Each starts at the same home joint pose with a different layout seed. All 36 episodes finished without a hard stop. The camera is for display only.

## Native FP64 hard-stop results

Rows use the exported actors shown above. **Held-out** pools all starts, including fresh home starts (T0, `full_task`) and expert states. **CLab** uses 100 home seeds at the standard and doubled time limits. Stops are listed as held-out / 1× / 2×. Nonfinite counts combine all three.

| Task | Iteration | Held-out | `full_task` | CLab 1× | CLab 2× | Stops | Nonfinite |
|---|---:|---:|---:|---:|---:|---:|---:|
| `box_in_bin` | 8000 | 99.61% (1275/1280) | 100.00% | 99% | 99% | 0 / 1 / 1 | 0 |
| `banana` | 8000 | 99.84% (1278/1280) | 99.22% | 100% | 100% | 2 / 0 / 0 | 0 |
| `knob_turn` | 6000 | 99.69% (1276/1280) | 100.00% | 100% | 100% | 4 / 0 / 0 | 0 |
| `shelf_place` | 3051 | 99.53% (1274/1280) | 99.22% | 99% | 99% | 2 / 1 / 1 | 0 |
| `door_open` | 6000 | 99.69% (1276/1280) | 99.61% | 100% | 100% | 4 / 0 / 0 | 0 |
| `tee_place` | 4000 | 100.00% (1792/1792) | 100.00% | 100% | 100% | 0 / 0 / 0 | 0 |
| `hook_pull` | 6000 | 99.88% (799/800) | 100.00% | 99% | 100% | 0 / 1 / 0 | 0 |
| `square` | 6000 | 95.31% (1464/1536) | 94.53% | 93% | 95% | 1 / 0 / 0 | 0 |
| `mug_hang` | 8000 | 96.42% (1481/1536) | 93.75% | 93% | 96% | 35 / 4 / 3 | 0 |
| `gear_mesh` | 8000 | 99.86% (699/700) | 99.00% | 98% | 98% | 0 / 0 / 0 | 0 |
| `drawer` | 6000 | 93.38% (747/800) | 89.00% | 87% | 90% | 5 / 0 / 1 | 0 |
| `cup_stack` | 6000 | 97.88% (1664/1700) | 91.00% | 87% | 91% | 0 / 0 / 0 | 0 |

Bank coverage varies by run. The `cup_stack` row uses all 16 bank categories plus T0. The same actor on the earlier eight-category bank scored 870/900 (96.67%), with 88% on T0 and 88% / 90% on CLab. Compare home starts when bank compositions differ.

### Control latency

A separate `knob_turn` run sampled `--control-latency 0,1` per episode. Evaluation fixed the delay at zero or one policy step.

| Delay | Iteration | Held-out | `full_task` | CLab 1× | CLab 2× | Stops | Nonfinite |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 ms | 6000 | 99.00% (495/500) | 98.00% | 99% | 99% | 5 / 1 / 1 | 0 |
| 50 ms | 6000 | 99.20% (496/500) | 97.00% | 100% | 100% | 4 / 0 / 0 | 0 |

### Remaining multi-object long-horizon tasks

`color_sort`, `sweep` and `shape_sorter` require repeated manipulation of three or four objects. Their time limits are 900, 920 and 1,600 policy steps. Physics, scripted experts, dense reset banks, offline tests and staged training are in place. None has met the full-task threshold. The next goal is a shared reverse curriculum that removes the need for hand-shaped imagination rewards.

## Approach

1. **Native simulation.** The [CLab core](src/clab/VENDORED.md) supplies physics and success predicates. Simulator rollouts compute rewards from measured state. Collection uses FP32 impedance and logs stop events. Evaluation uses FP64 and ends the affected episode on a stop. Differentiable reward approximations stay in imagined rollouts under `rl/`.
2. **Expert resets.** Collect intermediate states along scripted trajectories and validate them under native dynamics. Mixing these states with T0 lets the policy practice a release before it can reliably reach the object.
3. **Differentiable rollouts.** A single MLP with five hidden layers predicts dynamics. Differentiable forward kinematics carries gradients through 16 steps of backpropagation through time. Across the displayed checkpoints, the world model has 4.52–4.84 M parameters and the actor 3.28–3.56 M. Including the critic, each set stays below 9 M.

## Install and workflow

From the repository root on Linux, use uv with the pinned Python 3.13 environment. The checks below run on CPU. The simulation and training examples that follow target a CUDA host.

```bash
uv sync --extra dev
uv run clab tasks
uv run ruff check src tests && uv run pytest -m "not gpu"
```

### Expert and reset banks

Run four layouts, then collect separate training and held-out banks for both examples. Counts are per stored category.

```bash
uv run clab expert box_in_bin --seeds 0 3 --num-envs 4
for task in box_in_bin knob_turn; do
  mkdir -p "banks/$task"
  uv run clab resets collect --task "$task" --per-category 4000 \
    --out "banks/$task/train.pt"
  uv run clab resets collect --task "$task" --per-category 256 \
    --seed-start 1000000 --out "banks/$task/held_out.pt"
done
```

### Plan B training and native evaluation

These Bash examples use the compact model and hybrid optimizer. Run each block in order with fresh output directories. The table reports archived runs with their original banks. New collections can yield different results.

```bash
plan_b=(--wm-hidden 1024,1024,1024,1024,1024 --optimizer hybrid
        --wm-batch-size 2048 --policy-batch-size 4096 --async-overlap full
        --world-model-only-iterations 1000 --world-model-epochs 4
        --action-noise 0.1 --action-noise-after-model-phase 0.1)
uv run clab train supermimic "${plan_b[@]}" --task box_in_bin \
  --num-envs 4096 --iterations 8000 --reset-bank banks/box_in_bin/train.pt \
  --output runs/box
uv run clab eval policy --task box_in_bin --checkpoint runs/box/model_008000.pt \
  --bank banks/box_in_bin/held_out.pt --episodes-per-category 256 \
  --clab-seeds 100 --output runs/box/eval/model_008000.json
```

In the same shell, train with random delay and evaluate each fixed delay separately.

```bash
uv run clab train supermimic "${plan_b[@]}" --task knob_turn \
  --num-envs 2048 --iterations 6000 --reset-bank banks/knob_turn/train.pt \
  --control-latency 0,1 --stagger-resets --exploration-fraction 0.1 \
  --exploration-steps 16 --reset-start-fraction 0.25 --output runs/knob
for delay in 0 1; do
  uv run clab eval policy --task knob_turn --checkpoint runs/knob/model_006000.pt \
    --bank banks/knob_turn/held_out.pt --episodes-per-category 100 \
    --clab-seeds 100 --control-latency "$delay" \
    --output "runs/knob/eval/model_006000_lat${delay}.json"
done
```

## Task specifications

Actor and critic widths are input dimensions. Bank counts come from `categories_for` and exclude T0. They describe current collectors. Archived evaluations may use earlier banks.

| Task | Goal | Limit (s) | Actor | Critic | Bank categories | Status |
|---|---|---:|---:|---:|---:|---|
| `box_in_bin` | Put the red box into the yellow bin | 20 | 255 | 505 | 5 | Passed |
| `banana` | Put the banana on the red plate | 32 | 255 | 562 | 5 | Passed |
| `knob_turn` | Turn the knob so the red mark points toward the robot | 19 | 255 | 489 | 5 | Passed |
| `shelf_place` | Put the blue bowl on top of the wooden box | 20 | 255 | 610 | 5 | Passed |
| `door_open` | Open the door of the toy microwave | 20 | 255 | 519 | 5 | Passed |
| `tee_place` | Put the red T block into the T outline | 25 | 255 | 493 | 6 | Passed |
| `hook_pull` | Use the hook to pull the purple cube out from under the arch | 32 | 390 | 692 | 7 | Passed |
| `square` | Put the green square nut onto the red peg | 20 | 255 | 508 | 6 | Passed |
| `mug_hang` | Hang the red mug on the wooden mug tree | 24 | 270 | 607 | 5 | Passed |
| `gear_mesh` | Put the green gear onto the pin so it meshes with the purple gear | 24 | 270 | 706 | 6 | Passed |
| `drawer` | Put the green pod into the open drawer and push the drawer closed | 60 | 278 | 557 | 10 | Passed |
| `cup_stack` | Nest the red cup in the green cup, then the brown cup in the red cup | 40 | 390 | 909 | 16 | Passed |
| `color_sort` | Put each cube into the tray of its color | 45 | 525 | 873 | 20 | In progress |
| `sweep` | Pick up the broom and sweep the three green cubes into the square | 46 | 525 | 841 | 26 | In progress |
| `shape_sorter` | Insert all four blocks into their matching holes in the shape sorter | 80 | 525 | 991 | 29 | In progress |

## Repository guide

```text
src/clab/
├── cell/                 # Cell and robot assets
├── control/              # Impedance controller
├── env/                  # Task and scene construction
├── tasks/                # Native tasks and assets
├── expert.py             # Scripted expert primitives
├── eval/                 # Episode dynamics
├── rl/                   # Observations, reset banks and kinematics
│   └── tasks/            # Measurements and imagined dynamics
├── algorithms/
│   └── supermimic/       # Networks and training loop
└── cli/                  # Command entry points
```

- [KUKA port](docs/kuka_port.md) and [task design](docs/kuka_tasks.md)
- [SuperMimic algorithm](docs/supermimic.md) and [historical workflow](docs/workflow.md). Use the commands above for the current CLI.

## Citation

Please cite this repository and the two papers below.

```bibtex
@misc{zhou2026supermimicmanipulation,
  author = {Zhou, Zhiqiang},
  title = {{SuperMimic for Robot Manipulation}},
  year = {2026}
}
```

## References

- [SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model](https://arxiv.org/abs/2610.28480) · [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)
- [OmniReset: Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning](https://arxiv.org/abs/2603.15789)
- [CLab](src/clab/VENDORED.md) · [mjlab](https://github.com/mujocolab/mjlab)

## License

[MIT](LICENSE). Third-party code and models retain their own terms, including [CLab](src/clab/LICENCE.CLab), [supermimic_vibed](src/clab/algorithms/supermimic/REFERENCE_LICENSE), [iiwa](src/clab/cell/assets/lbr_iiwa7_r800/LICENSE) and [2F-85](src/clab/cell/assets/robotiq_2f85/LICENSE).
