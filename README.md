# SuperMimic for Robot Manipulation (KUKA iiwa 7)

English · [简体中文](README.zh-CN.md)

State-based manipulation policies (20 Hz, no vision) for **KUKA LBR iiwa 7 + Robotiq 2F-85** in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp). This repository adapts [SuperMimic](https://arxiv.org/abs/2610.28480) (policy optimization through a learned differentiable world model) with [OmniReset](https://arxiv.org/abs/2603.15789)-style expert reset curricula across 15 scripted manipulation tasks. Twelve tasks pass native FP64 joint impedance evaluation.

> The earlier ARX5 implementation lives on `main` (and its pre-merge history).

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

Each GIF shows three deterministic `full_task` rollouts from the fixed home pose on distinct layout seeds (2× speed, 0 hard stops; camera is for visualization only).

## Results

Evaluated with the exported deterministic actors under native FP64 joint impedance control with hard stops enabled (**0 nonfinite episodes across all runs**). **Held-out** pools all held-out reset categories plus `full_task`; **1× / 2×** evaluates 100 unseen home-pose seeds at standard and doubled time limits.

| Task | Iter | Held-out | `full_task` | 1× / 2× |
|---|---:|---:|---:|---:|
| `box_in_bin` | 8,000 | **99.61%** (1275/1280) | 100.00% | 99% / 99% |
| `banana` | 8,000 | **99.84%** (1278/1280) | 99.22% | 100% / 100% |
| `knob_turn` | 6,000 | **99.69%** (1276/1280) | 100.00% | 100% / 100% |
| `shelf_place` | 3,051 | **99.53%** (1274/1280) | 99.22% | 99% / 99% |
| `door_open` | 6,000 | **99.69%** (1276/1280) | 99.61% | 100% / 100% |
| `tee_place` | 4,000 | **100.00%** (1792/1792) | 100.00% | 100% / 100% |
| `hook_pull` | 6,000 | **99.88%** (799/800) | 100.00% | 99% / 100% |
| `square` | 6,000 | **95.31%** (1464/1536) | 94.53% | 93% / 95% |
| `mug_hang` | 8,000 | **96.42%** (1481/1536) | 93.75% | 93% / 96% |
| `gear_mesh` | 8,000 | **99.86%** (699/700) | 99.00% | 98% / 98% |
| `drawer` | 6,000 | **93.38%** (747/800) | 89.00% | 87% / 90% |
| `cup_stack` | 6,000 | **97.88%** (1664/1700) | 91.00% | 87% / 91% |

- **Control latency:** A `knob_turn` policy trained with `--control-latency 0,1` scores **99.00%** (0 ms; 1×/2× `99% / 99%`) and **99.20%** (50 ms; 1×/2× `100% / 100%`) at 6,000 iterations with 0 nonfinite episodes.
- **In progress:** Three multi-object long-horizon tasks (`color_sort`, `sweep`, `shape_sorter`, 900–1,600 steps) have physics, scripted experts and reset banks ready, and will be tackled next with a unified reverse-curriculum framework.

## Method

- **Native simulation & isolated shaping:** Real collection and evaluation use unmodified native physics, rewards and success predicates; differentiable reward surrogates live solely inside imagined rollouts under `src/clab/rl/`.
- **Expert reset curriculum:** Intermediate states along scripted trajectories are validated under native dynamics and mixed with home-pose starts (`full_task`) so short rollouts reach sparse terminal success.
- **Compact differentiable world model:** A 5-layer MLP world model (4.5–4.8 M params) paired with differentiable forward kinematics backpropagates 16-step imagined returns to a 3.3–3.6 M actor (< 9 M total including critic).

## Quick Start

Requires Linux, [uv](https://docs.astral.sh/uv/) (Python 3.13) and an NVIDIA GPU for simulation/training.

```bash
# 1. Install and run CPU tests
uv sync --extra dev
uv run ruff check src tests && uv run pytest -m "not gpu"

# 2. Collect training and held-out reset banks
uv run clab resets collect --task box_in_bin --per-category 4000 --out banks/box_in_bin/train.pt
uv run clab resets collect --task box_in_bin --per-category 256 --seed-start 1000000 \
  --out banks/box_in_bin/held_out.pt

# 3. Train with SuperMimic (add --control-latency 0,1 for latency randomization)
uv run clab train supermimic --task box_in_bin --reset-bank banks/box_in_bin/train.pt \
  --num-envs 4096 --iterations 8000 --optimizer hybrid \
  --wm-hidden 1024,1024,1024,1024,1024 --wm-batch-size 2048 --policy-batch-size 4096 \
  --world-model-only-iterations 1000 --world-model-epochs 4 --async-overlap full \
  --action-noise 0.1 --action-noise-after-model-phase 0.1 --output runs/box

# 4. Native FP64 hard-stop evaluation
uv run clab eval policy --task box_in_bin --checkpoint runs/box/model_008000.pt \
  --bank banks/box_in_bin/held_out.pt --episodes-per-category 256 \
  --clab-seeds 100 --output runs/box/eval/model_008000.json
```

See [docs/supermimic.md](docs/supermimic.md) and [docs/kuka_tasks.md](docs/kuka_tasks.md) for algorithm and task details.

## Citation

If you use this repository in your work, please cite it alongside the SuperMimic and OmniReset papers below:

```bibtex
@misc{zhou2026supermimicmanipulation,
  author = {Zhou, Zhiqiang},
  title  = {{SuperMimic for Robot Manipulation}},
  year   = {2026},
  url    = {https://github.com/emoPointer/supermimic_manipulation},
}
```

## References

This is an independent adaptation; it is not affiliated with the authors of either paper and does not reproduce their experiments.

- **SuperMimic.** Q. Liao, Y. Shao, J. Long, K. Zakka, R. Horowitz, P. Abbeel, and K. Sreenath.
  *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model.*
  [arXiv:2610.28480](https://arxiv.org/abs/2610.28480), 2026.
  The algorithm implementation adapts [zita-ch/supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (MIT; license kept in `src/clab/algorithms/supermimic/REFERENCE_LICENSE`).
- **OmniReset.** P. Yin, T. Westenbroek, Z. Zhang, J. Tran, I. Dagnino, E. Shilamkar,
  N. Mbiziwo-Tiapo, S. Bagaria, X. Liu, G. Mullins, A. Kolobov, and A. Gupta.
  *Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning.* ICLR 2026.
  [arXiv:2603.15789](https://arxiv.org/abs/2603.15789) ·
  [project page](https://weirdlabuw.github.io/omnireset/) ·
  [UW-Lab/UWLab](https://github.com/UW-Lab/UWLab).

```bibtex
@article{liao2026supermimic,
  title   = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author  = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and
             Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  journal = {arXiv preprint arXiv:2610.28480},
  year    = {2026},
}

@inproceedings{yin2026emergent,
  title     = {Emergent Dexterity via Diverse Resets and Large-Scale Reinforcement Learning},
  author    = {Yin, Patrick and Westenbroek, Tyler and Zhang, Zhengyu and Tran, Joshua and
               Dagnino, Ignacio and Shilamkar, Eeshani and Mbiziwo-Tiapo, Numfor and
               Bagaria, Simran and Liu, Xinlei and Mullins, Galen and Kolobov, Andrey and
               Gupta, Abhishek},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://arxiv.org/abs/2603.15789},
}
```

## License

Released under the [MIT License](LICENSE). Third-party code and robot models retain their respective licenses: [supermimic_vibed](src/clab/algorithms/supermimic/REFERENCE_LICENSE), [iiwa 7](src/clab/cell/assets/lbr_iiwa7_r800/LICENSE), and [Robotiq 2F-85](src/clab/cell/assets/robotiq_2f85/LICENSE).
