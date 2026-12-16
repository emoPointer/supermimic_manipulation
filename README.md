# SuperMimic for Robot Manipulation (KUKA iiwa 7)

English · [简体中文](README.zh-CN.md)

State-based manipulation policies (20 Hz, no camera input) for **KUKA LBR iiwa 7 + Robotiq 2F-85** in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp). This repository adapts [SuperMimic](https://arxiv.org/abs/2610.28480) (policy optimization through a learned differentiable world model) with [OmniReset](https://arxiv.org/abs/2603.15789)-style expert reset curricula across 15 scripted manipulation tasks. Twelve tasks pass native FP64 joint impedance evaluation.

> The earlier ARX5 implementation lives on `main` (and its pre-merge history).

<table>
  <tr>
    <td align="center" width="33%"><img src="docs/media/box_in_bin.gif" width="100%" alt="box_in_bin"><br><code>box_in_bin</code></td>
    <td align="center" width="33%"><img src="docs/media/banana.gif" width="100%" alt="banana"><br><code>banana</code></td>
    <td align="center" width="33%"><img src="docs/media/knob_turn.gif" width="100%" alt="knob_turn"><br><code>knob_turn</code></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="docs/media/shelf_place.gif" width="100%" alt="shelf_place"><br><code>shelf_place</code></td>
    <td align="center" width="33%"><img src="docs/media/door_open.gif" width="100%" alt="door_open"><br><code>door_open</code></td>
    <td align="center" width="33%"><img src="docs/media/tee_place.gif" width="100%" alt="tee_place"><br><code>tee_place</code></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="docs/media/hook_pull.gif" width="100%" alt="hook_pull"><br><code>hook_pull</code></td>
    <td align="center" width="33%"><img src="docs/media/square.gif" width="100%" alt="square"><br><code>square</code></td>
    <td align="center" width="33%"><img src="docs/media/mug_hang.gif" width="100%" alt="mug_hang"><br><code>mug_hang</code></td>
  </tr>
  <tr>
    <td align="center" width="33%"><img src="docs/media/gear_mesh.gif" width="100%" alt="gear_mesh"><br><code>gear_mesh</code></td>
    <td align="center" width="33%"><img src="docs/media/drawer.gif" width="100%" alt="drawer"><br><code>drawer</code></td>
    <td align="center" width="33%"><img src="docs/media/cup_stack.gif" width="100%" alt="cup_stack"><br><code>cup_stack</code></td>
  </tr>
</table>

Each clip shows three deterministic `full_task` episodes from the fixed home pose on distinct layout seeds (2× speed, 0 hard stops; camera is for display only).

## Results

Deterministic exported actors evaluated under native FP64 joint impedance control with hard stops enabled (**0 nonfinite episodes across all runs**). **Held-out** pools all held-out reset categories plus `full_task` (100–256 episodes per category); **1× / 2×** evaluates 100 unseen home-pose seeds at standard and doubled time limits.

| Task | Held-out | `full_task` | 1× / 2× |
|---|---:|---:|---:|
| `box_in_bin` | **99.61%** | 100.00% | 99% / 99% |
| `banana` | **99.84%** | 99.22% | 100% / 100% |
| `knob_turn` | **99.69%** | 100.00% | 100% / 100% |
| `shelf_place` | **99.53%** | 99.22% | 99% / 99% |
| `door_open` | **99.69%** | 99.61% | 100% / 100% |
| `tee_place` | **100.00%** | 100.00% | 100% / 100% |
| `hook_pull` | **99.88%** | 100.00% | 99% / 100% |
| `square` | **95.31%** | 94.53% | 93% / 95% |
| `mug_hang` | **96.42%** | 93.75% | 93% / 96% |
| `gear_mesh` | **99.86%** | 99.00% | 98% / 98% |
| `drawer` | **93.38%** | 89.00% | 87% / 90% |
| `cup_stack` | **97.88%** | 91.00% | 87% / 91% |

- **Control latency:** A `knob_turn` policy trained with `--control-latency 0,1` achieves **99.00%** (0 ms; 1×/2× `99% / 99%`) and **99.20%** (50 ms; 1×/2× `100% / 100%`) with 0 nonfinite episodes.
- **Not yet solved:** Three multi-object long-horizon tasks (`color_sort`, `sweep`, `shape_sorter`) have physics, scripted experts and reset banks in place, but have not yet reached the full-task threshold (see [Limitations](#limitations)).

## Approach

SuperMimic was introduced for humanoid motion tracking, where dense step-wise tracking rewards are available everywhere. Robotic manipulation differs sharply: the decisive reward is a sparse, contact-dependent success test (object supported, released and at rest for 0.5 s), and complete tasks are far longer than the 16-step imagination horizon. Our adaptation has four components:

1. **Expert reset states that cut the horizon (OmniReset).** For each task, we collect physically validated intermediate start states along scripted expert trajectories (approach, pre-grasp, grasped, lifted, over target, lowered/inserted, etc.) and mix them with home-pose starts (`full_task`). Later categories place the sparse `+10` terminal event within reach of 16-step imagined rollouts, allowing the critic to propagate value backward to the full task.
2. **A compact world model of physical state only.** Rather than predicting pixels or rewards, a single 5-layer MLP world model (4.5–4.8 M parameters) predicts increments of the robot joints, controller setpoints, gripper state and object poses/velocities conditioned on episode-randomized physical context. Actor observations inside imagination are reconstructed from predicted states via differentiable forward kinematics, matching real simulator observations to ~1e-6.
3. **Analytic rewards and differentiable success tests.** Rewards are computed analytically from imagined physical states rather than learned by a reward network. Contact-based native predicates (such as finger release and object support) are approximated geometrically in imagination with hard forward thresholds and smooth straight-through gradients, while the 0.5 s hold window is tracked by an analytic counter.
4. **Imagination-only shaping with a strict native boundary.** Where native rewards are flat across long motions or fail to incentivize releasing after placement, imagination adds smooth guidance and release/safety terms. These shaping terms exist strictly inside imagined rollouts under `src/clab/rl/`; real data collection, logged returns and all FP64 hard-stop evaluations use the unmodified native task and controller.

Each iteration collects 10,240 real transitions with exploration noise, fits the world model on 8-step open-loop windows (4 epochs), rolls out 16 steps in imagination from replayed and reset starts (`--reset-start-fraction 0.25`), optimizes the actor (3.3–3.6 M parameters; < 9 M total with world model and critic) by backpropagation through time against the imagined return plus TD(λ) critic bootstrap, and updates the critic with a hybrid optimizer (Muon + Adam).

## Limitations

Scaling from 5 single-object tasks to 15 diverse manipulation tasks exposed several structural limitations of the current pipeline:

- **Heavy task-specific imagination engineering.** Because imagination runs for only 16 steps without native contact physics, intricate contact/release transitions still require substantial per-task geometric surrogates and hand-tuned shaping terms under `src/clab/rl/tasks/`. This does not scale cleanly to arbitrary new tasks.
- **Short imagination horizon on multi-object long-horizon tasks.** The 12 solved tasks are single-object or fixed two-object sequences (100–350 steps), where adjacent reset categories sit roughly 10–25 steps apart. In contrast, the 3 unsolved multi-object cyclic tasks (`color_sort`, `sweep`, `shape_sorter`, 900–1,600 steps) contain single-stage transport spans of 50–150 steps: over 99% of 16-step imagined rollouts never reach the `+10` terminal reward and depend almost entirely on critic extrapolation.
- **Critic bootstrap inflation vs. long-range value truncation.** When imagined rollouts rarely terminate, an unconstrained critic tail can grow to 70%–90%+ of the policy objective, overriding physical action gradients and inducing hovering/holding reward hacking near completion. Tightening the bootstrap cap eliminates reward hacking mathematically, but overly tight caps flatten value propagation across multi-round stages.
- **Shared-network gradient interference under uniform multi-category resets.** Expanding reset banks to 20–29 uniformly sampled categories creates severe gradient imbalance: most categories incentivize keeping the gripper closed during grasp/transport, while terminal release categories occupy only 3%–5% of starts. Under shared actor updates, closing gradients can overwhelm opening gradients and collapse late-stage release unless carefully rebalanced—pointing toward adaptive reverse curricula rather than uniform sampling.
- **Privileged state and scripted expert dependency.** Policies consume low-dimensional simulator state (no vision), and reset banks rely on scripted experts in simulation. In addition, training with a compact world model can still exhibit seed and checkpoint sensitivity on tight-tolerance contact tasks, and resuming from a checkpoint refills the replay buffer rather than restoring it exactly.

## Quick Start

Requires Linux, [uv](https://docs.astral.sh/uv/) (Python 3.13), and an NVIDIA GPU for simulation/training.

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
