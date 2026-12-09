# KUKA development log

## 2026-12-10 · WP0 simulation core

Replaced the ARX5 cell and task code with CLab's iiwa 7 cell, native impedance
controller and 15 task packages. `git -C ../CLab-kuka rev-parse HEAD` returned
`d3ebeebba22d80ebd3704b771d8871905f7f08ff` on `kuka-benchmark`.
Of 387 vendored files, 382 have the upstream Git blob ID. The five source
differences and both unresolved PPO imports are listed in [VENDORED.md](../src/clab/VENDORED.md).

`uv sync --extra dev` installed the branch environment. `uv run clab tasks`
listed five tasks in each of three tiers. `uv run ruff check src tests` passed,
and `uv run pytest -m "not gpu"` passed 53 tests, including the CLI and float32
impedance regressions. A sourced ROS shell exposed
two unrelated launch-test plugins from a different Python installation. The
pytest configuration excludes those plugins so the documented command runs in
that shell as well. A wheel build included all 419 package files, with every
archived file matching its source bytes.

The manual acceptance harness is `tests/expert_parity.py`. It seeds the upstream
`clab.data.rollout.rollout` with `reset_episodes` and compares its results with the
branch's `clab expert` command through the last policy step. The two interpreters
run from outside both checkouts. MuJoCo embeds absolute mesh filenames in the MJB.
The comparison hashes 467 numeric arrays and compares decoded mesh filenames,
model object names and solver options separately. The raw offset and buffer-size
fields depend on the checkout path length.

The float32 control hook landed after the first measurements. The upstream references
were reused and branch episodes were rerun with the new float64 default. Both
precision settings produced finite `(2, 7)` joint commands and finite plant state
after a two-world CPU simulation step. For the public CLI smoke test,
`uv run clab expert box_in_bin --seeds 7 7 --num-envs 1 --device cpu` reported
success and minimum TCP, body-floor and fingertip-floor margins of 0.024948 m,
0.114824 m and 0.056446 m.

### Full-horizon parity

`.venv/bin/python tests/expert_parity.py compare --out runs/wp0/cpu` returned 0.
Across all eight tasks and seeds 0 through 7, both packages succeeded in every
episode. The maximum absolute difference was 0.0 in all seven arm joints, full
`qpos`, every object and fixture root pose, and the positions and orientations of
the articulated task bodies reconstructed from the final states.

`.venv/bin/python tests/expert_parity.py compare --out runs/wp0` compared 64
GPU worlds per task on the RTX 4090. All 512 per-seed outcomes and all eight
compiled-model fingerprints matched. Both packages completed each horizon with
zero impedance stops. The strict comparator returned 1 for nonzero final-state
differences on GPU. The maxima below use seeds 0 through 7. Position differences
are metres and orientation differences are absolute wxyz quaternion components.
The SHA-256 column abbreviates the digest of the 467 compared numeric arrays.

| Task | Steps | Upstream successes | Branch successes | GPU arm max (rad) | GPU task body position max (m) | GPU task body orientation max | Model SHA-256 prefix |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| box_in_bin | 400 | 64 | 64 | 3.42e-5 | 4.99e-5 | 5.94e-4 | `a2ff937300a5` |
| banana | 640 | 64 | 64 | 2.38e-4 | 2.77e-4 | 3.36e-3 | `cff9d23ba777` |
| shelf_place | 400 | 64 | 64 | 1.92e-4 | 1.09e-4 | 1.99e-3 | `449b6b8dce3f` |
| knob_turn | 380 | 64 | 64 | 5.81e-6 | 0 | 1.87e-5 | `351aaecb8742` |
| door_open | 400 | 64 | 64 | 3.11e-5 | 0 | 2.02e-5 | `1c3b8cfa34fd` |
| square | 400 | 64 | 64 | 1.54e-4 | 5.12e-5 | 3.61e-4 | `8d07e5dcc998` |
| mug_hang | 480 | 62 | 62 | 9.40e-4 | 3.88e-3 | 1.17e-1 | `cc1fbc89a73f` |
| drawer | 1200 | 64 | 64 | 1.12e-4 | 3.99e-3 | 2.69e-2 | `e0a141f9d4cc` |

The two failed episodes were `mug_hang` seeds 18 and 22 in both packages.
Upstream documents run-to-run GPU differences from atomic constraint-row
allocation in MuJoCo Warp. [Upstream seeding and replay notes](https://github.com/emoPointer/CLab/blob/d3ebeebba22d80ebd3704b771d8871905f7f08ff/docs/dataset.md#seeds)

Repeating the upstream GPU runs for `box_in_bin` and `mug_hang` reproduced the
same first-frame `qpos` in all 64 worlds and the same per-seed outcomes. For the
box, the maximum final differences on seeds 0 through 7 were 3.71e-5 rad in the
arm and 7.17e-4 in the object quaternion. For the mug they were 3.79e-3 rad and
7.07e-2, respectively. The upstream checkout advanced to `d15174c` after the
eight primary references. Its diff against `d3ebeeb` covered dataset documentation
and the download utility only. The control repeats used the same simulation code.

## 2026-12-10 · WP1 KUKA training integration

Integrated the accepted kinematics, task geometry, reset-bank and box world-model
prototypes on `kuka`. The training command consumes the box train bank. The
evaluator uses deterministic actor weights, held-out rows and per-world stop flags.
Smoke checkpoints include an observation-reconstruction diagnostic and native
versus imagined candidate counts. Source banks and run outputs live outside git.

- `OMP_NUM_THREADS=1 uv run pytest -q tests/test_rl_env.py tests/test_layering.py`
  passed 11 tests, including equality of all 11 EVD2 randomization fields and
  six derived fields on four seeds. New banks validate with ten zero-relative
  commands. WP-C's existing box banks used a fixed absolute TCP hold. A replay
  of eight held-out rows per bank category passed all 32 relative holds.
- `clab train supermimic --task box_in_bin --smoke` on 32 worlds, seed 0,
  ran three updates, saved the checkpoint, reloaded it and ran another update.
  The preliminary Adam run measured 7.153e-7 maximum actor-frame error over 736
  transitions. All 736 candidate pairs were negative. A four-seed scripted
  expert probe exercised positive cases (995 true negatives, 40 true positives,
  four surrogate-only positives, zero native-only positives).
- `clab eval policy --task box_in_bin --checkpoint runs/wp1-acceptance/smoke2/model_000003.pt --bank banks/box_in_bin/held_out.pt --episodes-per-category 2 --clab-seeds 1`
  measured successes of 0, 0, 0, 0 and 1 in full-task, pre-grasp, grasped-on-table,
  grasped-in-air and over-bin order. All ten episodes had zero stops and zero
  nonfinite failures. Layout seed 10,000,000 timed out at both protocol horizons.
- The first 512-world timing run completed its 64-step warmup (32,768 real
  transitions). The coordinator changed acceptance to 1,024 worlds during
  that run, and it was stopped before its first update. At 1,024 worlds the
  20-iteration budget is 264 vector steps including warmup. A 264-row replay
  holds that entire run and saves 1.54 GiB relative to the 1,000-row ring.
- The 1,024-world probe reached 65,536 warmup transitions. Its first model update
  brought available GPU memory to 2,904 MiB, triggering the 3 GiB shared-device
  reserve. In a 64-world allocator trace, the CUDA graph pool held 576 MiB after
  collection. PyTorch cache release left the graph pages resident. The CUDA
  driver's graph-memory trim released all 576 MiB and the same graphs replayed
  successfully on the next step. The optional `--trim-phase-memory` releases
  graph pages before learning and cached learning tensors before collection.
- `ResetFromBank` now fills category zero from the native layout sampler in batches
  of `max(128, num_envs)` and prefetches the next batch on a separate stream.
  Bank selection and writes stay on the simulator device. A CPU dispatch trace of
  a warmed mixed-category reset saw 64 Torch calls, zero scalar reads and zero
  `nonzero` calls. Fixed episode seeds still select the native layout directly.
  The episode recorder counts guard, sustained contact and infeasible braking
  separately for each finished reset category.
- Replaying step, forward and reset on the same Warp stream let CUDA reuse the
  physics graph's backing pages. In 12 policy steps at 64 worlds, the private
  and shared-stream runs used 576 and 288 MiB of graph memory (1,254 and 964 MiB
  peak process memory). All 768 termination, timeout and stop-cause masks matched,
  with eight timeouts. Maximum absolute joint/scene `qpos` difference was 5.96e-7,
  compared to 7.53e-7 between two private-stream controls. The dedicated GPU
  regression `tests/test_rl_env.py::test_substep_replay_shares_one_warp_workspace`
  passed on a four-world autoresetting step.
- Re-synced the training control, environment setup and graph schedule to WP-B
  `dc82f4a`. A 100-tick, four-world comparison matched all 32 mutable controller,
  cabinet, torque and cause fields in both precisions (274,400 bytes FP32 and
  512,800 bytes FP64). The original vendored control and task code stayed at WP0.
- An early 1,024-world run used Adam before the WP-M merge. Its 20 iterations
  produced 270,336 real transitions, 380 model updates, zero physics overflows,
  and 99.8915% candidate agreement. Its synchronized last iteration took 3.018 s
  collection, 12.536 s model, 2.478 s actor, 0.091 s critic and 3.767 s
  diagnostics/logging under contention. The process monitor sampled a peak of
  7,918 MiB, leaving at least 4,783 MiB free. This run predates the correction
  that excludes validation worlds from world-model normalization.
- Reproduced an autoreset that erased a terminal world's capacity-overflow bits
  before the runner inspected them. Replay now uses pre-reset overflow and marks a
  native nonfinite IK termination invalid even when the controller sanitizes the
  resulting pose. A four-world test checks the invalid and held-out rows do
  not enter the world-model normalization statistics. A separate compound-fault
  evaluation test counts one physical stop and two nonfinite episodes when only
  one of the two worlds tripped both guard and contact.
- A measured FP32 box trajectory exposed drift when normalizing the two stored
  setpoint rotation columns. Preserving them reduced the maximum rotation-entry
  error from 1.04e-5 to 6.21e-7 over 1,600 transitions. The third column is
  reconstructed from their cross product. One angular-velocity residual reached
  1.93e-5 rad/s in these 1,600 rows; the measured full matrix removes that
  residual in a separate controller replay. State dimensions and FP64 handling
  follow the accepted prototype.

### Muon, policy evaluation and checkpoint forks

Merged WP-M `f87782e` into `kuka` at `83abbb7`. The CLI defaults to Muon
and 0.1 collection noise. The second phase inherits that noise unless explicitly
overridden. A fresh run uses 1,024 worlds. A resume reads the saved settings and
treats an explicit `--iterations` as an additional budget.

The commands below ran on the shared RTX 4090 with one OpenMP/BLAS thread.

```bash
root=runs/wp1-acceptance
uv run clab train supermimic --task box_in_bin --smoke --output "$root/muon-smoke"
uv run clab eval policy --task box_in_bin --checkpoint "$root/muon-smoke/model_000003.pt" \
  --bank banks/box_in_bin/held_out.pt --episodes-per-category 2 --clab-seeds 1 \
  --output "$root/muon-eval.json"
uv run clab train supermimic --resume "$root/muon-smoke/model_000003.pt" --iterations 1 \
  --num-envs 32 --action-noise-after-model-phase 0.1 --output "$root/resume-a"
uv run clab train supermimic --resume "$root/muon-smoke/model_000003.pt" --iterations 1 \
  --num-envs 32 --action-noise-after-model-phase 0 --output "$root/resume-b"
```

- Smoke checkpoint at iteration 3: 736 transitions, `reload_and_update=true`,
  maximum native actor-frame error 7.153e-7, 736/736 candidates agreed (all
  negatives), zero physics or contact-match overflows and zero divergence.
- Held-out success: full task 0/2, pre-grasp 0/2, grasped-on-table 0/2,
  grasped-in-air 0/2, over-bin 1/2. All three physical-stop counts and the
  nonfinite count were zero across the ten episodes. Native seed 10,000,000
  timed out at both 1× and 2× the task horizon. The box training bank contains
  4,000 rows per saved category and the held-out bank 256 per category.
- Each GPU fork reached iteration 4, 42 vector steps and 1,344 real transitions.
  World-model/policy updates advanced from 3/2 to 4/3. Both checkpoints contain
  Muon and AdamW state for each of the three networks. Before and after both
  forks the source SHA-256 was `a96c26f59a66dd7c02095547ecfd78eac51087c31166dc599990e7b579df9496`.
  `tests/test_supermimic_resume.py` checks bitwise equality of all network and
  normalization tensors and all six optimizer states at restore. It also checks
  that only the zero-noise fork returns the deterministic actor action exactly.

### 1,024-world performance baseline

```bash
uv run clab train supermimic --task box_in_bin --reset-bank banks/box_in_bin/train.pt \
  --num-envs 1024 --iterations 20 --world-model-only-iterations 1 --cuda-graph-mode substeps \
  --seed 0 --optimizer muon --action-noise 0.1 --policy-batch-size 2048 --buffer-steps 264 \
  --log-interval 1 --no-compile --trim-phase-memory --output runs/wp1-acceptance/muon-1024
```

The command exited 0 with `completed_budget=true`: 64 warmup steps, then
20 × 10 vector steps, 270,336 real transitions, 380 world-model updates and
19 joint actor/critic updates. World-model width was 5 × 2048, the model window
8 and the imagination horizon 16. Both model and actor used batch 2048. Replay
held the entire run (592,306,176 bytes). The controller used FP32 and native SVD.
The baseline uses eager learning, BF16 MLPs, TF32 and substep simulation graphs.
Whole-run wall time was 479.79 s. At one-second sampling the process peaked at
7,832 MiB, leaving at least 7,614 MiB free. Torch peak allocation was
6,572,824,064 bytes. Other jobs used the GPU during these timings.

| Final iteration, synchronized at phase boundaries | Seconds |
| --- | ---: |
| Collection including phase memory release | 3.725 |
| World-model updates | 13.710 |
| Imagination and actor update | 2.829 |
| Critic update | 0.163 |
| Diagnostics and logging | 3.850 |
| **Total before checkpoint write** | **24.277** |

Maximum actor-frame rebuild error was 9.537e-7. Of 27,648 diagnostic comparisons,
114 were positive on both sides, 28 on the surrogate only, and one on the native
predicate only (99.8951% agreement). All 88 episode endings were retained.
Diverged transitions, physics overflows and contact-match overflows were all zero.
The compiler and the 50-iteration matched-seed comparison belong to WP-P.

`uv sync --extra dev` resolved 140 packages. `uv run ruff check src tests`
passed. `CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run pytest -m 'not gpu'`
passed 107 tests, deselected ten GPU cases and reported five MuJoCo attachment
warnings. The separate shared-stream GPU regression passed with native autoreset.

A GPU fork at the model-only boundary also exercised bare resume on a nondefault
seed and world count:

```bash
uv run clab train supermimic --task box_in_bin --smoke --seed 17 --num-envs 8 \
  --iterations 1 --world-model-only-iterations 1 --output runs/wp1-acceptance/e1-prefix
uv run clab train supermimic --resume runs/wp1-acceptance/e1-prefix/model_000001.pt \
  --iterations 1 --action-noise-after-model-phase 0 --output runs/wp1-acceptance/e1-zero
```

Both commands exited 0. The prefix checkpoint recorded iteration 1, one model
update and zero policy updates. The fork recorded iteration 2, two model updates
and one policy update. Both recorded eight worlds, seed 17 and the same box bank.

WP-C's box source inputs at integration (SHA-256 prefixes) were `collect.py`
`e6e0fb7a4a2a5a18`, `resets.py` `1b0eaa36744b56f7`, `validation.py`
`075aba6fd9837651`, and `categories.py` `e1b19250bac0eeff`. The train/held-out
box file SHA-256 prefixes were `52fba1cc9cc8a491` and `c770646f99d2df0e`.
Collection for the remaining easy tasks continues independently.

## 2026-12-10 · WP-P1 learning performance gate

Baseline source is `f6cfa51`. Benchmark the 1,024-world box environment, FP32
controller, substep graphs, BF16 MLPs, 5 × 2048 world model, eight-step fitting
windows, 2,048 windows per update and 4,096 policy trajectories over 16 imagined
steps. Keep the default four passes over new training windows and hold out 51
worlds. The timing run enters the joint phase early to measure actor and critic.
The 50-iteration loss comparison uses the production model-only phase. Use two
independent eager runs and one compiled run, all seed zero, with identical
collection and logging schedules. Compare the 50 per-iteration mean window
losses using RMS log-loss distance; report all three pairwise distances and
the per-iteration curves. Measure timings under the exclusive GPU lock, and
record both process memory and Torch allocations.

The frozen WP1 checkout ran three exclusive iterations with `--num-envs 1024
--iterations 3 --world-model-only-iterations 1 --no-compile --log-interval 1
--seed 0`. The PyTorch CPU/CUDA profiler instrumented one normalizer update,
one model update and one imagined transition before the final timing interval.
The final iteration took 19.901 s (collection 1.711, 19 model updates 13.026,
actor 2.118, critic 0.081, diagnostics/logging 2.965). Only one compute PID was
present. Peak process memory was 19,266 MiB, with 3,499 MiB free at minimum.
The first linear layer returned BF16 with CUDA autocast active. Model fitting
issued 85,530 kernel launches; the CUDA runtime spent 212.862 ms of CPU time in
those launches. The profiler recorded 3,173 batched matrix multiplies and
16,130 `where` calls in the update. Replay gathering took 1.272 ms CPU, the
forward window 392.971 ms and the hybrid optimizer 10.940 ms. The individual
regions are from an instrumented update and exclude backward outside the
forward region. Traces and the exact real-replay snapshot are in
`runs/wpp1/trace`; the final iteration timings are in
`runs/wpp1/before-run/completion.json`.

On the frozen 64 × 1,024 replay from that run, the 4,096 × 16 compiled actor
took 0.2360, 0.2358 and 0.2367 s after its first 96.421 s update from an empty
Inductor cache. The three critic updates took 0.0435, 0.0419 and 0.0413 s.
Dynamo produced one graph for all four actor updates. On the same checkpoint
and minibatch, eager/compiled policy losses were 1.357162/1.358684, survival
was 0.987305 for both, and the relative policy-gradient L2 error was 0.000390.
The learner-only peak allocation was 4,957 MiB. Command parameters and
per-update results are in `runs/wpp1/actor-micro1-monitor.log` and
`runs/wpp1/actor/micro1.json`. A nested host-cycle compiler experiment produced
incorrect CPU gradients and was discarded. Production uses plain Inductor.

Nineteen optimizer-inclusive updates on the same replay took 0.7375, 0.7431,
and 0.7404 s. The first two updates (cold compilation, warm update, capture and
first replay) took 66.637 s. Two training signatures cover the first state and
the recurrent state with gradients. The standalone fit used 1,414 MiB peak
Torch allocation. On three same-weight, same-window batches the maximum
relative loss difference from the full eager transition was 3.56e-5. Gradient
cosines ranged from 0.999778 to 0.999881 (relative L2 differences of 1.87% to
2.42%). The per-batch results are in `runs/wpp1/wm-compiled.json`.

WP-P2 reproduced a half-turn branch cut in native TCP and object-in-TCP
rotation vectors at 1,024 and 2,048 worlds. CPU reset-bank row 2625 showed a
6.27348 rad raw TCP-coordinate discrepancy despite a geodesic distance of
8.64e-8 rad. The clean box actor now computes orientation from the measured
arm joints and uses the same two free-body rotation columns as replay. Site
position and tendon measurements remain independent. With the raw 1e-5
validation threshold, the worst full-frame error over 16,000 bank rows was
3.65e-7; independent TCP and object-in-wrist matrix errors were 8.21e-7 and
9.54e-7. The branch-cut regression also exercises object-in-TCP at the
reported step-110 arm configuration. All three learning curves use this
observation convention. WP-P2 received the same isolated patch for both of
its frozen performance controls.

On the complete CLI, with its 1,000-row replay and native simulation, run
`clab train supermimic --task box_in_bin --num-envs 1024
--world-model-only-iterations 1 --iterations 5 --seed 0
--output runs/wpp1/after-joint-run`. The full-capacity run exited 0 after
116,736 real transitions, 95 model updates and 4 policy updates. Its final
logging iteration and the clean final interval of the exclusive WP1 run were:

| Phase (seconds) | WP1 eager | WP-P1 compiled |
| --- | ---: | ---: |
| Collection (10 vector steps) | 1.711 | 1.471 |
| World model (19 batches of 2,048 windows) | 13.026 | 0.751 |
| Imagination and actor (4,096 × 16) | 2.118 | 0.229 |
| Critic | 0.081 | 0.048 |
| Diagnostics and logging on the measured iteration | 2.965 | 0.257 |
| Total on the measured iteration | 19.901 | 2.756 |

WP1 logged on every iteration of the three-iteration profile. WP-P1 used its
50-iteration log cadence plus the mandatory final log. Its sampled collection
diagnostics took 0.0146 s across the five measured iterations, and its final log
took 0.2565 s. The combined average of 0.0542 s/iteration includes observation
validation and candidate comparison. Collection time in the table includes its
sampled diagnostics. The integrated process used three compiled graphs and
recompiled once for recurrent-state gradients during the first model update.
It reported zero post-warm-up recompiles, 68.143 s inside compilation callbacks,
and first model/actor phases of 62.363/19.154 s with the replay benchmark caches
available. Peak Torch allocations were 12,584/7,053 MiB before/after; sampled
process peaks were 19,266/14,746 MiB. The optimized native observation error was
3.00e-7, candidate agreement was 0.998047, and all overflow and divergence
counts were zero. Exclusive process samples are in
`runs/wpp1/{before-profile,after-joint}-monitor.log`.


The common training bank was `banks/box_in_bin/train.pt`, SHA-256
`52fba1cc9cc8a49194c98fc603a6c753ddda7cae3b488bbf8ccc69b4965b7bba`.
The Python entry point with an omitted run configuration resolves the default
1,024,000 replay transitions to whole vector steps, as required for WP-P2
integration. Its initial and streaming rings use 1,000 rows at 1,024 worlds
and 500 rows at 2,048 worlds. Explicit run configurations retain their resolved
row counts.

The first attempted eager-50 control was excluded. Its monitor saw a second
CUDA PID at 04:46:09 JST with a 12 MiB context, and stopped the control before
it produced a checkpoint or a curve. The successful timing runs had a single
compute PID throughout. The loss controls use fresh processes and output
directories. The CLI collects ten vector steps per iteration, samples 973
training worlds, and reserves the other 51 for diagnostics. Observation
validation and native/surrogate candidate comparison run every 50 vector steps.
Each 50-iteration log evaluates one full batch apiece from the training,
held-out, and recent held-out partitions. The 50-iteration compiled process
completed 950 model updates in 129.13 s, with 0.00818 s/iteration of sampled
diagnostics and logging at that cadence.

All three matched runs have identical `env.yaml`, `mdp.json`, and `agent.yaml`
(SHA-256 prefixes `c1e0abc52380`, `ceb33d969c73`, `61b6bd96e3a4`).
Only the two compile switches differ in the resolved run settings. All runs use
Python 3.13.7, PyTorch 2.9.1+cu128, driver 580.178.04, and one RTX 4090.

Commands for the recorded runs, inside their respective exclusive GPU slots:

```bash
# Frozen WP1 sources were unpacked into runs/wpp1/before with git archive f6cfa51 src.
WPP_OUT=runs/wpp1/trace PYTHONPATH="$PWD/runs/wpp1/before/src" \
  .venv/bin/python -P runs/wpp1/profile_gate.py train supermimic --task box_in_bin \
  --num-envs 1024 --iterations 3 --world-model-only-iterations 1 --no-compile \
  --log-interval 1 --seed 0 --output runs/wpp1/before-run
.venv/bin/clab train supermimic --task box_in_bin --num-envs 1024 --iterations 5 \
  --world-model-only-iterations 1 --seed 0 --output runs/wpp1/after-joint-run
for mode in compiled eager-1 eager-2; do
  flags=()
  if [[ "$mode" == eager-* ]]; then flags+=(--no-compile); fi
  .venv/bin/python -P tests/learning_gate.py --task box_in_bin --num-envs 1024 \
    --iterations 50 --seed 0 --output "runs/wpp1/matched-$mode" "${flags[@]}"
done
```

The benchmark launchers set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
`TORCH_LOGS=recompiles`, `TORCHINDUCTOR_COMPILE_THREADS=3` and
`TORCHINDUCTOR_CACHE_DIR=$PWD/runs/wpp1/inductor` for optimized runs. The
monitors record the exact child arguments, concurrent compute PIDs and free
GPU memory. Throughout the measured runs each active child was the only
compute process; other packages used the GPU between these runs.

For the requested three trials, whole-curve RMS log distances were 0.079855
(eager 1/eager 2), 0.073733 (compiled/eager 1), and 0.089754 (compiled/eager
2). The compiled curve was 0.071777 from the mean of the two eager log curves.
One compiled/eager pair exceeded the sole eager/eager pair by 12.4%. To better
estimate repeat variability, run one further fixed eager trial and one further
fixed compiled trial with identical settings. Include all five trials, all
pairwise distances, and the distance between group mean log curves. No model,
optimizer, simulator or training setting was changed for this extension.

WP-P2 subsequently tested a proposed cached controller rotation under production
TF32. It measured a matrix discrepancy of 0.001074 and a raw rotation-vector
discrepancy of 6.283043 rad. All P1 measurements and production code use the
explicit measured-joint learner FK.

For the extension, compare the RMS distance D between mean log-loss curves
with the expected repeat-noise scale for a difference of group means.
For three eager and two compiled runs the estimated noise scale is
`sqrt(mean(eager_pair_distance²) / 6 + compiled_pair_distance² / 4)`.
There is only one compiled-repeat pair, so its variance estimate is descriptive.
