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

## 2026-12-10 · WP-P2 collection performance gate

The baseline source was `f6cfa51`. WP1 had already moved native layout sampling
into a pool. WP-B's 27 ms box and 48 ms door reset measurements used live
placement. WP1's 3.725 s collection measurement included runner costs and
allocator trimming under GPU contention. The measurements below use the same
4090 under an exclusive compute lock. Each worker acquired the shared
`runs/gpu_exclusive.lock`, waited for an empty compute-process list, sampled
process and device memory every 0.5 s, and released the lock after its block.
The monitor discarded the original box capacity probe (foreign PID 3410831)
and two 1,024-world training attempts (3432531 and 3465291). It terminated
only its own measurement process.

### Collection changes

The FP32 training controller uses the same sorted cuSOLVER batched Jacobi SVD
as Torch 2.9.1. It allocates its workspace before capture and checks convergence
on device. For three batches of 64 real, random and rank-deficient Jacobians,
the direct and captured factors were bitwise equal to Torch. A Kineto probe
found two stream synchronizations and one scalar read per original solve and
zero in the captured solve. One policy step contains ten solves. The controller
shares the measured joint frames within each FRI packet. At the policy boundary
the workspace reward fills a learner-FK cache from the measured joints. Masked
resets patch the cached TCP for the restarting worlds. The learning-side API is
`arm.policy_geometry()` (link frames, position, rotation) and
`arm.policy_tcp_pose()` (position, rotation).

The native controller computes its relative command and cabinet setpoint with
CLab's own FK. On the GPU, TF32 rounds the accumulated rotation when that chain
multiplies by each identity mount. The learner's equivalent matrix products
group the operands differently. Substituting the controller matrix in the actor
gave a maximum raw rotation-vector difference of 6.28304 radians over the bank,
including 6.27323 at row 2625. The reset table therefore stores the native
setpoint and learner endpoint separately. The common observer patch in the
historical 195-input timing snapshots uses explicit learner FK. The subsequent
255-input actor uses the native site matrix for its six rotation coordinates.

With training TF32 enabled on the 4090, both the repaired reset-table rotation
and the live policy endpoint matched learner FK bit-for-bit on all 16,000 box
bank poses in batches of 16,000, 1,024 and 2,048. The maximum matrix and raw
principal-vector errors were both zero in all six comparisons. The four-world
GPU endpoint regression also passed across a native timeout, success and mixed
bank resets including the half-turn row. It checked the integrated reward,
termination flags, counters, category totals, unaffected world and the native
physical command. The corresponding cached call in WP-P1's proposed observer
passed all ten CPU environment tests when applied to a separate combined snapshot.

The training step forwards the integrated plant, runs the native termination and
reward computations, and saves the endpoint before applying a device reset mask.
The captured reset writes native layouts or bank rows, updates controller state,
seeds the next observation history, and reduces episode outcomes by category.
Cabinet damping uses the nominal full-mass diagonal precomputed for each bank
row and the native home pose. All 112,000 diagonal entries in the 16,000-row box
bank matched the original CPU computation bitwise. Fixed-seed evaluation and
explicit category selection use the requested native layouts and bank rows.

### Contact and replay memory

`python tests/collection_benchmark.py capacity TASK --worlds 32 --bank BANK --seed 42`
sampled all 50 physics ticks of every policy step. The scripted expert started
from native layouts with `vary(1.0)` and Gaussian noise with standard deviation
0.1 in raw relative-action coordinates. The second rollout used uniform random
relative actions from all five reset categories. The expert finished in 32/32
worlds for box, banana and shelf, and 30/32 for knob. The two failed knob
expert worlds are included in its measured peaks. The rollouts had zero physics and sensor overflow flags after
initialization. Shelf emitted contact-match warnings during graph warmup at its
default overlapping poses, before the measured rollout reset.

The original full shelf binding also creates 250 contacts and 764 constraint
rows when MuJoCo first forwards its overlapping props. That prevented allocation
of the rollout-sized workspace. The training scene now compiles with two legal,
separated prop poses on the table (0 contacts, 14 constraint rows). In the
full binding, the 256-entry support-sensor capacity is independent of the
112-contact physics capacity. The first seeded reset across 32 worlds
reproduced baseline qpos, qvel and fixture poses bit-for-bit. First-step rewards
also matched, ranging from 0.0212091 to 0.0387895.

| Task | Ticks per rollout | Expert peak contacts / constraints | Random peak contacts / constraints | Old capacity | New capacity |
|---|---:|---:|---:|---:|---:|
| box_in_bin | 20,000 | 16 / 64 | 17 / 67 | 256 / 1,024 | 48 / 168 |
| banana | 32,000 | 14 / 57 | 16 / 64 | 256 / 1,024 | 40 / 160 |
| shelf_place | 20,000 | 43 / 144 | 43 / 144 | 256 / 1,024 | 112 / 360 |
| knob_turn | 19,000 | 8 / 41 | 11 / 48 | 256 / 1,024 | 28 / 120 |

The training CLI accepts `--buffer-transitions`, rounded down to complete
parallel-world rows. Its default of 1,024,000 transitions gives 1,000 rows at
1,024 worlds and 500 at 2,048. The ring and saved run configuration still store
resolved row counts. Changing the world count on CLI resume preserves the saved
transition budget. The 1 ms timestep, 50-tick decimation, native Newton solver
and its 16 iterations are unchanged.

### Native layout distributions

`python tests/layout_distributions.py box_in_bin banana door_open shelf_place knob_turn --device cuda:0 --banks BANK_ROOT --samples 4096 --output runs/p2/final-layouts.json`
compared 4,096 masked-pool category-zero draws (seed 19) with 4,096 independent
direct native draws (seed 97) for each task. Maximal two-sample KS distances
across x, y, z and yaw were 0.0264 for the box, 0.0266 for its bin, 0.0249 for
the banana, 0.0198 for its plate, 0.0212 for the door cabinet, 0.0178 for the
shelf bowl, 0.0181 for the shelf, and 0.0232 for the knob. The maximum over all
32 comparisons was below the approximate Bonferroni-adjusted 5% two-sample
cutoff of 0.0418. All height distributions matched exactly. Each pair of lines
below uses the same bin edges.

![Reset pool and live native per-prop position and yaw histograms](media/kuka_reset_layouts.png)

The first explicit training reset preserves the baseline's RNG order. At seed 0
in 32 box worlds, the categories (7, 6, 6, 3, 10), qpos, both gripper settings
and the following 16 Torch and NumPy draws matched bitwise. A CPU FIFO stress
test compared 17,880 consumed rows with a serial reference, including delayed
cursor observations and repeated resets of all worlds. Every pose, source index,
gripper setting and category matched. GPU rejection sampling and cursor readback
run on separate worker streams. An exhausted FIFO can wait for its producer.

### Matched learner controls

The original 2,048-world box control stopped during warmup on the raw actor
observation check. Bank row 2625 puts the TCP at a half turn. The measured-site
and measured-joint rotations there differed by only 8.64e-8 radians, but their
principal rotation vectors differed by 6.27348 radians in one coordinate.
WP-P1 supplied a common observation patch that computes the TCP orientation
from measured joints and reconstructs object/fixture orientations from the two
rotation axes retained in replay. Native site position, tendon and rewards are
still measured. WP-P1's CPU scan of all 16,000 bank poses found maximum raw
frame error 3.65e-7. Both frozen timing snapshots applied the same patch, with
SHA-256 `f611d27622196d347449ca231122a515ca340a8041cc667780aa43d7f737b49f`
for the resulting box observer. The raw actor-coordinate limit stayed at 1e-5.

Each box process used the following arguments in its respective source snapshot.
The baseline used its default 1,000 replay rows, and WP-P2 used the new default
of 1,024,000 transitions. Seed, bank, physics, learning settings, diagnostics
and phase-memory trimming were identical.

```bash
clab train supermimic --task box_in_bin --reset-bank "$BANK_ROOT/box_in_bin/train.pt" \
  --num-envs "$WORLDS" --iterations 10 --world-model-only-iterations 1 \
  --cuda-graph-mode substeps --seed 0 --optimizer muon --action-noise 0.1 \
  --policy-batch-size 2048 --no-compile --trim-phase-memory --log-interval 1 --output "$OUT"
```

Each width collected 102,400 transitions in ten training iterations after its
64-vector-step warmup. The synchronized runner timer covers the final
10,240-transition collection phase, including checks and phase-memory trimming.
The memory monitor sampled the entire CLI process from launch through its final
checkpoint. Torch's allocator peak excludes allocations owned by Warp and CUDA.

| Box worlds | Collection version | Final collection (s) | World-steps/s | Peak process (MiB) | Peak device (MiB) | Peak Torch (MiB) | Replay (MiB) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1,024 | Before | 1.832 | 5,590 | 9,396 | 10,691 | 7,838 | 2,140 |
| 1,024 | After | 1.601 | 6,396 | 9,878 | 11,173 | 7,862 | 2,140 |
| 2,048 | Before | 1.349 | 7,590 | 15,784 | 17,079 | 9,987 | 4,279 |
| 2,048 | After | 1.104 | 9,278 | 10,830 | 12,125 | 7,879 | 2,140 |

At 2,048 worlds the optimized process peaked at 10.58 GiB (11.36 decimal GB).
The unmodified collection implementation also fit under 21 GB in this measured
profile with allocator trimming. The per-process peak decreased by 4,954 MiB.
At 1,024 worlds the process grew by 482 MiB. Optimized collection throughput
increased 45.1% from 1,024 to 2,048 on the synchronized final iteration.
Mean collection across all ten iterations was 1.804 s before and 1.584 s after
at 1,024 worlds, and 1.061 s after at 2,048. The baseline 2,048 run used the
runner's final-iteration timer only. All four runs finished with zero
divergence, physics overflow and contact-match overflow. Across all four the
largest measured raw actor-frame error was 3.58e-7.

### Training statistics

The statistics below count the ten training iterations after warmup. Success
is the native predicate held through the task's required duration. These short
rollouts ended before the episode horizon, so all completions were successes
from category 4. The event counts and their exposure distinguish that observation
from a full-horizon evaluation.

| Worlds | Version | Mean native reward/step | Successes / completed | Successes per 1,000 transitions | New episodes, categories 0 through 4 |
|---:|---|---:|---:|---:|---|
| 1,024 | Before | 0.109836 | 49 / 49 | 0.479 | 8, 6, 9, 12, 14 |
| 1,024 | After | 0.107887 | 42 / 42 | 0.410 | 6, 7, 6, 17, 6 |
| 2,048 | Before | 0.124709 | 82 / 82 | 0.801 | 15, 22, 16, 20, 9 |
| 2,048 | After | 0.126064 | 71 / 71 | 0.693 | 11, 14, 15, 16, 15 |

Paired by world, the mean reward difference (after minus before) was −0.001948
at 1,024 worlds (approximate 95% CI −0.006703 to +0.002807) and +0.001355 at
2,048 (−0.002216 to +0.004926). Initial category counts were bitwise equal at
each width, respectively [209,185,228,195,207] and [412,398,417,390,431].
A conditional permutation test of the new category counts (20,000 draws,
seed 42) gave p=0.273 and p=0.573. This is one matched training seed per
width. The confidence intervals describe variation across worlds in these runs.

### Final box policy trace

With 20 policy steps, reset worlds staggered through the native horizon and
the full box observer, the optimized step averaged 121.25 ms at 1,024 worlds
and 159.61 ms at 2,048. The corresponding reset times were 0.518 and 0.540 ms
(56 and 114 completed worlds). CUPTI uncovered time fell from 25.16 to 7.18 ms
and from 22.93 to 7.27 ms. At each width, the traced optimized full step
included a reset and emitted zero host scalar reads, nonzero operations,
device-to-host copies or stream synchronizations. The benchmark synchronizes
the device once after the call to delimit the trace.

The hinge endpoint additionally captures the independent replay-success count,
native candidate and overflow flags before autoreset. Its returned snapshots
survive subsequent steps. The masked reset runs the installed transition
metric's reset before the next observation and any registered post-reset
recorder afterwards, following the installed task's native manager ordering.
The fixed bank and native task distributions, unmodified physics preset and
per-process memory samples apply throughout the comparisons.

`uv run ruff check src tests` passed. `CUDA_VISIBLE_DEVICES='' uv run pytest -m
"not gpu" -q` passed 112 tests, with 12 GPU tests deselected.
