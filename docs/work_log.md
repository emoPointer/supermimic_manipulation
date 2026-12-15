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

## 2026-12-10 01:38 JST — WP-A differentiable kinematics

Added the rollout geometry and fresh-command setpoint update in
`proto/kinematics.py`, with plant, controller, gradient and timing checks in
`proto/test_kinematics.py`. The reference was CLab-kuka `d3ebeeb` and the reward
selection follows the port design at `37ef477`.

The arm uses the seven controller link transforms. The gripper uses the compiled
body tree, all eight hinges and their pivots. Its 12 collision geoms include
four pad boxes. Opening is the shortest distance between the two finite inner
faces, including unequal finger tilt. The actor driver angle is the measured
split-tendon coordinate in radians. The guard exposes the native bands and all
15 native labels. Its `workspace` view selects the 13 training margins. The
spring function returns each joint's load divided by its torque limit.

### Reproduction

Run in the prototype worktree, using the upstream environment and the upstream
cell assets. The tests use layout seed 17 and action seed 219 for the
64-world trajectory. Each policy interval contains 10 host cycles and 50
physics substeps. For the timing, the geometry receives the supplied plant
angles and the setpoint receives the relative action, as in imagination.

```bash
cd proto
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
../../CLab-kuka/.venv/bin/python -m pytest --rootdir=. -s -q test_kinematics.py
nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv
../../CLab-kuka/.venv/bin/python test_kinematics.py
../../CLab-kuka/.venv/bin/ruff check .
```

### Observations

The suite passed all 12 tests in 125.85 s. Float64 action gradcheck passed for
both arrival and in-transit tracking over ten cycles. All 42 tested float32
action-gradient components were finite, including zero error and clipped
commands. The five rotation-log samples and four clamp targets matched the
upstream branch outputs to zero measured error. Ruff passed on both files.

| Check | Maximum observed error |
| --- | --- |
| Float64 TCP vs controller, 16 random poses | 0 m and 0 in rotation matrix entries |
| Float32 arm vs MuJoCo, links 1–7 | 1.843e-7 m and 3.218e-7 rad |
| Float32 flange vs MuJoCo | 1.549e-7 m and 2.844e-7 rad |
| Float32 gripper vs MuJoCo, 14 body frames | 3.579e-7 m and 2.728e-7 rad |
| Float32 finger collision geometry, 12 geoms | 3.579e-7 m and 2.769e-7 rad, with all half sizes equal at float32 precision |
| Pad opening and driver angle | 9.887e-8 m against constrained least squares on the MuJoCo faces, 0 rad against the tendon |
| Float32 guard vs native, 64 random poses, 34 inside all margins | 1.797e-7 m for finite margins, 6.706e-10 m for bands. Both report an unbounded upper x margin |
| Guard directional derivatives vs central differences | 2.054e-9 m/rad |
| Float64 relative targets and setpoint position, rotation, velocity, acceleration | 0 in every component after each of 200 policy steps in 64 worlds |
| Float64 spring command and normalized load vs running controller | 0 rad and 0 dimensionless |
| One gripper target update vs 50 substeps | 1.110e-15 rad in float64, 6.855e-7 rad against the live float32 buffer |
| Sigmoid command derivative vs analytic derivative | 1.388e-17 |

The GPU trajectory exercised 384 clamped world-steps. At the last host cycle,
127 and 367 world-steps reached the linear and angular speed limits. The
corresponding acceleration-limit counts were 12,667 and 12,425. A preliminary
unconstrained random walk tripped the native guard. The acceptance input uses
a sustained noisy stroke followed by a recentered random walk with native stops
enabled. The controller's arrival branch can snap velocity to the remaining
displacement divided by the host timestep.

At 16,384 float32 rows the eager forward and backward took a median **110.46 ms**
over 10 CUDA-event measurements after three warmups, with a range of
83.14–145.99 ms and 476.0 MiB peak PyTorch allocation. The shared RTX 4090
reported 100% utilization and 16,228 MiB free immediately before this run.

## 2026-12-10 JST — WP2 KUKA MDP and box-in-bin capture

Added the prototype MDP, live capture and box-in-bin reward in `proto/kuka_mdp.py`,
`proto/capture.py` and `proto/box_in_bin_mdp.py`, with acceptance tests in
`proto/test_kuka_mdp.py`. Merged WP-D `06a4da6` and used its expert grasp,
goal, bin geometry and separating-axis calculations. The upstream controller and
task are CLab-kuka `d3ebeeb`. The algorithm and native success predicate are unchanged.

The single actor term emits 39 columns. Replay histories contain five complete
frames, oldest first (195 columns). The critic receives state, context and history
in that order (446 columns). The network sees 262 input features and predicts
63 metric increments. No derived features were added.

### Packed layout

All ranges below are zero-based and half-open. The first 82 input columns
share the state layout. Rotation fields store column 1 followed by column 2
of the local-to-base rotation matrix. Object rotation increments use base axes.

| Field | State (91) | Input (262) | Delta (63) |
| --- | --- | --- | --- |
| arm_q | 0–7 | 0–7 | 0–7 |
| arm_dq | 7–14 | 7–14 | 7–14 |
| gripper_q | 14–22 | 14–22 | 14–22 |
| gripper_dq | 22–30 | 22–30 | 22–30 |
| object_position | 30–33 | 30–33 | 30–33 |
| object_rotation | 33–39 | 33–39 | 33–36 |
| object_velocity (linear, angular) | 39–45 | 39–45 | 36–42 |
| q_des | 45–52 | 45–52 | 42–49 |
| qdot_des | 52–59 | 52–59 | 49–56 |
| command_velocity | 59–66 | 59–66 | 56–63 |
| setpoint_position | 66–69 | 66–69 | — |
| setpoint_rotation | 69–75 | 69–75 | — |
| setpoint_velocity | 75–81 | 75–81 | — |
| gripper_target | 81–82 | 81–82 | — |
| previous_action | 82–89 | — | — |
| clock (policy steps) | 89–90 | — | — |
| success_count (consecutive candidates) | 90–91 | — | — |
| setpoint_translation | — | 82–85 | — |
| setpoint_turn (base rotation vector) | — | 85–88 | — |
| new_setpoint_velocity | — | 88–94 | — |
| new_gripper_target | — | 94–95 | — |
| relative_delta (metres, radians) | — | 95–101 | — |
| commands_open (0 or 1) | — | 101–102 | — |
| episode context | — | 102–262 | — |

| Episode field | Context (160) | Input (262) |
| --- | --- | --- |
| fixture_position | 0–3 | 102–105 |
| fixture_rotation | 3–9 | 105–111 |
| body_mass | 9–17 | 111–119 |
| body_inertia | 17–41 | 119–143 |
| body_ipos | 41–65 | 143–167 |
| geom_friction | 65–122 | 167–224 |
| arm_damping | 122–129 | 224–231 |
| arm_armature | 129–136 | 231–238 |
| arm_frictionloss | 136–143 | 238–245 |
| gripper_damping | 143–151 | 245–253 |
| gripper_gain | 151–152 | 253–254 |
| payload (added kg) | 152–153 | 254–255 |
| cabinet_D | 153–160 | 255–262 |

Body order is the box then iiwa links 1–7. Friction contains three coefficients
for each of 12 moving finger collisions, the box, the five bin colliders and the
table top. `GripperKinematics.joint_names` orders the right side first, then the left. Each side uses driver, coupler, spring link and follower.
The driver angle comes from the measured split tendon. The error floor is
0.001 for the box position and rotation tangent, and 0.01 for every other delta.

### Implementation and numerical findings

- The runtime captures signed added payload, all eight hinge dampings, and the
  per-world cabinet damping. Free-joint angular velocity is rotated from the
  body frame to base axes. The training metric captures the integrated endpoint
  before autoreset. The bare expert environment tracks the native post-sense
  predicate with a recorder.
- One shared actor-frame function accepts FK or measured TCP site poses.
  With TF32 enabled for the MLP, relative rotation matmuls originally flipped
  an axis-angle sign near π (maximum raw error 6.283185). Three-component
  FP32 dot products preserve the actor coordinates under both matmul settings.
- The first FP32 ten-cycle setpoint ramp exceeded the 1e-5 tolerance with a
  maximum velocity error of 1.69957e-5. At arrival, the controller divides a small pose
  residual by its 5 ms host interval. Running the analytic ramp in the native
  float64 precision and casting its outputs to the replay dtype reduced the
  maximum on the same 12,800 real transitions to 2.80328e-6.
- The gripper proxy checks a 45 ± 2 mm pinch band, with box material between the
  jaws. Once placed, transport credit remains independent of the hand and opening
  receives its own reward. Early opening uses the pre-step grasp. The agent's
  existing action-bound hook charges 0.05 per second. The +10 event occurs on
  the tenth consecutive successful step. Its actor derivative is scaled by 0.02.
- Box-in-bin release requires more than 1 mm separating-axis clearance from all
  four finite pads and all eight moving finger meshes. Mesh enclosures include
  the mesh-local centre offset (up to 5.718 mm). Enclosures alone delayed release
  by four steps on each of four diagnostic seeds (0, 64, 128, 192). The actual
  follower mesh was already 5.99–6.36 mm clear at the first native candidate.
  The final test also projects MuJoCo's convex hull vertices on each box face
  normal. This certifies separation when the empty corner of a mesh enclosure
  intersects the box. Backpropagation uses the two extreme vertices per axis.
  The resulting clearance is a conservative lower bound on Euclidean distance.
  Of 1,024 near-hand probes, full-mesh contact and the surrogate agreed on 1,020.
  Four native-clear placements failed the surrogate, and zero native contacts
  were classified as clear. Support uses at most 1 mm separation
  from the bin floor or any wall. In the outer-link regression the minimum native
  pad gap was +9.623 mm and a finger link penetrated by 0.789 mm. The surrogate
  rejected this endpoint and a separate box hovering 6 mm above the bin floor.
- Full-graph compilation initially traced the asset file reads inside the eager
  kinematics caches. Marking the immutable geometry as compile-time constant,
  and selecting guard margins with a tensor function, kept the native calculations
  inside the compiled transition.

### Reproduction

Run from this worktree using the sibling upstream environment and its CUDA assets.

```bash
cd proto
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1
KUKA_PYTHON=../../CLab-kuka/.venv/bin/python
"$KUKA_PYTHON" -m pytest --rootdir=. -s -q test_kuka_mdp.py test_kinematics.py test_task_geometry.py
nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv
TORCHINDUCTOR_COMPILE_THREADS=1 "$KUKA_PYTHON" -u test_kuka_mdp.py
../../CLab-kuka/.venv/bin/ruff check ../src .
```

The live reconstruction check runs 200 policy steps on 64 worlds (layout seeds
17–80), with half following the expert converted to relative commands and half taking a recentered
random walk (action seed 219). The independent readings use the TCP site, scene
entity poses and measured tendon. There is no axis-angle wrapping in the error
metric. Expert agreement uses per-episode layout seeds 0–255 and the stock
expert converted to relative actions. Each world contributes through its tenth
consecutive native hit or the 400-step limit. The confusion matrix compares
one-step predicates, before the success hold. Both trajectory checks use nominal
plant parameters and the standard expert with its default phase timing. Per-world
dynamics randomization is exercised separately.

The timing uses 4,096 imagined rows, a supplied metric delta, and the real
input, integration, shaped reward, action-bound cost and history functions.
CUDA events time a forward pass. Three warmups per implementation precede
ten paired samples each, alternating eager/compiled order on the shared GPU.
Compilation and the MLP are excluded.

### Acceptance measurements

The combined MDP, kinematics and geometry suite passed 26 tests in 688.95 s.
After parameterizing the 16-step gradient test for both CPU and CUDA,
`"$KUKA_PYTHON" -m pytest --rootdir=. -s -q test_kuka_mdp.py::test_imagined_gradients`
passed both cases in 9.56 s. Ruff reported `All checks passed!`.

| Check | Observed maximum or count |
| --- | --- |
| Actor frame, 64 worlds × 200 steps | 9.53674e-7 raw coordinate error, with TF32 both enabled and disabled |
| Integrated predicted fields | 2.38419e-7 (box rotation entries) |
| Integrated setpoint position / rotation entries / velocity | 5.96046e-8 m / 5.96046e-8 / 2.53413e-6 (m/s or rad/s) |
| Tendon target / previous action / clock / success counter | 6.85453e-7 rad / 0 / 0 / 0 |
| World-model commands and five-frame history | Passed against measured endpoint commands and shifted direct frames |
| Domain-randomized capture | All 11 physical context fields checked in two worlds, with two pre-autoreset terminal snapshots retained |
| Random frozen MLP, 16 steps, four rows | 448/448 finite action derivatives on CPU and 448/448 on CUDA |
| Smallest absolute derivative at raw gripper zero, CPU / CUDA | 5.56056e-4 / 3.23011e-4 |
| Smallest absolute derivative on saturated pose axes, CPU / CUDA | 4.64431e-3 / 4.64431e-3 |
| Forward timing, 4,096 rows on a contended RTX 4090 | Eager median 121.317 ms (87.780–192.583). Compiled median 25.157 ms (13.445–34.389) |
| Eager/compiled maximum differences in input, state, reward, done, observation | 0, 5.96046e-8, 3.81470e-6, 0, 1.19209e-6 |

The timing run started with 10,546 MiB free and GPU utilization at 100%.
Other compute processes shared the card. The two medians give a 4.82× speedup
under that contention.
The unchanged SuperMimic agent also completed one eight-step world-model update
and one 16-step actor/critic update using 20 × 8 rows from the captured trace.
This CPU interface check used small MLPs (WM 64/64, actor and critic 32/32),
batch size four and seed 447. Replay reward placeholders were zero in this
interface check. The actor used the computed imagined reward. The update returned
WM loss 21.017889, policy loss 0.077088, critic loss 0.116119 and policy gradient norm 0.039104.
These numbers test the interface and backward pass. Policy training and evaluation
belong to the integrated work packages.

All 256 expert episodes reached the native ten-step hold. The four 64-world batches
ran for at most 281, 282, 289 and 294 steps respectively. The upstream graph
reported 1,146 vector steps, one capture and zero eager retries.

| Layout seeds | Both false | Surrogate only | Native only | Both true |
| --- | ---: | ---: | ---: | ---: |
| 0–63 | 15,142 | 82 | 0 | 640 |
| 64–127 | 15,259 | 84 | 0 | 640 |
| 128–191 | 15,267 | 82 | 0 | 641 |
| 192–255 | 15,313 | 77 | 0 | 640 |
| **Total (63,867 active steps)** | **60,981** | **325** | **0** | **2,561** |

### Which native conditions failed

The first run retained aggregate counts. Individual native checks for its
325 surrogate-only steps cannot be recovered from that log. We repeated the
same 256 seeds and recorded both speeds and all seven native conditions at each
disagreement. The repeated trajectories yielded 335 surrogate-only steps in
248 episodes. All 256 episodes still reached native success.

```bash
cd proto
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONUNBUFFERED=1 \
  ../../CLab-kuka/.venv/bin/python -m pytest --rootdir=. --basetemp=../runs/wp2_native_audit \
  -s -q test_kuka_mdp.py::test_expert_candidate_agreement
```

| 256-episode run | Active steps | Both false | Surrogate only | Native only | Both true |
| --- | ---: | ---: | ---: | ---: | ---: |
| First acceptance run | 63,867 | 60,981 | 325 | 0 | 2,561 |
| Per-condition audit | 63,869 | 60,973 | 335 | 0 | 2,561 |

| Native condition | Failures among the 335 (overlap included) |
| --- | ---: |
| Linear speed ≤ 0.01 m/s | 333 |
| Angular speed ≤ 0.1 rad/s | 173 |
| Box supported by bin | 0 |
| Robot clear of box | 0 |
| Box within height band | 0 |
| Inside bin footprint on x / y | 0 / 0 |

The exclusive counts were 162 for linear speed alone, 2 for angular speed
alone and 171 for both. The surrogate's looser caps (0.03 m/s and 0.5 rad/s)
explain all 335 audited disagreements. The seven-condition conjunction agreed
with the recorded native predicate on all 73,344 simulated endpoints, including
inactive worlds. The audit passed in 244.29 s. The per-step measurements are in
`runs/wp2_native_audit/test_expert_candidate_agreemen0/surrogate_only.csv`.

The expert comparison scores one-step candidates. At replay start the counter
comes from native success. An imagined step uses the surrogate candidate, so
the two counters can differ on these endpoints.

## 2026-12-10 JST — WP4a banana, shelf place and controller precision

The free-object adapter identifies the native task from its live object and
fixture or takes an explicit task name. It works with native and bank-named
resets. It obtains the loose body, fixture and ordered collider names from
each task's parts manifest. A CPU check compiled the
native entities and compared every selected object and fixture collider name,
including order. Counts were 6 for box/bin, 25 for banana/plate and 41 for
bowl/shelf. Per-world friction still begins with the 12 gripper colliders and
ends with the table top. Each collider contributes its three MuJoCo coefficients.

### Field layouts

The 91 state and 63 delta columns, 7 actions, 39-column actor frame, five-frame
history and first 102 input columns follow the WP2 table above. Context starts
at input column 102. The training controller dtype is now an MDP setting.

| Field | Banana context | Banana input | Shelf context | Shelf input |
| --- | --- | --- | --- | --- |
| fixture_position | 0–3 | 102–105 | 0–3 | 102–105 |
| fixture_rotation | 3–9 | 105–111 | 3–9 | 105–111 |
| body_mass | 9–17 | 111–119 | 9–17 | 111–119 |
| body_inertia | 17–41 | 119–143 | 17–41 | 119–143 |
| body_ipos | 41–65 | 143–167 | 41–65 | 143–167 |
| geom_friction | 65–179 | 167–281 | 65–227 | 167–329 |
| arm_damping | 179–186 | 281–288 | 227–234 | 329–336 |
| arm_armature | 186–193 | 288–295 | 234–241 | 336–343 |
| arm_frictionloss | 193–200 | 295–302 | 241–248 | 343–350 |
| gripper_damping | 200–208 | 302–310 | 248–256 | 350–358 |
| gripper_gain | 208–209 | 310–311 | 256–257 | 358–359 |
| payload | 209–210 | 311–312 | 257–258 | 359–360 |
| cabinet_D | 210–217 | 312–319 | 258–265 | 360–367 |

| Task | Context | Model input | Critic |
| --- | ---: | ---: | ---: |
| banana | 217 | 319 | 503 |
| shelf_place | 265 | 367 | 551 |

### Task rewards and geometry

Banana reaches for the expert's middle-section pinch. Its 39–51 mm opening
band includes the measured 44.49–45.38 mm expert grasps. A held fruit earns
transport toward the orientation-dependent expert goal, centred on the plate
using its rotated footprint. Opening is rewarded near the plate when the
footprint is centred and a hull sample is within 8 mm of the finite landing
surface (5 mm expert gap plus 3 mm servo tolerance). Reaching stops there.
Support for success still requires a sample within 1 mm of the plate.

Shelf place reaches for the rim segment selected by the expert. The 4–14 mm
opening band covers the observed 6.25–10.87 mm rim grasps and the pads must
straddle bowl material. Away from the board the transport score includes the
expert's 270 mm TCP carry height. Over the board it follows the foot-compensated
landing goal. The held bowl can tilt during opening. Final success uses the
native 10° upright limit, board footprint, ±3 mm bottom-centre height band and
the support and release margins. Both tasks retain the 0.03 m/s and 0.5 rad/s
imagined speed caps and the shared ten-step bonus. Their WP-D release tests
require all four pads to clear every object collider enclosure by more than
1 mm. The box task retains its separate 12-collider release test.

The opening bonus has zero forward progress while the object is held. Its
straight-through derivative spans the measured grasp band so the imagined actor
can begin to open at the landing region. In the held-grasp tests the full reward
derivative along increasing opening was +14.285712 reward/m at 45.044 mm for
banana and +16.666668 reward/m at 6.564 mm for shelf. The derivative of this
term is zero outside the landing region and after full opening credit.

The closest bowl contact and banana hull point are selected without retaining
all other candidates in the backward pass. Replaying WP-D's stored expert
trajectories gave the original native-limit candidate counts: 11,757 joint
positives and 21 native-only on 20,480 banana endpoints, and 3,817 joint
positives and 25 native-only on 12,800 shelf endpoints. All exact state-based
conditions matched. These are WP-D geometry checks on its original trajectories.

### Actor rotations

One shelf endpoint had a direct and reconstructed object-in-TCP rotation
only 2.26e-7 rad apart. Principal axis-angle chose opposite axes at the half
turn, giving a 5.90877 rad raw coordinate difference. The actor now chooses
the quaternion whose largest-magnitude component is positive before computing
axis-angle. This represents the exact orientation and moves the sign boundary
away from the frequent top-down half turns. Actor angles can reach 3π/2. The
world model still uses the principal rotation vector for physical increments.
Real observations and imagination use the same actor function. Previously
generated actor frames must be regenerated for this convention. The
actor-loading contract records the sign convention in `coordinates`.

### Setpoint precision

The adapter takes the live controller's setpoint dtype. The standalone MDP
defaults to the upstream evaluation dtype (FP64). Training uses the copied WP-B
FP32 controller. The source SHA-256 of `proto/impedance.py` is
`3751226511a4f41d399f570a236218946814bd0f415761a8e45aa6bbca830211`.
The action and its graph helper are also copied from the tested WP-B prototype.

The measured FP32 accumulator reached a maximum elementwise
`abs(R.transpose(-1,-2) @ R - I)` of 2.82526e-5. Orthogonalizing its stored
columns changes the real controller memory. The FP32 replica keeps both
measured columns and reconstructs the third by cross product. The 3×3
controller products retain native operation order across replay batch sizes and
the MLP's TF32 settings. No additional replay columns are required.

A 12,800-row FP32 diagnostic compared the same captured inputs and actions
against the real FP32 endpoints. Eager max velocity error was 5.36325e-6.
Default Triton floating-point contraction raised the compiled error to
2.17376e-5 with 127 rows above 1e-5. With `TRITON_DEFAULT_FP_FUSION=0`,
full-graph compilation gave 5.36977e-6 and zero rows above tolerance. Set
this variable before compiling training transitions and use a fresh
`TORCHINDUCTOR_CACHE_DIR` when changing it to avoid reusing earlier kernels.

The fresh end-to-end runs used 32 scripted-relative and 32 random-walk
worlds, layout seeds 17–80 and action seed 219. Each precision ran for 200
policy steps. In both runs the previous action, clock and streak were exact.
The eager command maxima were identical for the MLP TF32 switch off and on.
The largest raw actor coordinate error was 2.86103e-6 in both cases.

| Source and replica | Max position | Max rotation-column entry | Max velocity | Max tendon |
| --- | ---: | ---: | ---: | ---: |
| FP32 training, eager | 0 | 1.46218e-7 | 8.94722e-6 | 6.85454e-7 |
| FP32 training, fullgraph with fusion disabled | 5.96047e-8 | 1.46218e-7 | 8.94722e-6 | 6.85454e-7 |
| FP64 evaluation, eager | 5.96047e-8 | 5.96047e-8 | 2.76929e-6 | 6.85454e-7 |

### Reproduction

Run from `proto/` with the sibling KUKA package and assets. The reference
tests use that installed package throughout. Use fresh run and compiler cache
directories when repeating the recorded runs.

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1
P=../../CLab-kuka/.venv/bin/python
"$P" -m pytest --rootdir=. -s -q test_setpoint_precision.py
"$P" -m pytest --rootdir=. -s -q test_kuka_mdp.py::test_actor_axis_angle_across_half_turn test_free_object_rewards.py test_task_geometry.py
"$P" -m pytest --rootdir=. -s -q --basetemp=../runs/wp4_experts test_free_object_mdp.py
"$P" -m pytest --rootdir=. -s -q test_kuka_mdp.py::test_randomized_context_and_terminal_snapshot test_kuka_mdp.py::test_positive_candidate_survives_autoreset
export TRITON_DEFAULT_FP_FUSION=0 TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
"$P" test_free_object_mdp.py bench shelf_place
"$P" test_free_object_mdp.py bench banana
../../CLab-kuka/.venv/bin/ruff check ../src .
```

The precision nodes were run separately. Training passed in 81.64 s and
evaluation passed in 58.38 s. The final CPU gradient, half-turn and geometry
suite passed 19 tests in 8.31 s. The CPU kinematics and task geometry regressions
passed 16 cases.

The production task factory loaded the read-only actor contract without
installing a recorder. Four live factory, randomized-physics and terminal
snapshot tests passed in 18.08 s. In the positive-candidate test, an autoreset
cleared both worlds' live counters. The saved terminal candidate was
`[True, False]` and the saved streak was `[1, 0]`.
In this prototype the tests call the KUKA capture installer explicitly. When
moving the adapter into the training package, point the retained task factory's
`configure_supermimic` at that installer.

### Task acceptance

Each mixed trace contains 12,800 real transitions (64 worlds × 200 steps).
The object, fixture, TCP site and measured tendon supply the independent actor
reference. The actor and integration maxima below are identical with TF32 on
and off. The setpoint columns describe the upstream FP64 evaluation controller,
with states stored in FP32. The dedicated training-dtype trace is reported above.

| Maximum error on the mixed trace | Banana | Shelf place |
| --- | ---: | ---: |
| Raw actor frame | 3.33786e-6 | 1.43051e-6 |
| Predicted fields after measured delta integration | 2.98023e-7 | 2.98023e-7 |
| Setpoint position / rotation entries | 5.96046e-8 / 5.96046e-8 | 5.96046e-8 / 5.96046e-8 |
| Setpoint velocity | 2.29944e-6 | 4.24916e-6 |
| Tendon target | 6.85453e-7 | 6.85453e-7 |
| Previous action / clock / success count | 0 / 0 / 0 | 0 / 0 / 0 |

The expert audit used nominal dynamics, relative actions converted from the
standard expert, layout seeds 0–255, and four batches of 64. It saves the full
per-world states, native condition flags and speeds. Only active world-steps
through the tenth consecutive native hit or episode horizon contribute. Shelf
used the native graph step. Banana used the native eager step to preserve the
plate sensor's 50-substep contact history.

Shelf place yielded 63,382 joint negatives, 3 surrogate-only, 190 native-only
and 2,370 joint positives over 65,945 active steps. All 256 experts completed
the native hold. The three surrogate-only angular speeds were 0.10128, 0.10400
and 0.10186 rad/s (native cap 0.1). All passed native x, y, height, tilt, linear
speed, support and release. In all 190 native-only steps the sole failing
imagined condition was pad clearance. In 130 cases the estimated clearance was
positive and below 1 mm. In the other 60 the pad and a bowl enclosure overlapped
or touched. The estimated signed gap ranged from −1.694 to +0.938 mm across
182 episodes, with median +0.160 mm.

Banana yielded 61,704 joint negatives, 384 surrogate-only, 182 native-only
and 2,631 joint positives over 64,901 active steps. All 256 experts completed
the native hold. Every surrogate-only step failed only the native angular-speed
limit (measured 0.10014–0.49566 rad/s). Every native-only step failed only the
imagined release clearance. The estimated gap was positive but below 1 mm in 56
cases and nonpositive in 126. The median was −0.732 mm (range −7.206 to +0.997 mm).
There were zero disagreements attributable to the native plate-contact history,
height, footprint, robot touch or linear speed on these rollouts.

Both audits reconstructed their combined candidates from the individual
conditions with zero mismatches. A final CPU replay of the four banana
cohorts matched every GPU disagreement by layout seed, step, direction and
failed condition (566/566).

Both task MDPs also completed one unchanged eight-step world-model update
and one 16-step actor/critic update on 20 × 8 rows of their respective
mixed traces. This CPU interface test used the same small MLPs, seed and
zero replay reward placeholders as WP2. World-model loss and policy gradient
norm were 24.206326 / 0.024394 for banana and 27.342901 / 0.037927 for shelf.

The gradient test differentiated a 16-step return through a randomly
initialized world model on four worlds, with seven action dimensions per
step. The table reports the CUDA derivatives on the final implementation.

| Task | Finite derivatives | Max absolute derivative | Min absolute gripper derivative at zero | Min absolute saturated pose derivative |
| --- | ---: | ---: | ---: | ---: |
| banana | 448/448 | 0.29774204 | 1.1177215e-4 | 0.0046443148 |
| shelf_place | 448/448 | 1.5386305 | 3.096927e-5 | 0.0046443148 |

### Compiled transition timing

Each measurement includes inputs, integration, reward with the action bound,
termination and history advancement for 4,096 rows. The MLP is excluded.
Both runs used an FP32 replica, `torch.compile(fullgraph=True)`, fusion disabled,
three warmups per mode and ten alternating CUDA-event samples per mode.
Both timings were contended. The RTX 4090 reported 100% utilization immediately
before launch with three other compute processes for banana and five for shelf.
The exclusive GPU lock was absent before both launches.

| Task | Eager median [range], ms | Compiled median [range], ms | Peak PyTorch allocation |
| --- | --- | --- | ---: |
| banana | 120.612 [56.935, 163.932] | 21.319 [16.795, 30.503] | 199.8 MiB |
| shelf_place | 120.367 [66.079, 137.389] | 37.543 [31.271, 51.796] | 192.9 MiB |

For both tasks, eager and compiled maxima by output were 2.981e-8 for model
inputs, 5.961e-8 for the next state, 3.815e-6 for reward, zero for termination
and 1.193e-6 for the observation. The initial banana compile failed because
AOT assigned duplicate constant sources to repeated accesses of the hull
tensor. Caching the hull and its footprint centre as a tuple resolved the
full-graph compile. Fresh compilation and benchmarking took 108.92 s for
banana and 115.00 s for shelf.

## 2026-12-10 JST — WP4b articulated MDP prototypes

Implemented the two passive-hinge MDPs against the installed CLab-kuka package.
The starting revision was `a830abe` on `kuka-wpF`. The actor uses the knob body
or vertical door pull relative to its goal key frame, measured TCP and previous
action. The knob goal points the stripe at the robot base. The door goal is 45°,
and its native opening condition starts at 40°.

### Fields and units

Each range is zero-based and half-open. State and model increments use radians,
radians/s and SI controller units. Stored rotations are the first two matrix
columns, local to base. The model input starts with state columns 0–69. Its
metric output covers state columns 0–53 in the same order.

| State or model input field | State | Input | Predicted increment |
| --- | --- | --- | --- |
| Arm q, dq | 0–7, 7–14 | same | same |
| Gripper q, dq | 14–22, 22–30 | same | same |
| Hinge q, dq | 30–31, 31–32 | same | same |
| q_des, qdot_des, command_velocity | 32–39, 39–46, 46–53 | same | same |
| Setpoint position, rotation, velocity | 53–56, 56–62, 62–68 | same | analytic |
| Gripper tendon target | 68–69 | same | analytic |
| Previous raw action, clock, imagined success streak | 69–76, 76–77, 77–78 | — | analytic |
| Setpoint translation, base-frame turn | — | 69–72, 72–75 | — |
| New setpoint velocity, tendon target | — | 75–81, 81–82 | — |
| Scaled pose delta, binary open | — | 82–88, 88–89 | — |
| Episode context | — | 89–246 knob, 89–276 door | — |

| Episode field | Knob context | Door context |
| --- | --- | --- |
| Fixture position, rotation | 0–3, 3–9 | 0–3, 3–9 |
| Body masses, principal inertias, local CoMs | 9–17, 17–41, 41–65 | 9–17, 17–41, 41–65 |
| Geom friction triples | 65–116 | 65–146 |
| Arm damping, armature, frictionloss | 116–123, 123–130, 130–137 | 146–153, 153–160, 160–167 |
| Gripper damping, actuator gain | 137–145, 145–146 | 167–175, 175–176 |
| Added payload, cabinet D | 146–147, 147–154 | 176–177, 177–184 |
| Hinge damping, armature, frictionloss | 154–155, 155–156, 156–157 | 184–185, 185–186, 186–187 |

The moving knob or door body precedes iiwa links 1–7. Friction contains sliding,
torsional and rolling coefficients for all 12 moving finger/pad geoms, the
fixture and tabletop. The four knob geoms cover the base, collar, grip and stripe.
The 14 door geoms cover carcass (5), display (1), dial (1), door (4) and handle
(3). The actor frame is 39 columns, its five-frame history 195. Critic widths
are 430 for the knob and 460 for the door.

### Capture, reward and geometry

- The capture reads unwrapped hinge coordinates and velocities from the fixture
  entity, including compliance at a physical stop. Real success and episode
  termination use the native contact predicate and its hold. The articulated
  replay state carries its own consecutive geometric-candidate count. The bare
  expert env advances that count after sensing. With autoreset, the metric
  advances and saves it before resetting the finished rows. Repeated reads
  do not advance either streak.
- Measured increments use a float64 subtraction so integrating a small velocity
  across a sign reversal recovers the float32 endpoint exactly. The model's
  normalizer, predicted increments, rollout state and loss stay in float32.
  Only measured targets take this path. The setpoint replica remains WP2's.
- Native contact can end before the required 1 mm clearance. On an initial
  mixed trace, a finger mesh's enclosing box also overlapped the knob skirt
  or the pull bar after the real mesh had cleared it. In addition to the
  12-collider separating-axis checks, project the true moving finger hulls onto
  the shared face normals of the swung door and pull, or onto the pinch, tangent
  and hinge axes of the knob cylinder. In the original 112 knob and 188 door native-only mixed
  steps this resolved 101 and 156 false vetoes respectively. The other 11
  and 32 failed a CPU MuJoCo contact probe at a 1 mm collision margin.
  Over 400 expert steps, the pull's upper return and the door's upper frame
  also entered the enclosures. In door seeds 0–63, refining the vertical bar
  alone left 161 false vetoes before native termination and 37 afterward.
  The final implementation projects each hull once and compares its bounds
  separately to all seven moving boxes. Each retains its own centre and size.
- A grasp requires both jaws near the moving grip, the key axis between them
  and a pad opening within 2 mm of the grip width. On 32 varied WP-D expert
  episodes per task the openings of moving, touched fixtures spanned
  56.86–57.18 mm for the knob and 14.58–14.82 mm for the door. The knob pads
  span its skirt. Reaching uses the knob's pre-wound wrist or either equivalent
  door pinch orientation. Transport uses WP-D's far and near angular kernels.
  Both tasks use the native 0.1 rad/s speed cap. After the angular goal,
  opening earns up to 0.2, and 20 mm of settled retreat beyond the 1 mm
  clearance earns up to 0.05. Early opening costs 2 on the pre-step grasp.
  The shared workspace, spring-load and action costs still apply.
- At a half turn, independent FK and MuJoCo readings can select opposite signs
  of the same quaternion. The first box regression exhibited a raw actor
  coordinate discrepancy of 6.283185. Actor pose encoding now keeps the
  largest quaternion component positive within one policy rotation (about
  0.1 rad) of π. This rotates through π continuously in a top-down grasp.
  Measured targets, controller rotation increments and the underlying poses
  retain their definitions.

### Reproduction

Run from `proto/` with the sibling CLab-kuka environment. The mixed run uses
layout seeds 17–80, action seed 219, 32 recentered random worlds and 32
absolute experts converted to relative commands. Independent readings use
the TCP site, measured tendon, moving knob body or pull-bar geom. The door
goal rotates the measured bar about the measured pivot. Check raw actor
coordinates and integrator errors with TF32 both enabled and disabled.

The expert run uses the nominal plant and standard relative-converted expert on
seeds 0–255 in four batches of 64. Record all 380 knob or 400 door policy steps
for every world. Score one-step confusion through the tenth native hit or
timeout. Score each predicate's ten-step episode hold over the full horizon.
The CLI can replay the saved batches after a change in the geometric proxy.

```bash
cd proto
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
KUKA_PYTHON=../../CLab-kuka/.venv/bin/python
for task in knob_turn door_open; do
  for check in test_live_mixed test_expert_agreement test_articulated_context; do
    while test -e ../../supermimic_manipulation/runs/gpu_exclusive.lock; do sleep 30; done
    "$KUKA_PYTHON" -m pytest --rootdir=. -s -q \
      --basetemp="../runs/wpf/${check}_${task}_data" "test_articulated_mdp.py::${check}[${task}]" || exit 1
  done
  records=(../runs/wpf/test_expert_agreement_${task}_data/*0/${task}_{0,64,128,192}.pt)
  CUDA_VISIBLE_DEVICES= "$KUKA_PYTHON" test_articulated_mdp.py "$task" \
    --replay "${records[@]}" --audit "../runs/wpf/${task}_final.csv" || exit 1
  while test -e ../../supermimic_manipulation/runs/gpu_exclusive.lock; do sleep 30; done
  "$KUKA_PYTHON" test_articulated_mdp.py "$task" --replay "${records[@]}" \
    --replay-device cuda --audit "../runs/wpf/${task}_final_cuda.csv" || exit 1
  cmp "../runs/wpf/${task}_final.csv" "../runs/wpf/${task}_final_cuda.csv" || exit 1
  while test -e ../../supermimic_manipulation/runs/gpu_exclusive.lock; do sleep 30; done
  nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv
  TORCHINDUCTOR_COMPILE_THREADS=1 "$KUKA_PYTHON" -u test_articulated_mdp.py "$task" || exit 1
done
"$KUKA_PYTHON" -m pytest --rootdir=. -s -q test_articulated_mdp.py::test_grasp_release_and_success \
  test_articulated_mdp.py::test_imagined_gradients test_articulated_mdp.py::test_hinge_streak_across_partial_autoreset
"$KUKA_PYTHON" -m pytest --rootdir=. -s -q test_kuka_mdp.py
CUDA_VISIBLE_DEVICES= "$KUKA_PYTHON" -m pytest --rootdir=. -q test_task_geometry.py
../../CLab-kuka/.venv/bin/ruff check ../src .
```

### Expert candidate agreement

This table uses the final hull projections on the same recorded physics
endpoints. CPU and CUDA replay produced byte-identical per-step disagreement
CSVs for both tasks. The live runs each captured one substep graph and used zero eager
retries. The knob supplied 1,520 vector steps and the door 1,600. Full-horizon
native and surrogate holds were 256/256 for both tasks.

| Task and layout seeds | Both false | Surrogate only | Native only | Both true |
| --- | ---: | ---: | ---: | ---: |
| Knob 0–63 | 14,040 | 0 | 64 | 576 |
| Knob 64–127 | 13,620 | 0 | 64 | 576 |
| Knob 128–191 | 14,218 | 0 | 64 | 576 |
| Knob 192–255 | 13,580 | 0 | 64 | 576 |
| **Knob total, 58,018 active steps** | **55,458** | **0** | **256** | **2,304** |
| Door 0–63 | 11,860 | 0 | 64 | 576 |
| Door 64–127 | 11,825 | 0 | 64 | 576 |
| Door 128–191 | 11,788 | 0 | 64 | 576 |
| Door 192–255 | 11,826 | 0 | 64 | 576 |
| **Door total, 49,859 active steps** | **47,299** | **0** | **256** | **2,304** |

There were zero failed native conditions among surrogate positives. On all 512
native-only steps the native angle, speed and release conditions passed. The
surrogate angle and speed passed, and its 1 mm clearance failed. There was one
such step per episode. Among closed commands in contact during the expert turn
or swing, the grasp gate passed 23,887/23,887 knob and 16,384/16,384 door
endpoints. The 5th/50th/95th opening percentiles were 56.917/56.967/57.017 mm
and 14.691/14.757/14.762 mm respectively.

Across all 97,280 knob endpoints, counts in the same column order were
55,458 / 0 / 256 / 41,566. Across all 102,400 door endpoints they were
47,299 / 0 / 288 / 54,813. The door had 32 further native-only steps
during retreat after native success (5, 8, 10 and 9 by seed batch). A CPU
MuJoCo probe with a 1 mm finger contact margin found actual pad-to-pull
proximity on all 256 active door disagreements. On those 32 subsequent
steps the spring link had cleared the upper door frame, while the separating
axes still gave a conservative lower bound.

### Compiled transition

Both 4,096-row CUDA benchmarks were contended. The knob run started with
9,076 MiB free and 99% utilization, the door run with 12,152 MiB and 99%.
Three warmups per implementation preceded ten paired forward samples in
alternating order. The transition includes inputs, integration, the complete
shaped reward, done, raw-action bound cost and history. Physics, MLP time and
compilation are excluded.

| Task | Eager median [min, max] ms | Full-graph compiled median [min, max] ms |
| --- | --- | --- |
| Knob | 311.225 [200.599, 409.015] | 69.431 [55.966, 109.285] |
| Door | 378.093 [214.945, 593.526] | 105.231 [74.600, 139.236] |

Both tasks' maximum eager/compiled discrepancies were 0 for model inputs,
0 for integrated state, 3.815e−6 for reward, 0 for done and 9.537e−7 for
actor history.

### Live reconstruction and gradients

Each column below is a maximum over 12,800 live transitions. TF32 on and off
gave the same maxima for each task. The 53 predicted fields and three
bookkeeping fields matched bit for bit. The 39-column actor comparison used
raw axis-angle coordinates.

| Check | Knob | Door |
| --- | ---: | ---: |
| Actor frame | 1.31131e−6 | 1.19210e−6 |
| Predicted plant and coupled controller | 0 | 0 |
| Analytic setpoint position / rotation entries | 5.96047e−8 / 5.96047e−8 | 5.96047e−8 / 5.96047e−8 |
| Analytic setpoint velocity | 2.27837e−6 | 3.32832e−6 |
| Gripper target | 6.85454e−7 | 6.85454e−7 |
| Previous action / clock / imagined streak | 0 / 0 / 0 | 0 / 0 / 0 |

The two 64-world tests passed in 112.18 s and 278.51 s. The two-world
per-task context tests passed in 9.37 s and 11.77 s, including distinct
per-world changes to all three hinge coefficients. The two-door partial
autoreset test passed in 8.20 s. The native tenth hit ended only one row,
its imagined terminal count of 2 survived, and a repeated read left the
live counts at [0, 2].

| Random frozen MLP, 16 steps × 4 rows × 7 actions | Knob CPU | Knob CUDA | Door CPU | Door CUDA |
| --- | ---: | ---: | ---: | ---: |
| Finite action gradients | 448/448 | 448/448 | 448/448 | 448/448 |
| Min absolute derivative at raw gripper zero | 0.00215149 | 0.00225213 | 0.00299018 | 0.00295109 |
| Min absolute derivative at saturated pose axes | 0.00464431 | 0.00464431 | 0.00464431 | 0.00464431 |
| Max absolute action derivative | 1.15657 | 0.46695 | 0.12599 | 0.51713 |

Initial door-hinge return derivatives at 0° and 110° were +0.95630 and
+0.62772 on CPU, +1.04053 and +0.69005 on CUDA. The continuous knob was
initialized at both −π and +π. The four gradient cases passed in 12.99 s.
The focused reward tests also verified the raw early-opening derivative
[0, −1, −1, −1] at commands [−2, −0.5, 0, 3], withdrawal credit after
opening, and one +10 event on the tenth consecutive hit.

### WP2 regression and scope

The full box MDP test file passed all 8 cases in 652.09 s. The box actor's
maximum raw error was 9.537e−7 under both TF32 settings. All 256 box expert
episodes reached native success. Its active confusion was 60,980 / 325 / 0 /
2,560, with zero native-component conjunction mismatches on 73,344 simulated
endpoints. The two-world randomized context and pre-autoreset snapshot checks
also passed. The 9 WP-D geometry tests and 2 task-specific reward regressions
passed together in 2.98 s. Ruff passed for `src` and `proto`.

The live reference here is upstream's installed float64 impedance controller.
Porting and measuring the training controller's float32 setpoint replica
belongs to the separate precision change. This prototype measures expert
trajectories and imagined transitions. Policy training and evaluation remain
in the integrated work package.

## 2026-12-10 JST — five-task prototype consolidation

Merged the accepted WP4b hinge models (`42b6125`) into WP4a (`6599ee4`).
Each task now uses the same `KukaAdapter`, actor frame, setpoint replica and
history update. The moving object and fixture determine the live state
layout and context. On the two hinge tasks, the native hold still governs
real termination while the 1 mm clearance predicate advances the replay
streak. All five tasks take their controller precision from the live action term.

For collision checks against several parts, the shared separating-axis
function refines the distance to each part with that part's mesh projection
before taking the minimum over the parts. Banana and shelf still evaluate the
closest pair in blocks. The actor uses the same largest-quaternion-component
sign convention for the free objects, knob body and door pull. Kinematics
retains the measured FP32 ramp and exports the gripper mesh bounds used by
the hinge contact tests.

| Task | State | Context | Input | Delta | Actor history | Critic |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| box_in_bin | 91 | 160 | 262 | 63 | 195 | 446 |
| banana | 91 | 217 | 319 | 63 | 195 | 503 |
| shelf_place | 91 | 265 | 367 | 63 | 195 | 551 |
| knob_turn | 78 | 157 | 246 | 53 | 195 | 430 |
| door_open | 78 | 187 | 276 | 53 | 195 | 460 |

### Consolidated verification commands

From `proto/`, the installed KUKA interpreter supplies the authoritative cell
and assets. Each live test runs at most 64 worlds. The original wrapper
checked the lock before launch, leaving an interval before CUDA initialized.
The later production harness reserves the lock throughout each process.

```bash
p=../../CLab-kuka/.venv/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TRITON_DEFAULT_FP_FUSION=0 TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$(mktemp -d)"
"$p" -B -m pytest --rootdir=. --collect-only -q
for module in test_task_geometry test_kinematics test_free_object_rewards \
              test_articulated_mdp test_kuka_mdp test_setpoint_precision test_free_object_mdp; do
    "$p" -B -m pytest --rootdir=. -s -q "$module.py" || exit 1
done
records=(../../smm-wpD/runs/wpd/{box_in_bin,banana,shelf_place,knob_turn,door_open}.pt)
for device in cpu cuda; do
    "$p" -B test_task_geometry.py compare --device "$device" "${records[@]}" || exit 1
done
"$p" -B -c 'import torch, pytest; torch.set_default_device("cuda"); raise SystemExit(pytest.main(["--rootdir=.", "-s", "-q", "test_task_geometry.py"]))'
"$p" -B test_kinematics.py
"$p" -B test_kuka_mdp.py
for task in knob_turn door_open; do "$p" -B test_articulated_mdp.py "$task" || exit 1; done
for task in banana shelf_place; do "$p" -B test_free_object_mdp.py bench "$task" || exit 1; done
../../CLab-kuka/.venv/bin/ruff check ../src .
```

Each unchanged SuperMimic agent completed one eight-step model update and
one 16-step actor/critic update on 20 real transitions from eight worlds.
The CPU smoke used seed 447, batch size four and zero replay reward and done
placeholders. Return and termination in imagination used each task's MDP.
The box trace came from the FP32 training controller. The four other traces
came from the native FP64 controller. The smoke harness and per-task logs
are under `runs/wp4_merge/` (`bash ../runs/wp4_merge/agent_smoke.sh`).

| Task | World-model loss | Policy gradient norm |
| --- | ---: | ---: |
| box_in_bin | 21.017937 | 0.033252 |
| banana | 24.206326 | 0.024394 |
| shelf_place | 27.342901 | 0.037927 |
| knob_turn | 18.119099 | 0.042552 |
| door_open | 37.409206 | 0.039849 |

The WP-D replay checked 71,040 recorded endpoints (32 seeds per task).
All 364,160 exact condition comparisons matched on CPU and again on CUDA.
The maximum pose discrepancies were 1.229e-7 m and 6.109e-7 rad on CPU,
and 1.335e-7 m and 5.128e-7 rad on CUDA.

Re-evaluating WP4a and WP4b's saved expert states with the merged MDP
reproduced all 1,271 disagreement rows, including their seed, step, direction,
failed condition and order (566 banana, 193 shelf, 256 knob and 256 door).
On fresh knob episodes, the native release sensor cleared at step 236 for
seed 30, one step earlier than in WP4b. This was the only native candidate
that changed over the 97,280 endpoints. The episode ended at step 245 in
the fresh run and 246 in the original. The other 255 completion times matched.

The fresh box expert run produced 334 surrogate-only steps. Its native
condition audit found 172 failures of linear speed alone, one of angular
speed alone, and 161 of both. Footprint, height, bin support and robot release
passed in all 334. There were zero native-only steps. Comparing the CSV with
WP4b's 325-step box regression, 306 seed/step pairs appeared in both files.
The measured native velocities differed at all 306 shared pairs. Both live
runs completed all 256 episodes.

Each fresh mixed-action trace includes 64 worlds and 200 policy steps. The
table shows maximum absolute errors against independent actor reads and
measured post-step states. All three bookkeeping fields matched exactly in
each task. Repeating the checks with TF32 enabled gave the same values.

| Task | Raw actor frame | Integrated predicted fields | Setpoint velocity |
| --- | ---: | ---: | ---: |
| box_in_bin | 3.338e-6 | 2.384e-7 | 2.803e-6 |
| banana | 1.907e-6 | 2.980e-7 | 5.895e-7 |
| shelf_place | 2.861e-6 | 2.980e-7 | 4.249e-6 |
| knob_turn | 2.384e-6 | 0 | 2.279e-6 |
| door_open | 1.192e-6 | 0 | 3.327e-6 |

On the separate 12,800-step FP32 controller trace, maximum setpoint
velocity error was 4.798e-6 eager and 4.813e-6 compiled. The largest
compiled errors in position, rotation entries and tendon target were
5.960e-8, 1.462e-7 and 6.855e-7. The FP64 evaluation trace gave a
maximum velocity error of 2.616e-6.

All 64 collected pytest cases passed. The additional CUDA-default geometry
run passed the same nine geometry cases on the GPU.

| Prototype test file | Passed | Elapsed (s) |
| --- | ---: | ---: |
| test_kinematics.py | 12 | 118.56 |
| test_task_geometry.py | 9 | 2.78 CPU, 4.80 CUDA |
| test_kuka_mdp.py | 12 | 370.62 |
| test_free_object_rewards.py | 8 | 2.69 |
| test_free_object_mdp.py | 8 | 351.41 |
| test_articulated_mdp.py | 13 | 1756.84 |
| test_setpoint_precision.py | 2 | 182.86 |

All 1,280 fresh expert episodes reached native success, using 256 seeds per
task. The following counts cover active steps through native success or the
time limit. The training monitor `candidate_surrogate_only` uses the same
candidate comparison. For banana and shelf every surrogate-only step exceeded
the native angular speed cap. In every native-only step across all five tasks,
the sole failing imagined condition was release clearance.

| Task | Neither | Surrogate only | Native only | Both |
| --- | ---: | ---: | ---: | ---: |
| box_in_bin | 60,972 | 334 | 0 | 2,560 |
| banana | 61,712 | 378 | 178 | 2,633 |
| shelf_place | 63,392 | 1 | 183 | 2,377 |
| knob_turn | 55,457 | 0 | 256 | 2,304 |
| door_open | 47,299 | 0 | 256 | 2,304 |

On four FP32 rows per task, CPU `torch.compile(backend="aot_eager",
fullgraph=True)` and eager execution agreed exactly on all five transition
outputs (inputs, integrated state, bounded reward, termination and actor
history). The run used seed 151 and CUDA disabled. The harness and output
are `runs/wp4_merge/cpu_aot_parity.py` and `cpu_aot_parity.log`.

The consolidation timing harness completed the kinematics and box measurements.
Its knob timing overlapped an external performance measurement and is excluded.
The queue stopped there. The WP4a and WP4b sections contain the original
per-task compiled timing measurements with their occupancy labels.

## 2026-12-10 JST — Five-task port into the training package

Merge `4bc6c29` joins the five-task prototype (`f165c2d`) to the integrated
training environment (`f6cfa51`). The five task bindings use the same actor
frame and relative-action controller replica. The free-object MDPs share
grasp, carry and release shaping. The articulated MDPs share hinge capture and
an independently reset imagined success streak. Native sensors determine real
success, including at a partial autoreset. Both adapter constructor and runner
interfaces follow the integrated environment. Timeouts bootstrap as before.

CPU checks from the repository root:

```bash
CUDA_VISIBLE_DEVICES='' uv sync --locked --extra dev
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B -m pytest -m 'not gpu' -q --tb=short
.venv/bin/ruff check src tests
```

The packaged CPU suite passed 116 cases, with 10 GPU-marked cases deselected,
in 28.34 s. Ruff reported `All checks passed!`. The independent actor and
dynamics half-turn check exercises the raw coordinates on both sides of π.
A two-world door test produced native termination in one world. The captured
terminal replay streaks were [2, 2], the live streaks after autoreset were
[0, 2], and the explicit reset of the remaining world produced [0, 0].

On 200 recorded transitions per new task, the package reproduced the prototype
exactly for inputs, deltas, integration, reward, done, actor and critic in
both controller dtypes. All 1,792 action gradients through the FP32 16-step
return were finite. A CPU full-graph AOT check on four rows per new task
matched eager execution on every output. The CPU diagnostics are
`runs/wp4_merge/package_mdp_parity.py` and `package_mdp_aot.py`.
Production native geometry on 71,040 archived endpoints matched every exact
native condition. On 64 separate direct MuJoCo reconstructions per new task,
the largest raw actor-frame discrepancy was 9.537e-7 for each task.
The sensor config, frame and two measured reward terms for box in bin matched
the integration parent exactly on 64 endpoints.

The coordinator reported that the optional merged-prototype knob timing
overlapped another performance run. Exclude that timing from performance
comparisons. The production acceptance harness polls every 30 seconds for
the shared lock, reserves it atomically before launching each CUDA process,
and releases its own reservation after the process exits. CPU-only checks
and tiny-bank collectors run with CUDA masked.

### Native CLI acceptance

Each release smoke used the default seed 0, 32 CUDA worlds, 23 vector steps,
three iterations and the task's four saved reset categories plus the native
layout reset. Banana, shelf and box used WP-C's 16,000-row training banks.
The knob bank was partial and the door bank unavailable at launch. The two
local banks each contained two validated states per category; all four native
expert episodes completed in each CPU collection. These are integration smokes
on the training banks, distinct from the 256-episode expert audits above.

```bash
# From the worktree root; CUDA is disabled for these collectors.
for task in knob_turn door_open; do
  CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    .venv/bin/clab resets collect --task "$task" --device cpu --per-category 2 \
    --num-envs 4 --out "runs/wp4_integrated/${task}_tiny.pt"
done

# The reservation wrapper waits before launching each CLI process.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 TRITON_DEFAULT_FP_FUSION=0
for task in banana shelf_place knob_turn door_open box_in_bin; do
  bank="../supermimic_manipulation/banks/$task/train.pt"
  case "$task" in knob_turn|door_open) bank="runs/wp4_integrated/${task}_tiny.pt" ;; esac
  label="$task"
  if [ "$task" = shelf_place ]; then label=shelf_place-capacity; fi
  python3 runs/wp4_integrated/reserve.py "$label" .venv/bin/clab train supermimic \
    --task "$task" --smoke --reset-bank "$bank" --output "runs/wp4_integrated/smoke-$label"
done
```

Each completion report recorded 736 real transitions, three model updates, a
successful checkpoint reload and one further finite model and policy update.
All five reported zero divergence, physics-overflow and contact-match-overflow
world-steps. Their logs had zero contact-match warnings on the accepted runs.
The MDP field slices are saved in each run's `params/mdp.json`. All tasks have
seven actions and 195 actor observations. Each confusion count below is per real
transition. “Both” means both the native and surrogate candidate fired.

| Task | State / context / input / delta / critic | Max native actor error | Neither | Surrogate only | Native only | Both |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| box_in_bin | 91 / 160 / 262 / 63 / 446 | 9.537e-7 | 736 | 0 | 0 | 0 |
| banana | 91 / 217 / 319 / 63 / 503 | 1.431e-6 | 736 | 0 | 0 | 0 |
| shelf_place | 91 / 265 / 367 / 63 / 551 | 9.537e-7 | 716 | 4 | 0 | 16 |
| knob_turn | 78 / 157 / 246 / 53 / 430 | 1.431e-6 | 736 | 0 | 0 | 0 |
| door_open | 78 / 187 / 276 / 53 / 460 | 9.537e-7 | 722 | 0 | 10 | 4 |

The first shelf smoke printed 9,120 contact-match warnings during CUDA graph
initialization, before collection started. At the default placement, a CPU
Warp forward found 115 robot/bowl and 97 bowl/shelf matches per world. The
workspace held 64 matches per sensor. Each warning printed the zero-based slot
of a discarded match, up through 114. The training and play shelf configs now
use the task's nominal 256-contact budget for each sensor. Repeating the same CLI
smoke with the same bank and seed produced zero warnings. The first run remains
in `runs/wp4_integrated/smoke-shelf_place`; the accepted run uses
`smoke-shelf_place-capacity`.

In a separate CPU check the saved actors and normalizers for all five tasks
loaded into clean FP64 play environments. The command was
`CUDA_VISIBLE_DEVICES='' .venv/bin/python -B runs/wp4_integrated/check_eval.py banana shelf_place knob_turn door_open box_in_bin`.
Each actor produced 14 finite action components over two worlds. The maximum
one-step observation errors in that order were 1.192e-7, 2.384e-7, 4.768e-7,
4.768e-7 and 1.364e-7.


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

## 2026-12-10 JST — five-task integration and continuous actor observations

Integrated the production package from `kuka-wpE` at `61fe296` over
`39683a7`. The separate `proto/` source and test copies remain readable on
the accepted prototype branch. A reset regression exposed a hinge success streak
from the previous episode in the first new critic observation. The metrics
reset now clears it before the observation manager runs and leaves the
terminal POST snapshot intact.

The coordinator supplied a top-down yaw counterexample at 89.9° and 90.1°
for the largest-quaternion-component sign convention. All five actors now
use four poses of nine components each: xyz in metres, rotation column 0,
then column 1. Each of five frames also contains the seven previous actions,
seven arm positions and one gripper driver angle, for 255 actor inputs.
MuJoCo site measurements provide the real TCP orientation independently of
the learner's FK. World-model rotation increments still use shortest-turn
vectors. Former 195-input actor checkpoints and their normalization buffers
belong to the earlier representation. Native success, bank state and the
plant-prediction targets are unchanged.

The old-format fourth curve (the second compiled trial) finished. The queued
third eager trial was cancelled on the change of actor coordinates, before it
launched training. The `matched-*` directories above record the original
195-input experiments. For the final representation use fresh seed-0 runs in
`runs/wpp1/6d`, identical collection and training budgets, and the same
whole-curve RMS log-loss statistic. Five prespecified runs (three eager and
two compiled) give within-mode repeat estimates for both modes. The held-out
validation worlds remain excluded from model fits.

The CUDA learner selects a separate `clab-no-fma` Inductor kernel cache and
sets `TRITON_DEFAULT_FP_FUSION=0` before compilation, as required for the
controller replica. Masked normalizer updates convert the articulated
double-precision training targets to FP32 before accumulating moments, as
the row-wise normalizer did.

## 2026-12-10 JST — shared articulated geometry for policy gradients

The articulated reward and candidate now use the same POST hand FK, hinge
geometry and signed release margin. The collision calculation retains every
pad, box, separating axis and original tie derivative. On the door, six
fixed boxes share one set of assembly axes and seven swinging boxes share
the other, so the calculation can reuse the pad-axis projections across
each assembly. The detached PRE grasp condition needs no derivative.

Both sides of the comparison used the new 6D observations. In a CPU replay
of 753 recorded transitions per hinge against `61fe296`, the features,
plant and controller endpoints, success streaks, release margin, rewards,
terminals and actor frames all matched exactly. There were 14 positive knob
candidates and 25 positive door candidates. In 16-step differentiation from
32 recorded starts per hinge, every step reward, termination, final state,
actor history and discounted return matched. Relative policy-gradient L2
differences were 1.34e-7 for knob and 8.25e-8 for door. All five tasks' 8-step
supervised losses also matched exactly on 32 recorded windows each, with a
maximum parameter-gradient difference of 9.32e-10. Outputs are in
`runs/wpp1/articulated/6d/{before,after,bptt-before,bptt-after,fit-before,fit-after}.log`.

Across four CPU environments per task (seeds 47, 53, 59 and 61), eight
actions drawn with seed 713 gave maximum raw native reconstruction errors
3.58e-7 (box, banana and shelf), 2.38e-7 (knob) and 2.98e-7 (door).
The actor was 51 values per frame and 255 per history in every case.

Five independent GPU `clab train supermimic --task TASK --smoke --seed 0
--reset-bank BANK --output runs/wpp1/merged-smoke-TASK` runs used the three
full free-object training banks and the validated small knob and door banks
from WP4a. Their SHA-256 prefixes were `52fba1cc`, `879f3bb5`, `c89f9123`,
`4879dac6` and `b2ca6dca`, respectively. All reached iteration 3, saved,
reloaded and updated, with zero divergent transitions and physics overflows.

| Task | Maximum raw actor rebuild error | Native/imagined candidate agreement |
| --- | ---: | ---: |
| box_in_bin | 4.17233e-7 | 1.000000 |
| banana | 4.17233e-7 | 1.000000 |
| shelf_place | 4.17233e-7 | 0.998641 |
| knob_turn | 6.85454e-7 | 1.000000 |
| door_open | 5.96046e-7 | 0.986413 |

The coordinator's 89.9° to 90.1° yaw witness (and its negative mirror) gave a
maximum raw 51-coordinate frame change of 0.003490565. The focused GPU graph
optimizer tests passed twice (Muon and Adam). `uv sync --extra dev` audited
138 packages, `uv run ruff check src tests` passed, and
`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 uv run pytest -m 'not gpu' -q`
gave 136 passed, 12 deselected and 11 warnings.

For completeness, the four completed 195-input trials had eager/eager and
compiled/compiled RMS log-curve distances of 0.079855 and 0.085300. The four
cross-mode distances were 0.073733, 0.086664, 0.089754 and 0.108440. The
distance between group means was 0.069118 against an estimated noise scale
of 0.058423. Small-sample estimates for this superseded representation are
in `runs/wpp1/previous-format/summary.md`.

## 2026-12-10 · WP-P2 collection performance gate

The baseline source was `f6cfa51`. WP1 had already moved native layout sampling
into a pool. WP-B's 27 ms box and 48 ms door reset measurements used live
placement. WP1's 3.725 s collection measurement included runner costs and
allocator trimming under GPU contention. The measurements below use the same
4090 under an exclusive compute lock. Each worker acquired the shared
`runs/gpu_exclusive.lock`, waited for an empty compute-process list, sampled
process and device memory every 0.5 s, and released the lock after its block.
The monitor discarded the original box capacity probe (foreign PID 3410831)
and two 1,024-world training attempts (3432531 and 3465291). A corrected banana control was
also discarded when WP-C PID 4062606 appeared during startup. The monitor terminated its own
worker and repeated the corrected 1,024-world control in full.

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
worlds for box, banana, shelf and door, and 30/32 for knob. The knob peaks include the two
failed expert worlds. The rollouts recorded zero physics and sensor overflows
after initialization. Shelf emitted contact-match warnings during graph warmup at its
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
| door_open | 20,000 | 16 / 65 | 18 / 70 | 256 / 1,024 | 48 / 176 |
| knob_turn | 19,000 | 8 / 41 | 11 / 48 | 256 / 1,024 | 28 / 120 |

The door training bank arrived during the gate with 4,000 rows in each of its
four saved categories. The 32-world random rollout included all four plus the
native layout. Each group had six or seven worlds. With the measured 48/176
capacity, the merged native 255-input door passed graph initialization, a
mixed reset and five real steps at 32, 1,024 and 2,048 worlds. Maximum raw
actor errors were 4.47e-7, 5.96e-7 and 5.96e-7 respectively. Both overflow
counts stayed zero. The original cold cabinet position fits this allocation.

The training CLI accepts `--buffer-transitions`, rounded down to complete
parallel-world rows. Its default of 1,024,000 transitions gives 1,000 rows at
1,024 worlds and 500 at 2,048. The ring and saved run configuration still store
resolved row counts. Changing the world count on CLI resume preserves the saved
transition budget. The 1 ms timestep, 50-tick decimation, native Newton solver
and its 16 iterations are unchanged.

### Native layout distributions

`python tests/layout_distributions.py box_in_bin banana door_open shelf_place knob_turn --device cuda:0 --banks BANK_ROOT --samples 4096 --output runs/p2/all-banks-layouts.json`
compared 4,096 masked-pool category-zero draws (seed 19) with 4,096 independent
direct native draws (seed 97) for each task, using all five complete banks. Maximal two-sample KS distances
across x, y, z and yaw were 0.0264 for the box, 0.0266 for its bin, 0.0249 for
the banana, 0.0198 for its plate, 0.0171 for the door cabinet, 0.0178 for the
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

The full banana, door and knob bindings come from `61fe296`. Their two pinned
snapshots use the identical native observer module (`rl/measurements.py`,
SHA-256 `6bbaefc2a2e0761e95d071bf1f6ddd76ba7f09b7764637604e2f6384442a0595`).
All historical comparisons used 39 coordinates per actor frame and five frames.
The completed `box_in_bin` and `banana` processes used these arguments in
their respective snapshots.
The baseline used its default 1,000 replay rows, and WP-P2 used the new default
of 1,024,000 transitions. Seed, bank, physics, learning settings, diagnostics
and phase-memory trimming were identical.

```bash
clab train supermimic --task "$TASK" --reset-bank "$BANK_ROOT/$TASK/train.pt" \
  --num-envs "$WORLDS" --iterations 10 --world-model-only-iterations 1 \
  --cuda-graph-mode substeps --seed 0 --optimizer muon --action-noise 0.1 \
  --policy-batch-size 2048 --no-compile --trim-phase-memory --log-interval 1 --output "$OUT"
```

Each width collected 102,400 transitions in ten training iterations after its
64-vector-step warmup. The synchronized runner timer covers the final
10,240-transition collection phase, including checks and phase-memory trimming.
The memory monitor sampled the entire CLI process from launch through its final
checkpoint. Torch's allocator peak excludes allocations owned by Warp and CUDA.

| Task | Worlds | Version | Final collection s | Mean collection s | Median collection s | Final steps/s | Ten-iteration steps/s | Final iteration s |
|---|---|---|---|---|---|---|---|---|
| box_in_bin | 1024 | before | 1.832 | 1.804 | 1.821 | 5590 | 5677 | 15.956 |
| box_in_bin | 1024 | after | 1.601 | 1.584 | 1.598 | 6396 | 6465 | 15.818 |
| box_in_bin | 2048 | before | 1.349 | — | — | 7590 | — | 15.720 |
| box_in_bin | 2048 | after | 1.104 | 1.061 | 1.069 | 9278 | 9650 | 15.538 |
| banana | 1024 | before | 2.013 | 1.983 | 2.000 | 5086 | 5164 | 18.875 |
| banana | 1024 | after | 1.796 | 1.763 | 1.789 | 5703 | 5807 | 18.553 |
| banana | 2048 | before | 1.453 | 1.419 | 1.432 | 7048 | 7214 | 18.185 |
| banana | 2048 | after | 1.193 | 1.155 | 1.169 | 8582 | 8863 | 17.925 |

| Task | Worlds | Version | Process peak MiB | Device peak MiB | Torch peak MiB | Replay MiB | Min free MiB | Physics overflows | Contact match overflows | Diverged transitions |
|---|---|---|---|---|---|---|---|---|---|---|
| box_in_bin | 1024 | before | 9396 | 10691 | 7838 | 2140 | 13369 | 0 | 0 | 0 |
| box_in_bin | 1024 | after | 9878 | 11173 | 7862 | 2140 | 12887 | 0 | 0 | 0 |
| box_in_bin | 2048 | before | 15784 | 17079 | 9987 | 4279 | 6981 | 0 | 0 | 0 |
| box_in_bin | 2048 | after | 10830 | 12125 | 7879 | 2140 | 11935 | 0 | 0 | 0 |
| banana | 1024 | before | 9002 | 10297 | 7223 | 2362 | 13763 | 0 | 0 | 0 |
| banana | 1024 | after | 9444 | 10739 | 7239 | 2362 | 13321 | 0 | 0 | 0 |
| banana | 2048 | before | 16250 | 17545 | 9593 | 4725 | 6515 | 0 | 0 | 0 |
| banana | 2048 | after | 10470 | 11765 | 7256 | 2362 | 12295 | 0 | 0 | 0 |

All eight training processes completed with zero physics overflow, sensor
overflow or divergence. At 2,048 worlds the optimized process used 10.58 GiB
for box and 10.22 GiB for banana. Both baselines also fit within the 21 GB
budget with allocator trimming. At 1,024 worlds the optimized process used
482 MiB more for box and 442 MiB more for banana. At 2,048 it used 4,954
and 5,780 MiB less, respectively. The 2,048-world box baseline retained
only the synchronized final-iteration collection timer. The compiled,
255-input production comparison appears in the separate integrated gate below.

### Training statistics

The statistics below count the ten training iterations after warmup. Success
is the native predicate held through the task's required duration. These short
rollouts ended before the episode horizon, so all completions were successes
from category 4. The event counts and their exposure distinguish that observation
from a full-horizon evaluation.

| Task | Worlds | Version | Mean native reward | Successes / completed | Successes / 1,000 transitions | New episodes by category | Successes by category |
|---|---|---|---|---|---|---|---|
| box_in_bin | 1024 | before | 0.109836 | 49 / 49 | 0.479 | 8, 6, 9, 12, 14 | 0, 0, 0, 0, 49 |
| box_in_bin | 1024 | after | 0.107887 | 42 / 42 | 0.410 | 6, 7, 6, 17, 6 | 0, 0, 0, 0, 42 |
| box_in_bin | 2048 | before | 0.124709 | 82 / 82 | 0.801 | 15, 22, 16, 20, 9 | 0, 0, 0, 0, 82 |
| box_in_bin | 2048 | after | 0.126064 | 71 / 71 | 0.693 | 11, 14, 15, 16, 15 | 0, 0, 0, 0, 71 |
| banana | 1024 | before | 0.089803 | 44 / 44 | 0.430 | 7, 11, 12, 11, 3 | 0, 0, 0, 0, 44 |
| banana | 1024 | after | 0.090729 | 43 / 43 | 0.420 | 5, 6, 8, 16, 8 | 0, 0, 0, 0, 43 |
| banana | 2048 | before | 0.110098 | 60 / 60 | 0.586 | 11, 15, 7, 15, 12 | 0, 0, 0, 0, 60 |
| banana | 2048 | after | 0.109241 | 55 / 55 | 0.537 | 7, 10, 13, 13, 12 | 0, 0, 0, 0, 55 |

| Task | Worlds | Reward difference | 95% CI across paired worlds | Initial category TV | New category TV | New category randomized p |
|---|---|---|---|---|---|---|
| box_in_bin | 1024 | -0.001948 | -0.006703 to 0.002807 | 0.000 | 0.204 | 0.273 |
| box_in_bin | 2048 | 0.001355 | -0.002216 to 0.004926 | 0.000 | 0.118 | 0.573 |
| banana | 1024 | 0.000926 | -0.004852 to 0.006703 | 0.000 | 0.240 | 0.154 |
| banana | 2048 | -0.000856 | -0.004591 to 0.002878 | 0.000 | 0.138 | 0.579 |

Each comparison used seed 0 and 102,400 post-warmup transitions. Reward
intervals describe paired variation across worlds in these runs. Initial
category counts matched exactly within each task and width. TV is the total
variation distance between category histograms. The new-category test
conditions on pooled counts and uses 20,000 random assignments (seed 42).

### Policy-step components

The FP32 profile used twenty steady steps of random relative
actions with staggered episode ages. For each pinned source, run
`python tests/collection_benchmark.py step TASK --worlds N --trace --bank BANK --output OUT.json`.
The door rows use the completed 16,000-row training bank and all five categories.
The uninstrumented wall-time pass is separate from the nested CUDA-event
component pass. SVD before is the actual eager call span. SVD after times
the same ten native solves on the final Jacobian and is included in the
control-and-scene time. The CUPTI uncovered interval is the complement of
the union of all recorded device work in one traced step. Neither CUPTI
nor component pass intervals should be added to uninstrumented wall time.
Step-only profiles use PyTorch's FP32 matmul default. The real training
controls use the learner's configured TF32. Env steps/s count world-steps.

| Task | Worlds | Version | Wall | Physics | Auto-reset | SVD | Uncovered | Env s / 10,240 | Env steps/s | Resets / 20 steps |
|---|---|---|---|---|---|---|---|---|---|---|
| box_in_bin | 1024 | before | 140.31 | 96.35 | 4.016 | 5.31 | 25.16 | 1.403 | 7298 | 55 |
| box_in_bin | 1024 | after | 121.25 | 83.30 | 0.518 | 3.88 | 7.18 | 1.212 | 8445 | 56 |
| box_in_bin | 2048 | before | 180.81 | 119.36 | 3.769 | 8.80 | 22.93 | 0.904 | 11327 | 113 |
| box_in_bin | 2048 | after | 159.61 | 103.95 | 0.540 | 7.48 | 7.27 | 0.798 | 12831 | 114 |
| banana | 1024 | before | 141.30 | 105.92 | 3.535 | 4.86 | 25.36 | 1.413 | 7247 | 34 |
| banana | 1024 | after | 124.73 | 97.78 | 0.481 | 3.89 | 7.52 | 1.247 | 8210 | 34 |
| banana | 2048 | before | 194.66 | 134.32 | 4.192 | 8.53 | 28.35 | 0.973 | 10521 | 68 |
| banana | 2048 | after | 168.17 | 117.47 | 0.542 | 7.80 | 8.35 | 0.841 | 12178 | 68 |
| door_open | 1024 | before | 144.65 | 99.13 | 3.764 | 4.86 | 31.53 | 1.447 | 7079 | 79 |
| door_open | 1024 | after | 131.84 | 89.55 | 0.466 | 3.83 | 7.93 | 1.318 | 7767 | 78 |
| door_open | 2048 | before | 190.49 | 120.97 | 3.958 | 8.70 | 30.03 | 0.952 | 10751 | 135 |
| door_open | 2048 | after | 173.63 | 104.56 | 0.497 | 7.41 | 7.42 | 0.868 | 11795 | 135 |

| Task | Worlds | Version | Action | Control + scene | Forward + sense | Terminations | Reward | Capture | Observations | Other |
|---|---|---|---|---|---|---|---|---|---|---|
| box_in_bin | 1024 | before | 0.81 | 32.32 | 3.66 | 0.17 | 3.25 | 0.34 | 0.99 | 0.89 |
| box_in_bin | 1024 | after | 0.42 | 35.38 | 3.29 | 0.10 | 2.63 | 0.06 | 0.89 | 0.08 |
| box_in_bin | 2048 | before | 0.53 | 48.13 | 4.72 | 0.16 | 3.20 | 0.28 | 0.81 | 0.71 |
| box_in_bin | 2048 | after | 0.45 | 53.59 | 4.20 | 0.10 | 4.81 | 0.09 | 0.85 | 0.10 |
| banana | 1024 | before | 0.83 | 33.19 | 4.20 | 0.12 | 4.19 | 0.33 | 1.15 | 0.78 |
| banana | 1024 | after | 0.41 | 35.55 | 3.81 | 0.07 | 3.11 | 0.06 | 1.01 | 0.09 |
| banana | 2048 | before | 0.65 | 52.35 | 5.50 | 0.13 | 4.44 | 0.32 | 0.92 | 0.77 |
| banana | 2048 | after | 0.48 | 55.83 | 4.78 | 0.07 | 5.54 | 0.07 | 1.08 | 0.14 |
| door_open | 1024 | before | 0.81 | 32.17 | 3.80 | 0.08 | 3.50 | 5.72 | 0.97 | 0.81 |
| door_open | 1024 | after | 0.40 | 35.09 | 3.60 | 0.04 | 2.64 | 2.99 | 0.93 | 0.09 |
| door_open | 2048 | before | 0.87 | 48.15 | 4.81 | 0.08 | 3.59 | 7.71 | 0.86 | 0.77 |
| door_open | 2048 | after | 0.44 | 53.73 | 4.05 | 0.05 | 4.76 | 5.35 | 1.12 | 0.09 |

| Task | Worlds | Version | Reset worlds | ATen item | ATen nonzero | D2H API | Stream synchronize | Device synchronize in env.step | Scalar diagnostic stacks |
|---|---|---|---|---|---|---|---|---|---|
| box_in_bin | 1024 | before | 3 | 18 | 1 | 27 | 85 | 0 | 0 |
| box_in_bin | 1024 | after | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| box_in_bin | 2048 | before | 6 | 18 | 1 | 27 | 85 | 0 | 0 |
| box_in_bin | 2048 | after | 8 | 0 | 0 | 0 | 0 | 0 | 0 |
| banana | 1024 | before | 1 | 18 | 1 | 27 | 88 | 0 | 0 |
| banana | 1024 | after | 2 | 0 | 0 | 0 | 0 | 0 | 0 |
| banana | 2048 | before | 4 | 18 | 1 | 27 | 89 | 0 | 0 |
| banana | 2048 | after | 4 | 0 | 0 | 0 | 0 | 0 | 0 |
| door_open | 1024 | before | 2 | 18 | 1 | 27 | 99 | 0 | 0 |
| door_open | 1024 | after | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| door_open | 2048 | before | 7 | 18 | 1 | 27 | 99 | 0 | 0 |
| door_open | 2048 | after | 7 | 0 | 0 | 0 | 0 | 0 | 0 |

The trailing device synchronization belongs to the trace boundary. All
reported after traces included at least one resetting world. Bank restores,
reward, capture and observation emitted zero scalar reads, nonzero operations,
device-to-host copies or stream synchronizations on the step thread.

The full-bank door profile at 1,024 worlds averaged 131.84 ms per policy
step. The knob profile averaged 136.77 ms with 0.478 ms in auto-reset and
10.67 ms uncovered (56 resets in 20 steps, three in the trace). The earlier
door control with category zero only averaged 106.49 ms, with 0.449 ms
in auto-reset and 51 resets in 20 steps. Different starting poses change
physics work, so the primary table compares matching bank conditions.

The measured commands and original outputs remain under `runs/p2`. From this
worktree, `bash runs/p2/train_block.sh PHASE WORLDS 0 LABEL TASK` launches one
ten-iteration control with the lock and process-memory monitor. The four box
runs use the `matched-before-` and `verified-after-` labels. The banana runs
use `banana-before-` and `banana-after-` (suffix `-r3` for accepted after
runs). `bash runs/p2/step_block.sh PHASE TASK WORLDS SUFFIX` launches one
component profile. Use a fresh label or suffix for a repeat. The native
statistics probe copies measurements to host after the final checkpoint.
`python runs/p2/summarize_components.py` reproduces the tables from the
completed JSON, monitor CSV and TensorBoard files. The final merged
`uv run ruff check src tests` passed, and `CUDA_VISIBLE_DEVICES='' uv run
pytest -m "not gpu" -q` passed 146 tests with 19 GPU tests deselected.

The hinge endpoint additionally captures the independent replay-success count,
native candidate and overflow flags before autoreset. Its returned snapshots
survive subsequent steps. The masked reset runs the installed transition
metric's reset before the next observation and any registered post-reset
recorder afterwards, following the installed task's native manager ordering.
The fixed bank and native task distributions, unmodified physics preset and
per-process memory samples apply throughout the comparisons.

`uv run ruff check src tests` passed. `CUDA_VISIBLE_DEVICES='' uv run pytest -m
"not gpu" -q` passed 112 tests, with 12 GPU tests deselected.

### Integration with the native 6D actor

Merged `kuka` at `3bca272`. The 51-coordinate actor frame reads the measured
site pose and contributes five frames to the 255-coordinate policy input. In
FP32 training, the hinge transition metric takes the flange from the measured
joint frames already produced for the workspace reward and calls
`gripper.from_flange`. FP64 and bare expert captures compute the learner FK
explicitly. The CLI calls the same `with_replay_budget` helper as direct Python
training. The shelf sensor retains its independent 256-match budget.

Two-world tests placed the door and knob on opposite sides of the real capture
candidate. In each case the workspace reward and capture together called FK
once. All hand body/geom positions and rotations matched the explicit learner
calculation bit-for-bit. In the door partial timeout-free success, both
pre-reset replay streaks were 2, the surviving world's streak stayed 2, and
the returning critic and native holds were [0, 2]. The saved terminal tensor
remained unchanged across the next step. The older 195-input observer used a
post-reset recorder and saw [2, 2] at observation assembly before that
recorder set the live counts to [0, 2].

`pytest -q -m gpu tests/test_hinge_capture.py tests/test_rl_env.py::test_captured_endpoint_matches_eager_signals`
passed all four GPU cases in one process. An initial run alongside the older
box test exposed an inference-only RNG state created during test graph capture;
the tests now run graph setup under normal no-grad semantics, as in training.
The two shelf tests also reconstruct the original overlap and exercise 119
matches against the 256-entry sensor after observing zero startup contacts
and 14 constraint rows in the separated scene.

An exclusive 1,024-world box CLI run of the combined code performed 64 warmup
steps and one full eager training iteration, including 19 world-model updates,
actor and critic updates and a checkpoint. Use the matched CLI arguments above
with `--iterations 1 --world-model-only-iterations 0`. Collecting 10,240
transitions took 1.313 s (7,797 world-steps/s). The maximum actor reconstruction
error was 4.77e-7. Divergences, physics and contact-match overflow counts were
all zero across 75,776 real transitions. This is a 255-input integration check.
The full matched historical comparisons use 195 inputs on both sides.
The merged CPU suite passed 143 tests with 17 GPU tests deselected.

## 2026-12-10 JST — integrated collection and learning performance

The 255-input learner before the collection merge (`5f96b50`) ran five
iterations at 1,024 worlds, with the first model-only, 95 model updates and
four full actor updates. The final logging iteration took 1.479 s collecting,
0.620 s fitting, 0.223 s for imagination/actor, 0.043 s for the critic and
0.282 s logging. Diagnostics and logging amortized to 0.059 s/iteration.
Raw observation error was 4.77e-7, peak process memory was 14,960 MiB and
Dynamo recorded zero steady-state recompilations. Run with
`clab train supermimic --task box_in_bin --num-envs 1024 --iterations 5
--world-model-only-iterations 1 --seed 0`. A desktop hardware-codec probe
opened a 388 MiB context during the first attempt. Its monitor terminated
that attempt; the repeat had exclusive access. The repeat spent 78.83 s in
compiler callbacks with partially populated disk caches. See
`runs/wpp1/6d/joint/completion.json` and `runs/wpp1/matrix-joint-r2-monitor.log`.

The hinge comparison used `61fe296` plus the same 6D encoding as `5f96b50`.
Both used the same saved weights and 255-value actor histories rebuilt from
200 × 64 measured PRE/action/POST trajectories per task. The measured
4,096 × 16 actor phases include forward, full backward, gradient clipping
and the Muon and AdamW steps. For the collection reference the production
training env ran 20 policy steps with 1,024 worlds, staggered episode ages
and live category-0 resets. It recorded 53 knob and 51 door resets.
The same single-GPU reservation covered each individual measurement.

| Task | Earlier actor (s) | Optimized actor (s) | Optimized critic (s) | Collect 10,240 transitions (s) |
| --- | ---: | ---: | ---: | ---: |
| knob_turn | 0.6085 | 0.2864 | 0.0406 | 1.2119 |
| door_open | CUDA OOM | 0.3378 | 0.0504 | 1.1789 |

The earlier door run attempted to allocate 32 MiB for its full box-projection
tensor and reached 22,656 MiB process memory. A matched one-step comparison
at 4,096 rows including backward took 96.02 ms before and 23.78 ms after
(4.04×). Its policy gradients had cosine similarity 0.9999999995.
Optimized full-horizon door used 8,250 MiB of allocated Torch memory and
9,468 MiB at the process peak. Full knob used 6,063 MiB allocated after
versus 10,184 MiB before. Its cold first actor update took 109.13 s after
versus 335.10 s before. The optimized full door run reused the one-step
kernel cache, and its first update took 7.59 s. See
`runs/wpp1/wp4bench/{phase.sh,inputs.sha256,summary.json}`. Run the full
policy comparisons with `bash runs/wpp1/wp4bench/phase.sh before` and
`bash runs/wpp1/wp4bench/phase.sh after` in exclusive slots as described
in those run artifacts.

Fast-forwarded `kuka` to the validated WP-P2 merge `4dbc7d6`.
Its real FP32 hinge predicate can reuse the measured link frames while
the 6D native actor continues to read the MuJoCo TCP site. The CLI and
Python API resolve their replay sizes through the same transition-budget
function. `uv sync --extra dev`, `uv run ruff check src tests` and
`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 uv run pytest -m 'not gpu' -q`
completed; the latter reported 143 passed, 17 deselected and 11 warnings.

Before starting any of the new-format 50-iteration loss trials, the coordinator
added P2 to the final branch. The complete 255-input trial series uses the
same `4dbc7d6` snapshot for all five runs. No new-format curve from the
previous snapshot entered the comparison.

The two-width gate ran `.venv/bin/python -P runs/wpp1/combined/measure.py
1024` and the corresponding `2048` command in separate exclusive slots.
Both used `clab train supermimic --task box_in_bin --iterations 10
--world-model-only-iterations 1 --buffer-transitions 1024000 --seed 0`.
The 10,240-transition iteration budget produced 9,730 training examples
and 510 held-out examples per iteration at either width. Both performed
190 world-model updates. The default initial 64 vector steps added 65,536
or 131,072 real transitions before timed iterations.

| Seconds per iteration | 1,024 worlds | 2,048 worlds |
| --- | ---: | ---: |
| Collection, mean iterations 3–9 | 1.3149 | 0.8539 |
| World model | 0.6160 | 0.6137 |
| Imagination and actor | 0.2074 | 0.2119 |
| Critic | 0.0453 | 0.0432 |
| Wall time, mean iterations 3–9 | 2.1837 | 1.7227 |
| Diagnostics and logging, amortized over ten iterations | 0.0697 | 0.0454 |
| Final native logging iteration, total measured phases | 2.4657 | 1.9931 |

Sampled collection diagnostics are already included in the collection row.
The native final iteration measured log/diagnostic times of 0.2799 and
0.2783 s. With the shared disk cache, the two runs spent 8.037 and 8.014 s
inside compiler callbacks and reported zero post-warm-up recompiles. Maximum
process sizes were 11,692 and 13,460 MiB; minimum free device memory was
11,073 and 9,305 MiB. Both completed with zero divergent transitions,
physics overflow and contact-match overflow, and raw actor errors of
4.172e-7 and 5.364e-7. Use 2,048 worlds for the first box training run.
The full table, source hash, exact arguments, and measurement scopes are
in `runs/wpp1/combined/phase-table.md`.

The initial post-merge 32-world banana smoke failed before graph capture
during its first native physics step (Warp CUDA 700). Box at both widths
completed. The initial unplaced banana and plate overlapped. A raw pyramidal-cone
MuJoCo probe reached 168 constraints, but the actual elliptic-cone CPU
configuration gave 38 contacts and 128 constraints. The CPU measurements
alone do not establish a GPU overflow cause. The box-only loss trials
use the frozen, smoke-tested box path at `4dbc7d6`.

### Banana cold-start correction

The 32-world native 6D smoke and 1,024-world pinned 195-input CLI both hit Warp
CUDA error 700 on the first simulation step, before training. The task's
unplaced banana and plate shared the origin. With a generous GPU workspace the
first tick produced 28 contacts and 98 constraint rows per world. The matching
CPU Warp step counted 196 candidate pairs across four identical worlds, above
the 160 available candidate slots at the rollout-sized setting (40 per world).
The broadphase counts all pairs even when its storage is full. The convex
narrowphase consumes that count. Counting only final contacts misses this
startup requirement. The production elliptic MuJoCo cold forward is 38/128.
The raw, unconfigured pyramidal compiler's 38/166 does not describe this run.

The training scene now gives the plate and banana disjoint legal table poses
before the first reset. Clearance between props is 0.1473 m against the
task's 0.03 m minimum. The first Warp tick uses nine candidate pairs per
world, zero contacts and 14 constraint rows. The native `randomize` function
still owns episode placement. Native qpos, mocap positions and quaternions
matched bitwise at seeds 0/17/47/53. The configured rollout capacities remain
40/160. An exclusive 255-input GPU run configured the full graph, reset a
world and ran five real steps at 32, 1,024 and 2,048 worlds. All three passed,
with zero overflow and maximum raw actor-coordinate errors of 2.98e-7,
4.17e-7 and 4.77e-7 respectively.

`pytest -q tests/test_rl_env.py -k 'shelf_startup_contact_capacity or startup_capacity_preserves_native_layouts'`
covers the real warmup sequence and seeded equivalence. The exclusive widths
probe and raw output are in `runs/p2/banana-startup-widths.py` and
`runs/p2/banana-startup-widths-r2.log`.

The combined checkpoint smokes used the same five banks and commands listed
above. The four unaffected tasks ran at `4dbc7d6`. Their raw rebuild error /
candidate agreement values were 4.17233e-7 / 1.000000 (box), 4.17233e-7 /
0.997283 (shelf), 7.45058e-7 / 1.000000 (knob) and 4.76837e-7 / 0.986413
(door). The banana smoke ran again on the merged startup fix `e9b0c2d`:

```bash
.venv/bin/clab train supermimic --task banana --smoke --seed 0 \
  --reset-bank banks/banana/train.pt --output runs/wpp1/combined/smoke-banana-separated
```

It completed at iteration 3, saved, reloaded and updated, with raw error
4.17233e-7 and candidate agreement 1.000000. All five passed those
checkpoint checks and had zero divergence, physics overflows and contact-match
overflows. The repaired tree passed Ruff and the full non-GPU test selection
(144 passed, 17 deselected and 11 warnings). The original failed
`combined/smoke-banana` output is retained independently of this repeat.

## 2026-12-10 JST — full-width door actor precision

The 1,024-world joint door control first failed in warm-up with raw actor
error 6.49154e-4, above 1e-5. The checkpoint smoke (32 worlds, TF32 off)
had passed. With the production TF32 setting, the GPU probe localized the
mismatch to pose coordinate 3 and the product of each door rotation with
the shared pull-bar rotation from the asset. Other batched hinge products,
site positions and TCP readings retained full precision. Using the
existing FP32 three-column product for this one rotation gave errors of
4.17e-7 at step 0 and 5.36e-7 at step 50, equal to disabling TF32.
The matrices of the native site and pull bar still come directly from MuJoCo.
On 12,800 recorded door rows the old TF32 path reached 5.47e-4; the
full-precision reference reached 8.94e-7. On the 12,800 knob rows the
maximum was 9.02e-7 in both modes. The new regression exercises native
key and goal frames at 1,024 rows for both tasks.

The corrected checkout `1464072` then completed
`clab train supermimic --task door_open --num-envs 1024 --iterations 3
--world-model-only-iterations 1 --seed 0 --log-interval 1
--reset-bank runs/wpp1/wp4-banks/door_open_tiny.pt`, followed by the
door save/reload smoke and both CUDA-width hinge regression cases. Final
synchronized phases were 1.4564 s collection, 0.6011 s world model,
0.3302 s actor including backward and optimizer, 0.0518 s critic and
0.2592 s diagnostics/logging. First model/actor phases including
compilation were 58.46 and 90.28 s. At 4,096 × 16 the door actor used
22.7% of collection time. Its native error was 5.96e-7; 96,256 real
transitions, 57 model updates and two policy updates completed with zero
divergences, physics and contact-match overflows, and zero recompiles after
warm-up. The process peaked at 19,478 MiB with 3,287 MiB free. The door
smoke reloaded and updated with an error of 5.36e-7. Both CUDA native-pose
regressions passed. The full CPU check on this tree reported 146 passed,
19 GPU cases deselected and 11 warnings. Raw outputs are under
`runs/wpp1/wp4bench/door-corrected-1024`, `door-corrected-smoke` and
`runs/wpp1/hinge-door-corrected.log`.

## 2026-12-10 JST — matched 50-iteration box loss curves

All five 255-input runs completed 50 iterations, 950 world-model updates and
577,536 real transitions at 1,024 worlds. Each used a fresh process, seed 0,
the same full bank and source `4dbc7d6`. The later startup and precise
collider-product fixes affect banana and door. No run in this comparison
used either task. SHA-256 prefixes were identical for the five sets of
`agent.yaml / mdp.json / env.yaml`: `61b6bd96 / 7f7348d4 / 783b0b2f`.
Only `compile_world_model` and `compile_policy_update` differed among the
resolved RunConfig fields. None of the trials recorded divergent transitions,
contact-match or physics overflows.

```bash
# Run once per trial in its exclusive GPU slot, pointing PYTHONPATH at
# the source from git archive 4dbc7d6. Use --no-compile for the eager trials.
.venv/bin/python -P tests/learning_gate.py --task box_in_bin \
  --reset-bank banks/box_in_bin/train.pt --num-envs 1024 --iterations 50 \
  --seed 0 --output runs/wpp1/6d/matched-compiled
MPLBACKEND=Agg .venv/bin/python runs/wpp1/compare.py \
  runs/wpp1/6d/matched-{eager-1,eager-2,eager-3,compiled,compiled-2} runs/wpp1/6d
```

| Trial | Iteration 1 loss | Iteration 50 loss | Wall time (s) |
| --- | ---: | ---: | ---: |
| Eager 1 | 22.6613 | 1.7223 | 353.83 |
| Eager 2 | 22.3973 | 1.9850 | 353.04 |
| Eager 3 | 22.7210 | 1.8707 | 350.88 |
| Compiled 1 | 22.5356 | 1.8366 | 112.72 |
| Compiled 2 | 22.3257 | 1.8403 | 112.05 |

The 50-point RMS log-loss distances between eager repeats were
0.049331, 0.054536 and 0.056073. Compiled repeats differed by 0.048351.
Cross-mode distances ranged from 0.044665 to 0.056160, median 0.052090
(eager median 0.054536). The maximum cross-mode distance exceeded the
largest eager-repeat distance by 0.000086. The distance between mean log
curves was 0.034132 versus the estimated repeat-noise scale of 0.032551,
a ratio of 1.049. As a descriptive check, four of the ten possible
assignments of two of these five complete curves to the compiled group
had equally large or larger group-mean distances. The observed difference
is on the scale of repeat variation; five runs give limited precision
for an equivalence bound.

The first attempt at eager trial 3 encountered a second GPU PID from a
desktop codec probe. The exclusive monitor stopped that attempt. The table
uses its fresh, fully exclusive retry (monitor `matrix-eager-3-r2`).
The completed 50×5 measurements and all ten pairwise distances are in
`runs/wpp1/6d/{curve-all.csv,curve-all.png,comparison.txt}`.

## 2026-12-10 JST — WP-Eval-Audit, native policy evaluation

On base `bcdccf1`, `python -m clab.cli eval policy --help` exited 1 because the
package lacked `clab.cli.__main__`. The new entry point calls the installed CLI's
dispatcher. A subprocess regression in `tests/test_cli.py` exercises this invocation.

The five real held-out banks each have 256 rows in each of four saved categories.
Knob collection recorded 512 candidate seeds. Its final four groups still use
local row indices 0–255. A CPU assignment check with simulation construction and
rollout mocked verified the evaluator scheduled every row once, plus 256 live
category-zero layouts starting at 1,000,000. It scheduled the same 100 protocol
seeds starting at 10,000,000 at each horizon. Native 1×/2× lengths in policy steps
were 400/800 (box, shelf and door), 640/1,280 (banana) and 380/760 (knob).

The real-bank audit is explicitly selected because its inputs are external. Run
from the checkout with the completed banks. The audit used NVIDIA toolkit stubs
for the CUDA and NVML driver libraries in addition to these environment settings.
Warp listed only the CPU, and both Warp and Torch reported CUDA uninitialized.

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python -m clab.cli eval policy --help
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CLAB_BANK_ROOT=../supermimic_manipulation/banks uv run pytest -q tests/evaluate_cpu.py --durations=5
```

The initial box test took 3.16 s inside the test call. The five-task repeat passed
in 17.02 s (3.05/2.70/3.28/2.36/2.51 s per test in task order). Each CPU policy
had a 255-input actor, one eight-unit hidden layer and seven outputs. It loaded
through the production evaluator and used FP64 impedance control at 20 Hz.
The test checked forced categories, saved qpos and knob start angles, and identical
CLab layouts across 1×/2× runs with different batch widths. Across 10 bank and
four protocol episodes per task (70 total), the reports contained zero successes,
physical stops and nonfinite outcomes. The test shortened the horizons to one and
two policy steps. These counts exercise routing, resets and aggregation. The
existing compound-stop regression separately exercises nonzero cause accounting.

### Checkpoint runner and E1/E2 comparison

`tests/eval_report.py eval-run` evaluates checkpoints in numeric iteration order.
Each child writes to a temporary directory. A successful child exit publishes
the JSON and updates the Markdown table. A retry reuses completed reports,
including reports whose source checkpoint has since been pruned.
`compare` reads scalar events, exact-checkpoint evaluation results and optional
completion records. It reports category mean and episode-pooled rates, native
stop causes, both CLab horizons, and all E1/E2 training metrics. Its six-panel
Agg plot includes the measurements available for each run.

`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run pytest -q tests/test_eval_report.py`
passed both focused tests. The resume test interrupted a child during a JSON
write. The comparison test used real SummaryWriter events and an in-progress
run. At checkpoint 1,000 the report selected the scalar from iteration 999
(1.25), then selected the later scalar (8.5 at 1,001) for checkpoint 1,500.
It distinguished category-mean success (0.375) from pooled success (0.5) for
unequal sample sizes. The PNG decoded successfully.

`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run ruff check src tests`
passed. `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run pytest -q -m "not gpu"`
passed 150 tests in 26.67 s with 19 GPU tests deselected. The 12 warnings comprised
11 MuJoCo attachment warnings and one Torch probe of the CUDA driver stub.

## 2026-12-10 JST — WP5 CPU integration

Integrated square, mug_hang and drawer on base `18cbd7b`. Collection and
training use the task bindings directly. Drawer snapshots include the eight
native process fields. Restoring a snapshot into the expert environment now
advances the native process once per completed validation step. The regression
observed zero updates before the fix and one on each of steps 1 through 10
afterwards.

With one step of control latency, drawer's critic declared 557 inputs and
produced 558. The model declared 292 inputs and received 293. Both declarations
now include the latency flag. The imagined controller and manipulation reward
use the command from the queue, and the issued action enters the next observation.
The exported drawer actor rolls five physical frames and appends the current
13 process features just before normalization.

At the native startup pose, `mujoco.mj_forward` on the model produced by
`make_train_env_cfg` gave the following counts for one CPU world. Each
configuration completed a reset and one zero-action step with overflow mask 0.
Square and drawer use the original startup poses and the default 64 sensor
matches. Mug hang uses its native contact capacity for sensor matches.

| Task | Startup contacts / capacity | Constraint rows / capacity | Peak sensor matches / capacity |
| --- | ---: | ---: | ---: |
| square | 40 / 256 | 134 / 1024 | 20 / 64 |
| mug_hang | 269 / 512 | 821 / 2048 | 77 / 512 |
| drawer | 30 / 256 | 105 / 1024 | 10 / 64 |

The checks ran with the CUDA and NVML driver stubs ahead of system libraries,
Warp reporting only CPU, and the following environment settings.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv sync --extra dev
uv run clab resets collect --help
uv run pytest -qs tests/test_wp5_integration.py
uv run ruff check src tests
uv run pytest -q -m "not gpu"
```

The 36 integration cases exercised two-world train and play rollouts, the CLI,
and six FP32 decisions per task with tiny untrained actors. The table gives the
maximum absolute reconstruction error across the tested latency settings and
the maximum action error relative to `load_policy`. In training the reference
is the clean measured frame and the test checks the configured noise bounds.
In play it also rebuilds the full observation history.

| Task | Actor inputs | Rebuild error | Export action error |
| --- | ---: | ---: | ---: |
| box_in_bin | 255 | 1.87429e-7 | 0 |
| banana | 255 | 1.86730e-7 | 0 |
| shelf_place | 255 | 1.85566e-7 | 0 |
| knob_turn | 255 | 1.80444e-7 | 0 |
| door_open | 255 | 1.78814e-7 | 0 |
| square | 255 | 1.68802e-7 | 0 |
| mug_hang | 270 | 1.85566e-7 | 0 |
| drawer | 278 | 1.87661e-7 | 0 |

Across 19 delayed-imagination cases, reward gradients were finite. For delayed
worlds the derivative of the TCP setpoint with respect to the issued command
was zero on the first tick. On the second tick the maximum absolute position
derivative per case ranged from 0.0142179 to 0.0200000 m per unit raw action.
The drawer export check also changed all 13 process channels and ran inference
in a fresh process with simulator imports blocked.

A separate CPU check ran `SuperMimicRunner.collect(3)` and
`SuperMimicAgent.update_policy(runner.buffer)` for each task. Each collected
six transitions from two worlds with layout seeds 3 and 11. Four of eight
sampled starts had one-step latency. All eight FP32 Muon updates (two imagined
ticks, eight-unit networks) changed the actor weights, and actor gradient norms
before clipping ranged from 0.0246867 to 0.0563244. In a held-pod drawer
regression, opening outside the tray cost 2.0 on the tick the command took effect.

One in-memory expert collection per task checked the reset categories.

```bash
for task in square mug_hang drawer; do
  uv run python -c 'import sys; from clab.rl.collect import collect; from clab.rl.reset_categories import categories_for; t=sys.argv[1]; collect(t, categories_for(t), [0], 1, "cpu")' "$task"
done
```

Seed 0 succeeded in all three tasks. All 14 expert snapshots passed their
0.5 s holds (square 4/4, mug_hang 4/4, drawer 6/6), with zero stops,
penetrations or category failures. These are single-seed integration checks.

Ruff passed. The full CPU suite passed 233 tests in 156.12 s, with 19 GPU
tests deselected. Of the 16 warnings, 15 came from MuJoCo attaching the
gripper model and one from Torch probing the CUDA driver stub.

## 2026-12-11 — hybrid learner optimizer

Added the hybrid CLI and config option to use the existing Muon/AdamW world-model
optimizer with Adam for the policy and critic. The CPU integration test enables
both compile paths, changes the learning rate, updates all three networks, and
compares their checkpointed parameters and optimizer states after restore.
With CUDA hidden and one OpenMP/OpenBLAS thread, `uv run ruff check src tests`
passed and `uv run pytest -q -m "not gpu" tests/test_cli.py tests/test_opt_learner.py`
reported 33 passed, 2 deselected, 5 warnings in 102.78 s.

## 2026-12-11 — bound free fall and stabilize initial value learning

Training truncates free-object episodes when the object's root drops below
−0.25 m. The free-object measurement binding identifies the body, including the
pod in the drawer task. The critic starts at zero. Optional actor/critic LR
scaling follows the existing cosine schedule. Optional critic warmup shares
the imagined rollout with the actor and fits values with actor gradients disabled.

Under `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`,
`uv run ruff check src tests` passed and `uv run pytest -q -m "not gpu"
tests/test_rl_env.py tests/test_cli.py tests/test_opt_learner.py tests/test_opt_async.py`
reported 75 passed, 5 deselected, 7 warnings in 141.01 s. Tests covered all
eight task bindings in training and play, exact initial values, LR scaling,
and two critic-only iterations followed by a joint update across a checkpoint
restore in sequential and full-overlap schedules. CUDA stayed uninitialized.
GPU replay and long-run training stability remain unmeasured.

## 2026-12-11 — WP5 approach, release and pinch-depth recipe

Square and drawer now scale the early open-command cost by the 50 ms policy
step and charge 0.01 per step for closing an empty hand on distant approach.
All three imagined rewards guide a low, misaligned TCP upward before
traversing and guide an aligned TCP downward. Square retains the carry and
alignment terms through threading and pays 0.25/s for the hard threading
predicate with a straight-through derivative through the peg's axial and
hole margins. Mug pays 0.2/s for the exact landing predicate with gradients
from the root and finite-branch margins. Drawer retains completed release
credit across the handoff to pushing and uses the same compressed-pad
opening slope as the free-object recipe.

The grasp proxies use finite pad depth and bilateral proximity. The same
drawer proxy drives grasp confirmation, loss and release in imagination.
Approach reset rows precede pre-grasp rows and preserve the order of the
original categories. The drawer critic still excludes the clock. The
vendored simulator and existing WP4 source definitions are identical to
`9b58de1`. The shared geometry module adds two helpers used by WP5.

`uv run pytest -qs` on the WP5 reward, approach and MuJoCo contact cases
passed 9 tests. At raw gripper commands of −0.5 and +0.5, the direct early
release and hold-cost slopes were −0.05 and +0.05 for every task. All three
empty closed-hand approach slopes were +0.005. The closed-hand vertical
lift/descent slopes were +0.000551300/−0.00310013 for square and mug and
+0.000892828/−0.00471263 for drawer. Far wrist-angle slopes were
−0.000214704, −0.000214704 and −0.000412839 reward/rad.

| Task | Hover reward per step | First supported or in-tray release reward per step | Release gain over hover | Static hover value at gamma 0.99 |
| --- | ---: | ---: | ---: | ---: |
| square | 0.03883829 | 0.06649883 | 0.02766054 | 3.88382938 |
| mug_hang | 0.02615890 | 0.03923982 | 0.01308093 | 2.61588981 |
| drawer | 0.02476661 | 0.04357350 | 0.01880689 | 2.47666091 |

The first held threaded and hung steps paid 0.04480860 and 0.02928982,
respectively. Square's vertical nut derivative on entry was −0.829864/m.
Drawer's stage boundary step pairs were 0.01904863 to 0.02476661,
0.02903613 to 0.04357350 and 0.05488149 to 0.06488149. The in-band
drawer opening derivative was +0.0800032 per radian of the test closure
coordinate.

`test_wp5_grasp_at_mujoco_contacts` evaluated contact geometry from the
compiled physical models. The normal and high pinches had two pad sides in
contact and `held=1` at high offsets of 12, 18 and 30 mm respectively.
The empty, top-contact and released probes all gave `held=0`. Top-contact
witnesses came from the contact normal at loaded gaps of 28.49033, 4.41277
and 45.28970 mm.

The CPU expert lift reproduced a drawer miss at +24 and +30 mm. Both jaws
contacted the pod, and the pod rose about 23 mm with the hand. The distance
from the pod centre to one pad axis exceeded the 30 mm threshold because
that distance also included the pod radius. Distance to the finite pinch
centreline was 15.13 and 21.22 mm. Re-scoring the same captured closure and
lift states with the centreline test returned `held=1` at both offsets.
Bilateral pad gaps and penetration into the pinch segment still distinguish a
loaded pinch from a pad pressing down on the top. The square lift similarly
recognized both the original and +12 mm grip. The mug lift recognized the
original and +18 mm grip through +36 mm in the offset sweep.

The CPU collection used `collect(task, ["approach"], [0, 1], 2, "cpu")` with
the native expert and `validate_detailed`. Seed 0 captured the end of
`pick_approach` and seed 1 captured the midpoint of `pick_descend`.
Each restored for ten 50 ms policy steps.

| Task | Seed 0 capture step | Seed 1 capture step | Holds passed | Stops | Penetrations | Condition failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| square | 78 | 87 | 2/2 | 0 | 0 | 0 |
| mug_hang | 59 | 83 | 2/2 | 0 | 0 | 0 |
| drawer | 81 | 85 | 2/2 | 0 | 0 | 0 |

The first CPU collection process was terminated after syscall tracing showed
driver probes opening NVIDIA device nodes. The first stub directory
provided only the versioned CUDA driver name. All reported simulation
results came from reruns with both stub names and a separate device namespace
containing no NVIDIA/DRI nodes. The traced collection opened no such nodes
and ended with Torch CUDA uninitialized. The separate five-task held-out CPU
evaluation passed for the existing WP4 banks.

## 2026-12-11 · CPU grasp and reach correction

Adjusted imagined rewards on the eight KUKA training tasks. The seven
non-box tasks reject empty closure at 0 mm and keep their original upper
opening thresholds. The floor is 2 mm, or 1 mm for mug hang. Box in bin
shares its existing pinch geometry with the close-readiness check. A CPU
comparison against `9528b0c` on 64 seeded perturbations produced identical
box grasp flags, openings and grasp gradients. The release-progress slopes
still use the original loaded widths.

The open-hand and close-readiness flags are detached. The holding selector
is also detached inside reaching so the straight-through grasp derivative
cannot leak into reaching through the blend. Carry and release still use
their grasp or opening gradients. A straddled hand within 25 mm can close at
full approach weight. The hold credit is exactly one until placement or
Drawer's panel stage. Banana's landing uses root-to-root plate XY distance,
and its transport still centres the fruit's rotated footprint.

The low-width probes returned `held=1` at 30.8, 4, 12, 2, 15 and 4 mm for
banana, shelf place, square, mug hang, knob turn and door open, respectively.
Drawer returned `held=1` and zero opening slope at 30 mm. The other probes
isolate the lower gate by differentiating opening with the pads fixed.
The lower gate contributes zero slope at each width. The requested smooth
upper gate can still contribute a negative slope there, including
−0.020563/m for banana and −35.0519/m for mug hang. Empty closure and displaced
material failed the grasp tests.

At 2 mm from the banana and box grasp points, approach weight was one and its
opening slope was zero on both sides of the opening threshold. Drawer passed
the same readiness check. The closed empty-hand approach retained quarter
weight and the +0.005 raw-gripper slope. The eight tasks passed held reach and
milestone tests, with zero TCP height and wrist-angle gradients in held reach.
Banana's two opposing XY boundary probes matched the native margin.

| Existing reward probe | Baseline hover/first boundary | Updated hover/first boundary | Release after change |
| --- | ---: | ---: | ---: |
| Box in bin | 0.01808129 / 0.01859855 | 0.01819268 / 0.01859855 | 0.02859855 |
| Square | 0.03883829 / 0.04480860 | 0.03883974 / 0.04480860 | 0.06649883 |
| Mug hang | 0.02615890 / 0.02928982 | 0.02632258 / 0.02928982 | 0.03923982 |
| Drawer | 0.02476661 / 0.04357350 | 0.02500780 / 0.04357350 | 0.04357350 |

The baseline and updated probes ran with CUDA devices hidden, a private
device namespace, and CUDA and NVML stubs. No training was part of the CPU
check.

The baseline suite passed 332 CPU tests with 21 GPU tests deselected.
The focused reward run passed 68 tests, including the low-width, readiness,
held reach and landing probes. In the box placement test, the hover
vertical reward gradient changed from −0.401396/m to −0.346479/m.
Drawer's in-band release slope stayed at +0.0800032 per radian.

Final acceptance used `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1`. `uv run ruff check src tests` passed.
`uv run pytest -q -m "not gpu"` passed 355 tests with 21 deselected in
443.98 s. The pytest process reported `torch.cuda.is_initialized() == False`
at exit. No CPU test required a relaxed reward bound.

## 2026-12-11 · Staggered resets and exploration CLI

SuperMimic can randomize each world's initial episode clock after the first
reset. Staggered timeouts feed new episode starts into replay when the ring is
shorter than the episode. The default leaves the initial clocks and Torch RNG
unchanged. The training CLI exposes reset staggering, replay start sampling,
gripper exploration fraction and duration, and replay pinning. Omitted flags
inherit checkpoint values and the two boolean flags accept explicit disabling.

The four-world CPU box test used an eight-step horizon and a seven-row ring.
It verified new episode starts across three wraps and finished one world-model,
actor and critic update before saving and another after resuming. Both
iterations reported three completed policy-group episodes and a termination
rate of 0. The CLI tests covered new runs, inherited settings, explicit
disabling and a checkpoint without `stagger_resets`.

`uv sync --extra dev` prepared the checkout. `uv run ruff check src tests`
reported `All checks passed!`. `uv run pytest -q tests/test_stagger_explore_cli.py`
reported 6 passed and 1 warning in 25.73 s. The tests set
`CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` and ran
with a private `/dev` and CUDA and NVML driver stubs. The Torch driver probe
reported stub error 34, and Torch CUDA remained uninitialized at pytest exit.

`uv run pytest -q -m "not gpu"` exited with 361 passed, 21 deselected and
24 warnings in 386.36 s. The warnings came from the driver stub, MuJoCo
attachment settings and Dynamo's cache tracing. The full pytest process
also reported `torch.cuda.is_initialized() == False` at exit.

## 2026-12-12 · Banana imagined placement rewards

The four-state regression reproduced the old landing gate rejecting a
12 mm plate gap. Banana now uses a 15 mm landing gap and a 10 mm sigmoid
width. The imagined early-open cost is 0.5/s, the placed closed-command
cost is 0.2/s, and placement pays 0.5/s. The same regression checks the
success proxy's 1 mm support tolerance independently.

In the CPU regression, the rewards at 18 mm hovering closed and at 12 mm
closed, commanded open, and fully released were 0.01787838, 0.02351437,
0.03352062, and 0.04352062 per step. The stationary returns at gamma 0.99
were 1.78783762 for hover and 4.35206169 for release. The placed closed
state had gradients of −0.54388784 per metre of object height and
+0.005015 per raw gripper command unit. The landing term contributed
−0.13609435/m and −0.02112788/m at 40 and 60 mm, respectively.

Against `e9d55bc`, 64 seeded BoxInBin samples per dtype had zero maximum
absolute differences in rewards, state gradients and action gradients
in float32 and float64. ShelfPlace had reward deltas of at most
7.45e-9 and 1.39e-17, respectively, and zero gradient differences.
`uv run pytest -q -m 'not gpu' tests/test_reward_gradients.py -s` passed
67 tests in 6.11 s with CUDA hidden, a private `/dev` and CUDA/NVML driver
stubs. `torch.cuda.is_initialized()` was `False` at pytest exit.

`uv run ruff check src tests` reported `All checks passed!`.
`uv run pytest -q -m "not gpu"` passed 362 tests with 21 deselected and
24 warnings in 398.97 s using the same CPU isolation and one thread for
OpenMP and OpenBLAS. `torch.cuda.is_initialized()` was `False` at exit.

## 2026-12-12 · Closed-grasp placement rewards for six tasks

The new boundary tests against `383304b` found that shelf place rejected a
12 mm gap and the other five tasks lost reward on the first stationary
closed command at the goal. Updated only imagined shaping for shelf place,
knob turn, door open, mug hang, square and drawer. Drawer uses the endpoint
seat test for placement credit and the previous state for command costs.

With CUDA hidden, a private device tree, CUDA/NVML stubs and one OpenMP
and OpenBLAS thread, the focused `uv run pytest -q -s -m "not gpu"` selection
on placement and command gradients passed 12 tests. At 50 ms per step,
all six had strictly increasing rewards for hovering closed, placed closed,
commanding open and fully open. The placed closed action slope was +0.005015.
Stationary returns at gamma 0.99 ranged from 1.2602 to 4.0149 for hovering
and 4.0127 to 6.4805 for release. Drawer reached 7.7742 with the slide shut.
A seeded CPU comparison (383304, 64 rows per task and dtype) against
`383304b` gave zero maximum absolute change in BoxInBin and Banana rewards
and pre-state, action and post-state gradients in float32 and float64.

`uv run ruff check src tests` passed. `uv run pytest -q -m "not gpu"`
passed 363 tests with 21 deselected and 24 warnings in 398.44 s.
`torch.cuda.is_initialized()` was false at pytest shutdown and Python exit.
No training or policy evaluation was run.

## 2026-12-12 · Bound SAT autograd storage for imagined pad gaps

Above 32 probe/piece pairs, `pad_gaps_at_pose` searches eight pieces at a time
without gradients, including mesh refinements, then differentiates one pair per
probe. At most 32 pairs retain dense `amin`. In a symmetric tie at 36 pairs,
`argmin` selected the first piece, preserving the gap but changing the probe's
x derivative from 0 (shared gradient) to -1. At 32 pairs both gave 0.

On 64 CPU rows of four pads against 37 bowl pieces, a
`saved_tensors_hooks` probe against `d7c1089` measured unique saved storage of
7,181,280 → 190,688 bytes eager and 5,684,704 → 162,016 bytes with AOT eager.
Neither optimized run saved a tensor starting with (64, 4, 37).

`uv run pytest -q -s tests/test_reward_gradients.py -k 'pad_sat or pad_piece or pad_imagination'`
passed 10 tests. Eager and static fullgraph AOT eager matched dense gaps exactly
and gradients within 2.99e-8 on the bowl and synthetic unions. Reward, initial
state gradient and action gradient errors were zero for 16 shelf steps and one
step each of BoxInBin and Banana. No GPU memory or training run was measured.

With CUDA hidden, a private device tree and one OpenMP and OpenBLAS thread,
`uv run ruff check src tests` passed. `uv run pytest -q -m "not gpu"` passed
373 tests with 21 deselected and 25 warnings in 489.35 s.
`torch.cuda.is_initialized()` was false at pytest shutdown and Python exit.

## 2026-12-12 15:33 JST · WP5 training contact budgets

Sized the three bindings from the reported 64-world, 100-step random-action
peaks (`0.3 * randn`). On CPU, compiled `make_train_env_cfg(task, 1)`, applied
the simulation options and ran `mujoco.mj_forward` on fresh `MjData` at qpos0.
Pairs are contacts and constraint rows per world.

| Task | Reported rollout peak | Training capacity | qpos0 before | qpos0 after |
| --- | ---: | ---: | ---: | ---: |
| square | 23 / 84 | 64 / 224 | 40 / 134 | 40 / 134 |
| mug_hang | 69 / 223 | 160 / 512 | 269 / 821 | 0 / 14 |
| drawer | 19 / 72 | 64 / 224 | 30 / 105 | 30 / 105 |

Only the mug and tree needed separation before training reset. Play retained
all three native poses and budgets. Mug sensor capacity stayed at 512.
One CPU Warp warmup step (`env.sim.reset()`, `env.sim.step()`) reported
overflow 0 for each task. No GPU memory measurements were taken.

With CUDA hidden, a private device tree and one OpenMP and OpenBLAS thread,
`uv run ruff check src tests` passed. The three WP5 RL test files passed
38 tests. `uv run pytest -q -m "not gpu"` passed 377 tests with 21 deselected
and 23 warnings in 392.96 s, including exact mug reset layout agreement for
seeds 0, 17, 47 and 53. `torch.cuda.is_initialized()` was false at pytest exit.

## 2026-12-12 16:47 JST · Square alignment and descent in imagination

On `2c89569` the held nut earned the same reward at 0°, 20°, 45°, 70° and
90°. Replaced the two transport targets and constant carry credit with a
single alignment-guided target. The 10 mm axial and hole sigmoids alone
still gave dR/dz of +0.23556 at −17 mm and −0.21676 at 30 mm with 25° yaw.
The axial margin measures both ends of the rod. Scaling the surrogate by
alignment before threading and switching it off afterwards corrected both
signs without changing the hard gate or native task.

With CUDA hidden and one OpenMP and OpenBLAS thread, `uv run pytest -qs
tests/test_square_rl.py -k 'square_fourfold or square_aligned or square_misaligned or threading_and_release or hover_to_release'`
passed 5 tests. At 40 mm dR/dz was −0.23407/m. Both misaligned cases
lifted (+0.02178/m lateral, +0.07019/m yaw). The 23 mm hover and 19 mm
release values at gamma 0.99 changed from 4.01492/6.48049 to 2.53696/5.24785.
A separate float32 CPU sweep from 65 to −17 mm in 1 mm steps gave 83
negative derivatives and a minimum reward increase of 2.246e−5.

`uv run ruff check src tests` passed. With a private device tree,
`uv run pytest -q -m "not gpu"` passed 381 tests with 21 deselected and
23 warnings in 393.78 s. `torch.cuda.is_initialized()` was false at
pytest shutdown and Python exit. No training or policy evaluation was run.

## 2026-12-12 22:13 JST · Square seating tolerances in imagination

Allowed 8 mm of lower axial overrun, height error and penetration and 10°
of tilt in Square imagination. Kept the upper end, support, release and
native landing unchanged. Against `8d23b38`, a stationary zero-delta replay
at −21.143 mm recovered 0.064146 per step from 0.005443 and earned +10 on
step 10. At −25 mm with 1.5 mm offset and 6° roll, the rim penetrates
9.518 mm. Both faces keep threading and 0.060362 reward but fail the 8 mm
penetration limit. At −23 mm the same offset and roll pass.

Default geometry and contact outputs matched the baseline byte for byte
over 1,024 poses per dtype (float32 and float64). Both 83-point descent
sweeps were monotone. With a private CPU device tree and one OpenMP and
OpenBLAS thread, `uv run ruff check src tests` passed, `uv run pytest -q
tests/test_square_rl.py tests/test_reward_gradients.py` passed 121 tests in
19.47 s and `uv run pytest -q -m "not gpu"` passed 407 with 21 deselected
and 23 warnings in 392.47 s. CUDA stayed uninitialized at pytest shutdown
and Python exit. No training or policy evaluation was run.

## 2026-12-12 23:27 JST · Drawer final hold and action history

Removed the extra 1 mm imagined clearance margin, aligned rest limits and
bounded actor and critic action history to stop feedback amplification.
Control and costs retain raw actions. CPU replay against `7d46ac9` recovered
85/85 expert positives with 2/1,790 false positives from speed tolerances
and 0/787 on contact. At update 1,000 only 1/8 success−15 windows earned
+10, with 91/128 predicted knob gaps nonpositive. At update 2,000 the mean
16-step survival-weighted bound cost fell from 12.68862 to 0.83516 across
47 starts with all five initial frames clipped.

`uv run ruff check src tests` passed. `uv run pytest -q tests/test_drawer_rl.py
tests/test_reward_gradients.py` passed 96 tests in 21.15 s and `uv run pytest
-q -m "not gpu"` passed 409 with 21 deselected and 26 warnings in 483.85 s.
All checks used private CPU devices. CUDA stayed uninitialized.

## 2026-12-12 23:37 JST · Drawer stage 3 retreat

Moved the imagined panel target from 20 to 70 mm after closure so the hand
earns more for withdrawing. At 30 mm the stage 2 to 3 reward rose from
0.068816 to 0.076013 and the TCP x gradient changed from −0.099007 to
+0.085564 per metre. At 70 mm, clearance was 37.67 mm (32.67 mm with
+5 mm slide error). Rewards and TCP gradients matched `d9d404af` on all
1,740 stage 0–2 expert endpoints. In CPU isolation, `uv run ruff check src
tests` passed, `uv run pytest -q tests/test_drawer_rl.py tests/test_reward_gradients.py`
passed 97 tests and `uv run pytest -q -m "not gpu"` passed 410 in 373.02 s.
CUDA stayed uninitialized. No training was run.

## 2026-12-12 23:59 JST · Square reset before release

Appended `threaded` after `over_peg` to sample grasped states near the seat.
The expert enters `open` at the end of `place_lower`. The new region uses
native threading geometry and ±5 mm around the −17 mm release target in the
peg frame. The loader still takes its category order from each bank.

On CPU, `_episode_batch` with seeds 0–3 produced four successful trajectories.
All four restored endpoints passed `validate_detailed` for 0.5 s with both
pad sides touching at all 11 samples, zero stops and zero penetration
violations (minimum signed distance −0.582 mm, limit −2 mm). Final peg-frame
heights were −13.399, −15.510, −16.198 and −14.559 mm. Maximum absolute
drift was 0.413 mm and maximum target error was 3.639 mm.

Running `collect("square", categories_for("square"), range(4), 4, "cpu")`
independently accepted 24/24 snapshots, four per category. The temporary
six-category bank restored all 24 and reproduced the release timings below.
In CPU play mode, all 1,280 rows of the five-category held-out bank
restored with matching poses and gripper settings and zero velocities.
From fresh `threaded` resets, repeated zero pose deltas with gripper +1
ended robot contact on step 9 in all four worlds. The native predicate
first passed at steps 12, 12, 11 and 11. The ten-step
streak completed at 21, 21, 20 and 20 versus 23, 22, 22 and 23 from
`over_peg` on the same seeds. All four terminations exceeded 16 steps.

In a private CPU device tree, `uv run ruff check src tests` passed,
`uv run pytest -q tests/test_square_rl.py` passed 44 tests in 12.62 s and
`uv run pytest -q -m "not gpu"` passed 411 in 494.79 s with 21 deselected
and 26 warnings. CUDA stayed uninitialized. No policy training was run.

## 2026-12-13 00:49 JST · Limit imagined outlier gradients

SuperMimic now uses twice the Huber loss at delta 5. Set
`--critic-huber-delta 0` for MSE. Older checkpoints accept the new default
or an explicit delta. Imagined workspace and spring costs follow the tangent
above 5 normalized units. Native rewards are unchanged.

On Drawer Plan B v2 checkpoints 2000 and 3001, 16 steps from four starts
per category (32 total) showed no spontaneous spike. Injecting one joint
setpoint error at step 8 to reach load 30 and propagating it reduced the
pre-clip critic gradient norm from 5913 to 45 and 6409 to 57 respectively
with both changes. This CPU stress test does not establish the cause of
historical spikes. In private CPU devices, `uv run ruff check src tests`
passed and `uv run pytest -q -m "not gpu"` passed 418 tests in 537.46 s
(21 deselected, 27 warnings), including exact in-range loss and gradient
comparisons and legacy CLI resume. CUDA stayed uninitialized.

## 2026-12-13 00:43 JST · WP6 tee_place

Bound the free T and visual mocap outline to the 5 × 51 actor and added six
expert resets through `lowered`. Replay excludes the outline from collider friction. The
imagined pinch uses the 40 mm stem. Carry uses full-circle yaw error and
the remaining descent from a single clearance waypoint. Native success stays
unchanged. Projecting moving finger hulls onto both T boxes fixed 15 missed
release frames from loose mesh bounds. The 1 mm gap and 5° tilt gates then
recalled 40/40 final frames with 0/912 contact false positives on seeds 0–3.
The imagined speed limits (0.03 m/s, 0.5 rad/s) admitted seven additional
contact-free frames above the native limits (0.01 m/s, 0.1 rad/s).

The original hover check rejected two of four snapshots because expert
variation raises the waypoint by up to 20 mm. Including that range passed
all 24 zero-relative 0.5 s holds. After holding `lowered`, fixed open
commands ended contact at step 10, first passed native success at steps
13/12/12/13 and completed the streak at 22/21/21/22. Immediate opening from
fresh resets took 22 steps in all four worlds.

On CPU, MuJoCo qpos0 and the first Warp step used 8 contacts and 38 rows.
Across 250 physics substeps each at 16 and 64 worlds, peaks were (8, 40)
from live layouts and (16, 64) mixing live and bank resets, with zero
overflow. Training reserves (64, 224) and play retains (256, 1024).

In a private CPU device tree, `clab resets collect --task tee_place --num-envs 4
--per-category 4 --device cpu --out runs/wp6/accepted.pt` accepted 24/24.
`uv run pytest -q tests/test_tee_place_rl.py tests/test_reward_gradients.py`
passed 84 tests in 394.81 s. The largest actor history error was 2.50e-7.
Stationary rewards were 0.014823, 0.023950, 0.033956 and 0.043956 from
hover to release. The CPU runner updated the world model and policy once,
restored the checkpoint and matched the exported actor. The training CLI
requires CUDA and was only checked up to that guard.
`clab eval policy` on CPU with graph mode auto ran one episode per start
including category zero. The one-update smoke actor had 0/7 successes,
six guard stops and no nonfinite events. This run only checks evaluation integration.

`uv run ruff check src tests` passed. `uv run pytest -q -m "not gpu"` passed
417 tests in 882.72 s with 21 deselected and 27 warnings. Both pytest
sessions asserted that CUDA stayed uninitialized at exit.

## 2026-12-13 01:05 JST · GearMesh RL and SuperMimic

Added the loose gear and passive bearing to replay. Each of five actor
frames ends with cos(q), sin(q) and dq (54 values per frame). The imagined
target descends 45 mm as the bore, tilt and 18-tooth phase align. The
30 mm boss uses a 28–32 mm opening band. Projecting the linkage hulls onto
boss axes corrected 16 false overlaps on release without relaxing contact.

In a private CPU device tree, `clab resets collect --task gear_mesh --device cpu
--num-envs 4 --per-category 4 --out runs/cpu/bank.pt` accepted 24/24 holds
on seeds 0–3. Zero pose deltas with an open command from seated ended
contact at step 8 and completed native success at step 19 in all four worlds.
Across 1,300 frames the proxy recalled 150/150 native positives and fired
on 0/714 contact frames. Four additional clear frames passed one step early
at 10.85–12.98 mm/s under the imagined 30 mm/s cap. Hover, seated closed,
open command and released rewards were 0.025250, 0.034280, 0.044286 and
0.054286 per step. The direct command slopes were −0.0125 and +0.005.

The training CLI requires CUDA. The CPU runner with `smoke_profile` took
92 transitions, updated the model three times and the policy twice, restored
iteration 3 and exported the actor. Maximum observation error was 3.58e-7
with no physics or contact-match overflows.

Per-world peak contacts and constraint rows at 1 ms were (120, 377) over
32 random policy steps in 16 training worlds and (128, 401) on 16/16
successful experts (seeds 0–15, 343 steps, zero overflow). Training separates
the initial bodies to reduce qpos0 from (240, 735) to (0, 15) and uses
(192, 640). Play retains (512, 2048). The larger expert batch recalled
850/850 positives with 0/2,801 contact false positives and 16 clear extras.

`uv run ruff check src tests` passed. `uv run pytest -q tests/test_gear_mesh_rl.py
tests/test_reward_gradients.py` passed 87 in 462.67 s (2 warnings).
`uv run pytest -q -m "not gpu"` passed 427 in 1,000.01 s (21 deselected,
28 warnings). PyTorch CUDA remained uninitialized.

`clab eval policy --task gear_mesh` ran one CPU episode per category with
the one-update test actor, automatic graph mode and zero protocol seeds.
Seated succeeded, five starts hit the guard and the full task timed out.
This checks integration only. No full training or GPU run was performed.

## 2026-12-13 · WP6 hook_pull (CPU)

The model predicts both free joints with separate base-frame rotation
increments. EVD2 varies both bodies. Replay includes both sets of inertial
parameters, arch pose and all task collider frictions. Each 78-value actor
frame appends the cube in arch, TCP and hook coordinates to the 51 shared
values. Five frames go directly to the existing deployment actor.

The 25 mm grip is the pinch target. Imagined transport follows the entry
lane, straightens the shaft, steps behind the cube and pulls to x = 0.54 m.
An initial height cue caused six descending score intervals during insertion.
Retiring it inside the low tunnel made all 100 sampled intervals increasing.
The 0.5/s premature release cost ends when the cube is out and on the table.
Continued grasp is valid. Real success still uses the native cube predicate.

In a private CPU device tree, `uv run clab resets collect --task hook_pull
--num-envs 4 --per-category 4 --device cpu --out runs/bank.pt` accepted
28/28 on seeds 0–3. Replaying all seven categories for 0.5 s passed 28/28
with both free bodies within 5 mm, no excessive penetration and no stops.
From pulled, three +x commands followed by +z (0.25 normalized, jaws closed)
completed native success in 15/10/10/10 steps.

MuJoCo qpos0 used (42, 140) contacts and constraint rows. The first Warp
step used (31, 107). At both 16 and 64 worlds, 250 physics ticks of random
actions peaked at (16, 64) from live starts and (24, 88) mixing all eight
starts. No overflow occurred. Training uses (64, 224), play the native budget.

`uv run pytest -q tests/test_hook_pull_rl.py tests/test_reward_gradients.py`
passed 84 tests in 617.59 s. Maximum actor history error was 2.53e-7, critic
error zero. At hover, entry, insertion, engagement and pull, mean dense rewards
were 0.015971, 0.016675, 0.017434, 0.018071 and 0.039749 per step. With
gamma 0.99 their stationary values range from 1.60 to 3.97.

The surrogate recalled 40/40 native positives in 1,658 active expert frames.
It admitted 28 additional frames. None of the expert frames had robot/cube
contact. Four forced pad contacts were rejected. A separate sweep moved the
cube laterally on both sides of each restored grasp in 0.5 mm steps, refreshing
the sensor cache at each pose. It rejected 109/109 native contacts and accepted
179/219 clear poses. The 1 mm margin and hull approximation are conservative
near the fingers.

The CPU runner updated the world model and policy once, restored identical
weights and matched the deployed actor. `clab export policy` and
`clab eval policy --task hook_pull --checkpoint runs/smoke/model_000000.pt
--bank runs/bank.pt --episodes-per-category 1 --clab-seeds 0 --num-envs 8
--device cpu --cuda-graph-mode auto` ran successfully. The smoke actor won
only from pulled (1/8), with three guard stops and zero nonfinite events.
This checks integration only. `uv run ruff check src tests` passed and
`uv run pytest -q -m "not gpu"` passed 430 tests in 1496.61 s (21 deselected,
29 warnings). Both pytest sessions asserted CUDA was uninitialized at exit.

## 2026-12-13 02:00 JST · Sweep RL and SuperMimic

Added broom and three-cube dynamics, six relative cube poses per frame
(105 × 5) and fall timeouts for all four bodies. Imagination rewards each
entry, guides the broom behind the farthest remaining cube and then lifts
to 50 mm. A closed grip stays valid after placement. At gamma 0.99 the
stationary values for zero through three cubes inside were 1.376, 2.469,
3.684 and 7.451. Native success and the vendored task are unchanged.

In a private CPU device tree, `clab resets collect --task sweep --num-envs 4
--per-category 4 --device cpu --out runs/sweep.pt` accepted 28/28 holds
without stops or excess penetration. Seeds 2 and 3 finished after two
strokes, so a fixed third stroke missed them. Tuple phases select the last
completed lower and free per world. Seeds 0–3 reached native success from
the last free with closed jaws in 10, 17, 10 and 10 stationary steps or
10 steps each lifting. Seed 1 briefly exceeded the native angular limit.

At 1 ms resolution the contact and constraint peaks were (16, 64) in
32 random steps at both 16 and 64 worlds and (30, 106) on the four experts.
Separating startup bodies reduced qpos0 from (85, 269) to (0, 14).
Training uses (48, 176), play (384, 1536). No overflows were observed.

`uv run pytest -q tests/test_sweep_rl.py tests/test_reward_gradients.py`
passed 84 tests in 738.40 s. Across 2,780 expert frames the candidate
recalled 303/303 positives with 0/816 contact false positives and no
other extras. Actor history error peaked at 2.98e-7 and critic error was
zero. The CPU runner collected 12 transitions, updated model and policy
once, restored iteration 1 and matched the exported actor.

`clab eval policy --task sweep` ran one CPU episode per start with this
smoke checkpoint, graph mode auto and zero protocol seeds. Only all_swept
succeeded. Six starts hit guard stops and the full task timed out, with no
nonfinite events. This checks integration only. No full training or GPU run.

`uv run ruff check src tests` passed. `uv run pytest -q -m "not gpu"`
passed 439 tests in 2,027.31 s with 21 deselected and 30 warnings.
Both pytest runs asserted that PyTorch CUDA stayed uninitialized.

## 2026-12-13 · WP6 color_sort (CPU)

Starting from `eba5c54`, replay now integrates all three free joints in
base axes. Context includes their EVD2 mass, inertia and CoM, three tray
poses and all 18 task collider frictions. The layout pool needed its own
`num_envs` for the expert's per-world choice buffers. The red pair uses the
shared frame. Green and brown each add cube in tray, cube in TCP and tray
in TCP (27 values). Deployment uses 5 × 105 values with no process input.
Maximum plant and actor history errors were 4.17e-7 and 2.53e-7, critic zero.

In a private CPU device tree, `uv run clab resets collect --task color_sort
--num-envs 4 --per-category 4 --device cpu --out runs/bank.pt` accepted
32/32 on seeds 0–3 in 591.39 s. All eight categories passed the 0.5 s
hold without stops, penetration failures or lost conditions. From lowered_2,
pure opening completed the native ten-step hold in 23/23/23/23 steps.

The four varied expert runs finished in 716/795/743/673 policy steps.
Of 2,927 active frames the surrogate recalled 40/40 native positives.
Hull and pad clearance rejected every robot contact (524 red, 533 green,
520 brown) and 68/68 contacts in a ±4 mm lateral scan at 0.5 mm spacing.
Seven extra positives had maximum cube speeds of 0.0105–0.0277 m/s,
above native 0.01 but within the imagined 0.03 m/s limit.

A pinch locks the active cube. Otherwise only the nearest remaining cube
in xy gets approach gradients. Masking the landing derivative also removed
a pull on an idle cube near a tray edge. At frozen expert poses, repeating
the gripper command with action L2 and without the success event, mean
`mdp.reward` over the ten stages was 0.008734, 0.013995, 0.023995, 0.034711,
0.040187, 0.065504, 0.071771, 0.076995, 0.086995, 0.094495. The minimum
increase across all four paths was 0.004837. At gamma 0.99 the final
stationary value was 9.4495, below the one-time +10.

Separating all six props at training startup reduced MuJoCo qpos0
(ncon, nefc) from (45, 149) to (12, 14). Sampling every millisecond,
experts peaked at (22, 82). Over 250 ticks per start mode, random actions
at 16/64 worlds peaked at (12, 52) for live starts and (16, 64)/(20, 76)
for mixed starts. No overflow occurred. Training reserves (56, 208)
per world, play retains (384, 1536).

The CPU runner updated the world model and policy once, saved and restored
identical world-model, actor and critic weights. `uv run clab export policy
--checkpoint runs/preflight/smoke0/model_000000.pt --output runs/actor.pt`
exported the matching actor. `uv run clab eval policy --task color_sort
--checkpoint runs/preflight/smoke0/model_000000.pt --bank runs/bank.pt
--episodes-per-category 1 --clab-seeds 0 --num-envs 9 --device cpu
--cuda-graph-mode auto --output runs/eval.json` succeeded from over_tray_2
and lowered_2 (2/9, zero stops or nonfinite events). This is an integration
check on the small collection bank. No full training or GPU run.

At 03:36 JST, `uv run ruff check src tests` had passed, followed by
`uv run pytest -q tests/test_color_sort_rl.py tests/test_reward_gradients.py`
(88 passed, 2 warnings, 2037.60 s) and `uv run pytest -q -m "not gpu"`
(449 passed, 21 deselected, 31 warnings, 3780.05 s). Both pytest processes
reported `torch.cuda.is_initialized() == False` at exit under bwrap with a
private /dev, hidden driver libraries, no visible GPUs and one OpenMP and
OpenBLAS thread each.

## 2026-12-13 02:45 JST · Cup stack RL and SuperMimic

Added three free joints with base-frame twists and left rotation increments.
The 78 × 5 actor uses all cup pairs and all three TCP-relative poses. Context
has no fixture. For seeds 0–3 the three mass, inertia and CoM records and 84
friction triples matched the training EVD2 samples exactly. The delta round
trip peaked at 1.19e-7, actor history at 2.98e-7 and critic error at zero.

In a private CPU device tree, `clab resets collect --task cup_stack --num-envs 4
--per-category 4 --device cpu --out runs/bank.pt` accepted 32/32 holds in
408.2 s. Lift, hover and lower openings measured 65.12–65.46 mm for middle
and 56.12–56.31 mm for small. Release was 15.5–18.7 and 18.2–22.2 mm above
the respective seats. Opening from release_small took 25 steps for each seed,
also with a 1 mm upward command after step 14. Both expert releases are named
open. Sampling 15 steps after place_small_lower catches first landing and
gave four 10-step successes from small_released.

At 1 ms resolution (contacts, constraints) peaked at (0, 14) at qpos0,
(48, 160) on four experts, and (18, 70) in 16 random steps from live resets
at both 16 and 64 worlds. Mixing all nine starts gave (51, 168) and (48, 160)
respectively. No overflow occurred. Training uses (128, 448), play (384, 1536)
and sensor matching retains 384 slots for dense rim contacts.

Across 2,095 active expert frames, the surrogate recalled 40/40 positives
with no extras, including 0/1,227 robot contacts. Raising the stationary
stack in 0.5 mm steps rejected 137/137 contacts and accepted 19/27 clear
poses. The enclosing frusta and 1 mm release margin are conservative.
At 4,096 CPU rows, the clearance backward pass retained 67.74 MiB of unique
tensor storage. This does not measure GPU memory. At gamma 0.99 the eight
stationary values including action L2 were 1.388, 2.125, 3.125, 5.059,
5.888, 6.577, 7.577 and 8.929 before the one-time +10 event.

The CPU runner collected 12 transitions, updated model and policy once,
restored identical weights and matched the five-frame actor from
`clab export policy`. With one episode per start, `clab eval policy --task
cup_stack --checkpoint runs/smoke/test_runner_restore_and_export0/model_000001.pt
--bank runs/bank.pt --episodes-per-category 1 --clab-seeds 0 --num-envs 9
--device cpu --cuda-graph-mode auto` succeeded from over_middle,
release_small and small_released. Six starts timed out. There were no stops
or nonfinite events. This checks integration only. No full training or GPU run.

At 04:17 JST, `uv run ruff check src tests` had passed, `uv run pytest -q
tests/test_cup_stack_rl.py tests/test_reward_gradients.py` passed 86 tests
in 1,721.41 s (2 warnings) and `uv run pytest -q -m "not gpu"` passed 453
in 4,275.11 s (21 deselected, 32 warnings). Both pytest runs asserted that
PyTorch CUDA was uninitialized at exit.

## 2026-12-13 04:50 JST · Drawer v3 release and bootstrap diagnosis

Starting at ba03e45, used private CPU devices throughout. The v3 log records
SIGTERM after 2500 and a checkpoint at 2501. No replay or 2200 weights were
saved. The logged policy loss, undiscounted rewards and survival constrain
the mean discounted bootstrap to [−9.152, −8.982] at 2200 and
[−112.421, −112.255] at 2250. The exact 345.36 gradient cannot be recovered.

With the diagnostic directory in `D`, ran `"$D/cpu" env
PYTHONPATH="$D:$D/baseline/src" uv run python -u "$D/attrib.py" 2501
window baseline` against the archived baseline, also for 2000. Before
editing, eight starts per category in the reset batch gave pre-clip
actor norms of 8.04 and 10.27. From steps 24–31 of eight held-out T3 expert
traces, 16 free actor/WM steps gave 213.00 and 6608.98. Discounted rewards
alone gave 1.324 and 1.130, terminal values alone 212.60 and 6636.96.
The partial release witness reached 60.19 and 65.37 standard deviations.
Zeroing it still left two extreme values in 2501. Drawer now interpolates
the critic's stage and slide reference through release and projects finite
actor and TD bootstrap values to ±12. The raw fit and actor inputs remain
unchanged. In `final_metrics.py 2501 2000`, the paired release norms fell to
16.90 and 13.00, minimum objectives from −1191.55 and −6266.17 to 1.59 and
−9.62. The value change alone preserved both unaffected sub-batch gradients
exactly (60 and 56 rows). The full patch preserved both T0 control rows
exactly in `row.py`.

In `real/replay.py` and `real/mujoco_cpu.py 3 4 5`, policy 2000 failed
to lower while holding and missed the knob from T4. The double-precision
MuJoCo plant completed 0/8, 0/8 and 5/8. In `stages/expert.py` all eight
T3 experts succeeded with the existing bank. At 16 steps the WM missed
all eight entries despite a 2 mm mean TCP height error. Share descent
credit with the TCP, keep the hand open during withdrawal, guide it over
the rim and detach the moving panel target from slide progress. In
`stages/compete.py after` the seated open objective rose from −802.70 to
4.01 vs 1.85 for holding. The old critic still favors waiting at T3 and T4.
Of 1,549 warnings in 3,581 completed episodes at 1400–1700, 1,518 included
infeasibility. In `stop.py after` a T5 push reached load 1.127 vs WM 0.772.
Discourage further translation into existing spring load. Native rewards,
process transitions and banks are unchanged. No retraining or claim of
improved success or stop rates.

In bwrap, `uv run ruff check src tests` passed. `uv run pytest -q -m "not gpu"
tests/test_drawer_rl.py tests/test_kuka_mdp.py tests/test_opt_learner.py
tests/test_reward_gradients.py tests/test_supermimic_resume.py` passed 142
tests in 250.32 s (7 GPU cases deselected, 23 warnings). CUDA remained
uninitialized at exit. CPU fullgraph eager-backend forward and actor
gradients matched exactly. Both v3 snapshots restored matching network,
normalizer and optimizer tensors in the CPU runner before its required
CUDA RNG device-count check (one saved, zero visible). GPU resume remains
untested.

## 2026-12-13 07:47 JST · tee_place v1 release and critic

At 2a5a25f, the v1 log shows SIGTERM after iteration 2500 and a save at
2501. At 2050 the critic loss was 157.602 and the pre-clip policy gradient
norm was 598.052. No replay or 2050 weights survived to attribute that update.

In a private CPU device tree, `"$D/cpu" uv run python "$D/real.py" cf 2000 2501`
used the first 16 held-out starts per category with FP64 MuJoCo and impedance.
Both actors carried the lowered T away without releasing, reaching mean XY
errors of 220 and 103 mm at step 160. Fixed opening succeeded 16/16 at steps
21–22. In `expert.py`, seeds 0–3 gave 40/40 native recall, 0/912 contact
false positives and five extra clear frames. Both 1k and 2k WMs earned +10
in all 16 full-expert windows at each of 15, 10 and 5 steps before success.

In `probe.py`, changing only the release count scale moved the 2501 mean
value on measured open endpoints from −139.74 to 4.36. Give this critic
feature a one-step standard deviation floor. A 2k high drop also reached
−354 with zero streak, so use the existing ±12 actor and TD bootstrap limit.
With identical weights in `diag.py before` and `diag.py after`, 2501 lowered
open minus hold J rose from −174.696 to 2.319. Mean first open-command
gradients went from −0.00659 to 0.06898 at 2k and −5.177 to 0.07082 at 2501.
The 2k critic still prefers holding high over a fixed descent. No retraining.

`parity.py` matched the other 13 critics and their input gradients exactly.
The new regression failed against the baseline. `uv run ruff check src tests`
passed. With the CPU marker selection, `uv run pytest -q tests/test_tee_place_rl.py
tests/test_reward_gradients.py tests/test_kuka_mdp.py` passed 106 tests
(5 GPU cases deselected, 395.36 s). Learner, resume and two tee checks passed
23 (2 deselected, 261.94 s). Both exited with CUDA uninitialized.
`resume.py` loaded the original train bank and matched 1k's contract, learned
tensors and optimizer state before the CUDA RNG count check (one saved, zero
visible). The replay must refill. GPU resume and policy improvement are untested.

## 2026-12-13 · WP6 shape_sorter (CPU)

From `97cb81d`, four free blocks use base-axis rotation increments. Only
those blocks can fall. The 331 context values include the fixed base pose,
four randomized inertials and friction on all 56 task colliders. The 50
base boxes and six block geoms shared one EVD2 surface multiplier per
world (1.00865, 1.03682, 0.91043, 0.86021 at seed 17). Each 105-value
frame packs previous action, arm and driver, TCP, base in TCP, then each
block in its matching hole frame and in TCP in SHAPES order. Five frames
need no process input. Plant and actor history errors were at most
3.58e-7 in the six-step reconstruction test. Critic error was zero.

Only imagination relaxes seating to 7 mm lateral and axial error and
10 degrees of tilt and symmetry-reduced yaw. Release requires floor
support within 1 mm above the seat, over 1 mm of hand clearance and
speeds at most 0.03 m/s and 0.5 rad/s. A single target lowers from
135 to 60 mm above the base root as alignment improves. Detaching the
target height keeps the alignment gradient pointed toward the hole.
For a diagonal cylinder pinch, projecting finger hulls and pads along
the jaw direction recovered clearance missed by block axes alone.

Training separates the five bodies at startup, reducing MuJoCo qpos0
(ncon, nefc) from (205, 371) to (0, 14). A cross grazing multiple rims
produced 75 sensor matches and overflow bit 64 with the default limit.
Raising the match limit to 512 cleared it. Four simultaneous rim contacts
peaked at (153, 473) with no overflow. Training reserves (192, 640)
and play retains (512, 2048).

Four varied experts (seeds 0–3) completed in 1295/1258/1141/1149 steps.
Across 4843 active frames the proxy recalled 44/44 native positives.
It rejected all 607/774/599/614 robot contacts in SHAPES order, plus
68/68 per shape in ±4 mm scans at 0.5 mm spacing. Two extra positives
without contact reached 0.0105 m/s or 0.1091 rad/s, exceeding native
rest limits. At the 16 carry endpoints the measured openings in mm were
44.228–44.229, 44.521–44.523, 38.330–38.342 and 44.522–44.531.
Mean triangle pinch y was 6.426 mm (asset 6.495 mm). The imagined bands
are 35–43 mm for triangle and 41–49 mm otherwise.

For carry, closed insertion, open command and release in round 0, carry
and release in rounds 1 and 2, then the four stages in round 3, mean
`mdp.reward` was 0.006722, 0.009993, 0.019993, 0.025718, 0.030756,
0.049750, 0.054731, 0.073478, 0.078769, 0.081994, 0.091994, 0.095995.
Repeating the command removes the rate cost, retaining action L2, measured
velocities, spring and workspace costs. Without the terminal event the
smallest increase across the four paths was 0.003186. At gamma 0.99,
stationary values ranged from 0.66257 to 9.59950, below the one-time +10.

The first bank batch accepted 34/36. In seed 3 at carry_1 and after_third,
a supported circle briefly reached 0.191 and 0.125 rad/s. The bank now
checks native insertion at restore, then requires the same blocks to
stay released, supported and inside the native depth and lateral limits
at each sample. All four must stay within 5 mm and 2 degrees of their
restored poses. Replaying the same 36 holds gave maximum drift 0.6174 mm
and 0.0855 degrees, and maximum penetration 0.4239 mm across five entities.
Native success and its speed thresholds are unchanged.

A fresh `uv run clab resets collect --task shape_sorter --num-envs 4
--per-category 4 --device cpu --out runs/bank.pt` took 1067.42 s.
All nine categories passed 4/4 with zero stops, penetration failures or
lost conditions. The original 34 accepted rows were identical. From
inserted_3, pure opening gave the first native positive at steps
13/12/12/13 and completed the ten-step streak at 22/21/21/22.
Adding a 1 mm upward relative command gave 14 and 23 steps in every world.

At 1 ms resolution the four experts peaked at (31, 109). In 250 ticks
per start mode (seed 17, random actions seeded 42), 16/64 worlds peaked
at (19, 73) for both live starts and (24, 88)/(27, 97) for mixed starts.
No physics or sensor overflow occurred in these runs.

The CPU smoke runner updated the model and policy once, saved and restored
identical model, actor and critic weights and matched the five-frame
deployed actor. `uv run clab export policy --checkpoint runs/checkpoint/smoke0/model_000000.pt
--output runs/smoke-actor.pt` exported the actor. With the same checkpoint,
`uv run clab eval policy --task shape_sorter --checkpoint runs/checkpoint/smoke0/model_000000.pt
--bank runs/bank.pt --episodes-per-category 1 --clab-seeds 0 --num-envs 10
--device cpu --cuda-graph-mode auto --output runs/eval.json` succeeded
from inserted_3. Full task and after_first had guard stops. Seven starts
timed out with no nonfinite events. This checks integration on the small
collection bank only. No full training or GPU run.

In bwrap with private devices, hidden drivers and one OpenMP and OpenBLAS
thread each, `uv run ruff check src tests` passed, then
`uv run pytest -q tests/test_shape_sorter_rl.py tests/test_reward_gradients.py`
passed 93 tests with 2 warnings in 4572.19 s.
At 07:47 JST `uv run pytest -q -m "not gpu"` finished with 470 passed,
21 deselected and 41 warnings in 8901.24 s. Both pytest processes
confirmed `torch.cuda.is_initialized() == False` at exit.

## 2026-12-13 11:21 JST · Drawer v4 descent and release (CPU)

On 7ab37e7, `funnel/funnel.py 4000` and `6000` replayed 16 held-out T3
starts and eight each from T0–T2 per checkpoint with MuJoCo FP64 and hard
stops. Before failure, neither policy seated the pod or opened at T3. At
16 steps TCP descent averaged +1.25 / −43.61 mm. The 14 / 6 failures lost
bilateral contact outside the tray in stage 1. Hard stops were 0 / 13.
All 16 T1 lifts crossed into stage 1 in 11–13 steps.

Temporary `real.py`, `pairscore.py before` and `after` compared the same
16 commands, γ=0.99. Expert vs hold J on real states was 2.436 vs 2.342
and 2.761 vs 2.629. Both WMs missed all 16 seats. Their expert vs hold J
was 0.634 vs 2.229 and 0.547 vs 2.469. Predicted finger gaps were 9.32 /
6.51 mm vs 39.43 mm measured. The frozen high-start ranking persists.
T3 to stage 2 took 32–36 steps. Append the lowering midpoint and the
second opening step in Drawer only. End-of-lower resets took up to 17
steps to release. A four-step delay failed penetration checks on all four
rows. Keep the original hold, native process and physical thresholds.

In Drawer imagination, count remaining descent at both moving waypoints,
reserve 25% of empty reach for closing within 5 mm between pads, and drop
the carry tilt allowance from the seated width. Wrong lateral slopes fell
from 16/16 to 0/16 at T3 and 8/8 to 0/8 on approach. In continuous expert
windows starting two commands into opening, 16-step WM stage 2 rose from
0/16 to 13/16 and 16/16. J rose 6.130 → 6.572 and 6.804 → 7.336.
`expert/score.py after` on four complete native successes gave 50/50
positive steps and 0/800 contact false positives. Three extra no-contact
positives remain under the existing imagined speed limits.

Ran all commands in bwrap with private devices, CUDA hidden and one
OpenMP and OpenBLAS thread each. `uv run clab resets collect --task
drawer --num-envs 4 --per-category 4 --device cpu --out "$D/validated.pt"`
passed 36/36 holds on seeds 0–3 (405.69 s). `verify_bank.py mj` from the
new release rows reached stage 2 in 15/15/15/15 steps opening and
14/14/15/15 with +1 mm z. Both WMs changed from 17 to 16 on all eight.
`verify_bank.py warp` gave identical release timings. Opening prematurely
at the midpoint failed on 8/8 MuJoCo and 7/8 Warp trials, while both
frozen WMs overvalued it. Continuing the expert from that midpoint
reached stage 2 in 26–27 steps on both real backends. Recheck this gap
after training. `compat.py` restored matching qpos and process fields
for 14/14 original bank rows and ran both actors. Use a new nine-category
training bank and fresh WM pretraining for v5. No production collection
or training was run.

`uv run ruff check src tests` passed. With `PYTEST_ADDOPTS="-m 'not gpu'"`,
`uv run pytest -q tests/test_drawer_rl.py tests/test_reward_gradients.py
tests/test_kuka_mdp.py` gave 126 passed, 5 GPU cases deselected and
13 warnings in 30.95 s. `uv run pytest -q
tests/test_wp5_integration.py::test_reset_cli_and_bank_categories`
passed in 3.22 s. Both pytest exits printed
`torch.cuda.is_initialized() = False`.

## 2026-12-13 20:24 JST · Policy microbatches and substep capture (CPU)

On 32c027c, added optional `--policy-microbatch-size` to bound the 16-step
actor graph. Split starts only, draw ensemble indices in step order, reduce
disagreement over all surviving steps, backpropagate scaled losses and clip
and step once. Critic warmup also splits imagination. Both paths restore
the full time-major critic batch. Resume accepts an absent, saved or
overridden size. A CPU metadata probe with mocked device and environment
read back null and 8 from `params/runtime.json` under `agent`.

In simulation, cache constant CPU-to-CUDA transfers with their source
references. Run endpoint, action and frame warmups twice so TorchScript
can profile and optimize before capture. CPU traces checked stamps
−2/−3/−4, restored step counters and matched eager resets including
hinge tasks and sweep. The mocked sweep constant transferred once for
two requests. No vendored code changed.

Ran `uv sync --extra dev --frozen`, `uv run ruff check src tests` (passed),
`uv run pytest -q tests/test_policy_microbatch.py` (8 passed) and
`uv run pytest -q -m "not gpu"` (498 passed, 21 deselected, 34 warnings
in 10623.50 s). All ran in bwrap with private devices, CUDA hidden and
one OpenMP and OpenBLAS thread each. Every pytest exit asserted and
printed `torch.cuda.is_initialized() == False`.

`uv run pytest -qs tests/test_policy_microbatch.py` compared FP32 batches
32/16/8, horizon 16, Muon and one or two models. Maximum absolute errors
were 2.24e-8 for clipped gradients, 1.17e-10 for weights, 1.20e-7 for
actor loss, rewards, survival and critic inputs, 3.73e-9 for disagreement
and 1.91e-6 for gradient norm. Dynamo compiled one step graph per case.
Peak live saved activation bytes excluding inputs and model storage were
304404/152788/76980 and 468244/236756/121012 respectively.

Additional `PYTHONPATH=tests uv run python` probes used the sweep and
gear_mesh held-state fixtures with seed 47 and hidden widths 32/32/16
for model/actor/critic. The same byte counts were 31749752/15918472/8002832
and 22115616/11094192/5583480. Maximum absolute difference was 1.91e-6
on sweep loss. Driver 535 capture, CUDA memory and GPU training remain
unmeasured.

## 2026-12-13 21:49 JST · Drawer v5 grasp acquisition (CPU)

Investigated drawer_planB_v5 at 9b33c4f. The temporary CPU probes used
`real.py actor`, `real.py force`, `real.py expert`, `offset.py delay` and
`offset.py pulse` with the first 16 held-out rows or equivalent full-task
seeds. With FP64 MuJoCo physics and impedance control the frozen 6k actor
issued no close commands in 15,360 actions from pre-grasp, approach and
full-task starts. Holding pose and closing for 16 steps before handing
back to the same actor gave 15/16 successes. Stock Warp CPU with the FP64
controller also gave 15/16 (`stock.py force`). In `boundary.py`, both
forced and expert actions produced bilateral contact at step 12 and
passed the on-table predicate at step 17 in all 16 rows. The model
predicted the grasp one step early. Swapping just the two witness features
in `critic_probe.py` reduced the forced terminal value from 3.965 to
1.907. Closing still beat the actor on 16/16 imagined returns.

Four steps of retreat put all 16 pods outside the old 5 mm command gate
but still between the pads. All 16 could still be grasped. The action
rate cost favoured staying open. The first predicted grasp also removed
the close credit one tick before the hold cost started. In Drawer
imagination only, use the existing 25 mm readiness distance and split
empty-hand reach evenly between approach and aligned closing. Score each
pad's remaining travel with the reach kernels up to the loaded band.
Continue scoring through first contact. Keep the native task, other tasks,
control, reset banks and all trained weights unchanged.

Compared `score.py`, `grad.py`, `stages/windows.py` and `stages/replay.py`
before and after. At four steps the mean close-minus-open reward at
commands ±0.5 went from −0.000103 to +0.004178. Closure preference on
observed lifts rose from 26/70 to 70/70. With fixed endpoints
`check_signal.py` found negative gripper derivatives on 512/512 forced
and expert transitions, up from 480. The 16-step imagined reward gap
rose from 0.050955 to 0.080473. Closed-loop initial objective derivatives
favoured closing on 16/16 rows. The fixed close sequence still had only
9/16 negative initial objective derivatives with the frozen critic.
Approach gradients weakened but preserved direction. Class comparisons
passed 240/240 and local directions 272/272. Static grasp recall was
128/128 with 0/144 false positives. Dynamic contact proxies still had
69 extra positives. In `replay.py`, rewards matched exactly on 7,373
post-confirmation steps. No retraining or new autonomous success estimate.

The released-start evaluation went from one guard stop at 4k to 42
infeasible stops at 6k. In `stops/replay.py` all 40 reproduced 6k
MuJoCo stops exceeded the negative J6 spring displacement limit when
the right pad pressed the panel. `stops/warp_probe.py` confirmed the
same four early stops among the first 16 rows. No safety thresholds
or panel rewards changed.

At 22:38 JST, `stock_stats.py` showed 0/48 stage-1 entries over 160
steps for the unassisted starts and 16/16 expert successes on Warp CPU.
The forced-minus-actor reward gap there increased from 0.051091 to
0.080310. The first extra on-table predicate probe passed a 16-row
slice to a 32-row inference wrapper. Running inference on the full
batch before slicing fixed the probe. Input SHA-256 checks passed for
both checkpoints and banks.

Added three Drawer regressions for the command window, pad travel and
first contact. In bwrap with private devices, hidden CUDA and one thread
per math library, `uv run ruff check src tests` passed. The focused
`uv run pytest -q -m "not gpu"` run on test_drawer_rl, test_reward_gradients,
test_kuka_mdp and test_wp5_integration passed 168 tests in 91.07 s.
The full `uv run pytest -q -m "not gpu"` run passed 502 tests in five
disjoint file groups (441, 28, 10, 8, 15), with 21 GPU tests deselected
and 31 warnings. `verify_suite.py` matched the union of node IDs to the
final collection. Each pytest session asserted CUDA was uninitialized.
`graph_check.py` compared 64 endpoints with fullgraph eager compilation.
Reward, done and both gradients had maximum absolute difference zero.
`git diff --check` passed and the vendored core diff was empty.

## 2026-12-14 02:15 JST · Cup stack v1 descent and acquisition (CPU)

Diagnosed cup_stack_planB_v1 iteration 6000 from 0b3167d in private
bwrap device namespaces. Temporary probes used the first 16 held-out
rows per start, FP64 impedance and native success. With stock Warp CPU,
`real.py actor warp` held the small cup for all 2,560 over_middle
transitions without finishing. The expert (`exp.py warp 800 6,3` and
`exp.py warp 800 5,2`) completed 64/64. Over_middle to release_small
took 19–23 steps plus 25 to success. Just 16 downward closed commands
before resuming the same policy (`real.py relay16 warp`) gave 16/16
native successes at steps 41–51. No extra reset class or bank rebuild.

Only the cup imagination reward and geometry changed. Keep the active
pick when the hand is at the small cup and the nested pair rocks within
the taper. Require the regular settled handoff elsewhere. The first
prototype switched too early on free fall. Keep the opening bands but
stop optimizing pad overlap through the held gate. Count the remaining
descent through a continuous waypoint, split height gradients between
cup and TCP and include rim tilt. Give a bounded command signal toward
the waypoint before the endpoint appears in the rollout. Reserve
0.15/s of reach for aligned closing through first contact. Use the
3 mm radial play while unloading and give seating credit after letting
go. Match native rest limits for the imagined success streak.

On fixed Warp trajectories, `audit.py` found downward cup gradients on
57/256 small and 47/256 middle expert steps, now 256/256 each.
`exp_commands.py` found close preference on 13/64 first contacts, now
64/64. Placement losses in the first five opening steps fell from
105/480 to zero. `exp_validate.py warp rel abs` gave 640/640 candidate
recall and zero extras on each backend and command variant. The Warp
grasp proxy still had 108 extra positives around pad contact changes.
Across all eight actor and intervention groups in `contact.py`,
candidate extras fell from 95 to 0/58,212. The existing 1 mm clearance
still rejected 21/2,756 native positives. `clearance.py` bounded 16 of
those gaps below 1 mm. Kept the conservative release rule.

Frozen 16-step WM replay (`wm.py`, `windows.py`) gave an expert minus
actor over_middle reward gap of −0.05642 to +0.12143 and objective
gap of −0.14123 to +0.03662. All eight shifted window means beat
holding still on rewards, seven on the bootstrapped objective. The old
critic still preferred the already descending actor at over_large.
Opening and passive-cup prediction errors remain. No retraining or
new autonomous success estimate.

The new and strengthened tests failed six cases against the baseline.
`uv run pytest -q -m "not gpu" tests/test_cup_stack_rl.py` passed 13 in
1,848.99 s including 32/32 holds across eight classes, contact rejection,
runner restore and export. `physical.py` verified the static held, placed,
round and candidate labels on all 34,048 saved snapshots. All seven
adjacent score ranges separated in each bank. `fullgraph.py` matched
rewards, terminals and action and endpoint gradients exactly on 64 rows
with the eager full-graph backend.

`uv run ruff check src tests` passed. Six disjoint file batches of
`uv run pytest -q -m "not gpu"` passed 507/507 with 21 GPU tests
deselected. Matched node IDs to final collection with no omissions
or duplicates. Every batch exited zero and asserted CUDA uninitialized.
SHA-256 matched for the checkpoint, evaluation and both input banks.

## 2026-12-14 03:18 JST · WP6 shape_sorter v1 at iteration 2501 (CPU)

From `0b3167d`, replayed frozen checkpoints 2000 and 2501 in a read-only
bwrap namespace with a private /dev, hidden CUDA and one thread per math
library. The external probes used `uv run python` with CUDA exit assertions.
`real.py` used the first 16 held-out rows per class and 16 fresh home
layouts. In 160 steps at 2501 both native MuJoCo and stock Warp CPU
with FP64 impedance control gave 14/16 wins from inserted_3, 1/16 from
carry_3 and none from the other starts. Both failed on the same two
squares after the hand lifted them during opening. At carry_3 the actor
lowered the block but mean horizontal error grew from 5.83 to 32.66 mm
in 16 steps on MuJoCo. A 16-step expert prefix followed by the actor won
0/16, followed by zero pose increments and opening it won 16/16 on both
backends. The first three starts issued no close in 7580 valid actions.

In `exp.py` the absolute expert won 160/160. All 144 intervals to the
next class exceeded the 16-step model horizon. From carry_3 it took
35–42 steps to inserted_3 and 55–73 to win. Closing after alignment
needed only 12–14 steps to reach both pads. All four rounds admitted
a stable release after 16 expert insertion steps. Kept all nine classes,
both banks, the native task and the training settings unchanged.

In imagination, split empty-hand reach between approach and aligned
closing through first contact. Count the descent remaining below the
moving waypoint and use a half-height angular lever arm to approximate
rim error. Keep partial guidance near the lifted grasp at a loaded
opening when the model loses a pad. Reward opening at the aligned low
hover and penalize moving the loaded hand during release. An intermediate
opening hinge lost its gradient on 15/16 saturated wrong commands at
handover. Using the closed-command hinge restored all 16. Expose the
worst per-condition margins across the four blocks without changing the
candidate. Recursively freeze nested endpoint constants in simulation.
The nested-list regression raised TypeError on the baseline. Equivalent
lists and tuples now return the same tensor.

`static.py` changed aligned close preference from 0/4256 to 4256/4256
at pre_grasp_0. `slope.py` eliminated increasing reward for worsening
lateral, tilt and yaw errors (143/629/629 to 0/0/0 in 2100 intervals per
axis). `audit.py` and `paired.py` found 176/176 strict increases for the
12 states and 240/240 for all 16 on both expert interfaces. Relative
hover and release values were 7.87556 and 9.59950 at gamma 0.99.
Absolute expert recall stayed 166/170 with 10/17718 extra positives
and no contact extras in 9901 frames. The actor stayed at 161/171 and
18/23443. In `accuracy.py`, 615/1024 strict predicted grips in early
insertion retained their exact labels, with guidance on 1009/1024.

`study.py`, `terms.py` and `compare.py` paired 2240 windows including
1312 model rollouts. After 16 expert steps the mean 16-step objective
for stationary opening minus actor changed from -0.015082 to +0.261497.
At pre_grasp_0 close minus open reward changed from -0.003897 to
+0.019132, but the old discounted bootstrap gap was -0.237839.
In `feedback.py` the FP32 handover grip derivative became +0.000759
with future commands fixed. With old policy feedback it was -0.073767,
including -0.051212 from later off-target opening penalties. The model
still misses releases. No retraining or GPU capture was performed.

At 04:09 JST, `checks.py` results and `suite_review.py` receipts confirmed
`uv run ruff check src tests` passed and `uv run pytest -q -m "not gpu"`
passed 510/510 across seven disjoint groups with 21 GPU tests deselected
and 34 warnings. The 22 sorter tests took 5298.61 s and the 14 simulation
tests took 83.16 s. Reran the three early groups on the final code.
Node IDs matched collection exactly. Source hashes and both CUDA exit
checks matched in every batch. On 64 measured endpoints, eager and
fullgraph eager-backend reward, done, action and post-state derivatives
agreed with zero maximum absolute difference. `sha256sum -c` verified
both models and both banks. `git diff --check` passed. Only the two
sorter modules and the endpoint cache changed under src.

## 2026-12-14 04:32 JST · Drawer v6 approach and grasp handoff (CPU)

Inspected `drawer_planB_v6` at iteration 4000 on base `c99c056`. Temporary
probes and tests ran in bwrap with a private /dev, CUDA hidden and one
thread per math library. `stock.py actor` replayed 16 held-out rows each
from pre_grasp, approach and full_task on Warp CPU. In 320 steps per row
the actor never closed (0/15,360 commands). Mean pre_grasp distance grew
from 1.32 to 51.50 mm in 16 steps. `stock.py force` held position and
closed for 16 steps, then returned control. All 16 episodes succeeded,
as did 16/16 in `stock.py expert`. Grip-only intervention confirmed 2/16.

`xray.py before` and `after` replayed the frozen 16-step BF16 objective
and its action derivatives, with a separate FP32 sum check. Native
bilateral contact started at step 12 and confirmation at 17. The WM
predicted both one step early. Its terminal V was 4.083 for fixed closure
and 0.375 for the actor. The 557-column critic audit found zero action
gradient through the two discrete grasp witnesses. The discounted value
contributed +0.000979 to the actor's initial vertical derivative of
+0.001102. The gripper derivative already favored closing at −0.002285.

Score clipped translation toward a fixed pre-step waypoint before contact,
charge aligned opening, and gate unconfirmed lift credit by bilateral
grasp. An initial pressure regression led to disabling the translation
term above 60% peak spring load. Under geometric approach guidance from
home, choosing the nearest equivalent wrist pose led to 9/16 openings
at handoff. Keeping the expert wrist branch gave 0/16 and 16/16 lifts.
With only yaw commands reversed in WM replay, the count preferring the
expert direction by reward rose from 5/16 to 11/16. Use that orientation
for Drawer reach. The final pre_grasp vertical and gripper derivatives
were −0.006678 and −0.007705. Real control and native milestones are
unchanged.

Append `closing_on_table` ten steps past pick_descend. In `transfer.py`,
four more fixed close commands from step 8 and step 10 yielded 5/16 and
16/16 confirmations after handoff. `hold.py` passed all 160 half-second
holds on seeds 0–15. `uv run clab resets collect --task drawer --device
cpu --seed-start 16 --num-envs 4 --per-category 4 --out "$D/validated_k10.pt"`
passed another 40/40. Use a fresh ten-class training bank and include
these starts in WM training. At the restored step-10 start the old WM
predicted 5/16 lost grasps by step 16 versus 0/16 in `beyond.py`.

`stages/recheck` found 33,790/33,790 positive adjacent differences
on the two existing banks with live starts. The new bank passed 144/144
internal comparisons. Including live starts gave 159/160 in both versions
because seed 0 incurred a larger workspace cost at approach. Kept the
safety cost. `physical.py` found identical candidates on 27,788 transitions
and zero reward change on 10,018 transitions after confirmation or lift.
Dynamic candidate recall was 374/377 with 21/27,411 false positives.
Clearance excluded three native positives. The existing speed tolerances
explained all 21 extras. No production collection, training or autonomous
success estimate for a new policy.

Four focused regressions failed before their corresponding changes.
`uv run ruff check src tests` passed. `uv run pytest -q -m "not gpu"
tests/test_drawer_rl.py` passed 33/33. Five disjoint batches of
`uv run pytest -q -m "not gpu"` passed 511/511 with 31 warnings and
21 GPU exclusions. `verify_suite.py` matched the final node IDs exactly.
All five batches asserted CUDA uninitialized. `graph_check.py` matched
eager and full-graph CPU rewards, terminal flags and both gradients on
64 endpoints. SHA-256 matched for the checkpoint and both input banks.

## 2026-12-14 · WP6 Color Sort, approach through release (CPU)

Investigated `color_sort_planB_v1` at `c533132`. The archived iteration
6,000 evaluation had 197/900 successes, all from over_tray_2 (97/100)
and lowered_2 (100/100). The JSON contains no per-episode IDs. Verified
all eight archived files and both banks with SHA-256.

In a private device namespace with CUDA hidden, `real.py` replayed the
first 16 starts per category for 160 steps with the FP64 controller.
T6 reached a median minimum TCP-to-grasp distance of 163.6 mm and
never touched a cube. At T2 the policy closed on 0/365 aligned frames.
Holding pose and closing for 16 steps established two-pad contact at
step 12 in all 16 trials. The policy immediately reopened on return.
With `exp.py`, handing off at lift versus hover gave 0/48 versus 48/48
native placements across the three rounds. Extended Warp CPU runs
gave 98/100 from T7, including one success at step 345, and 100/100
from T8. The three CPU failures at step 160 cannot be individually
matched to the archived aggregate.

Changed only Color Sort imagination. Include the remaining descent in
approach and carry distance, reward aligned closure through first contact
and guide low grasps upward before transport. Keep orientation during
carry and damp motion at release. Preserve partial guidance near a
loaded grasp when predicted pads drift. Count geometric release for
dense progress independently of settling speed and support. The strict
candidate and native success criteria remain unchanged.

`geometry_probe.py` reduced outward gradients from 2,591/3,600 to 0
in each grid. In `bank_score.py`, the fixed-endpoint preference for
closing moved from 0/4,256 to 4,256/4,256 at pre_grasp_0. Warp expert
replay in `exswitch.py` found 8/32 drops on target changes before
the fix and 0/32 afterwards. `stages.py` measured 144/144 increasing
adjacent rewards for the ten states, with maximum stationary value
9.4495, on each backend. Fixed-action WM availability of a transport
signal on true two-pad frames rose from 2,382 to 3,561 of 4,715.
The 57/4,065 false positives were unchanged. The frozen WM still
underpredicts lift and the critic depends strongly on reset damping.

Keep the eight reset categories. Direct T4 and T6 starts cannot reach
the next grasp within 16 steps, but reset starts are only one source
of replay and a pre-grasp handoff alone did not restore carrying.
`hold.py` checked the first 16 rows per class, 128/128 held-out and
127/128 train passed 0.5 s. In both versions `hold_detail.py` reproduced
one transient native failure on train T6 row 14. Red angular speed
reached 0.1633 rad/s on step one against a 0.1 limit. No bank edits,
production collection, training or success estimate for a new policy.

With identical ten-action proposals and privileged object geometry,
`greedy.py` selected by immediate reward on frozen endpoints and
executed the choice on CPU. At 750 steps the old and new scores
produced 0/64 and 63/64 successes, respectively, with one stop under
the new score. This isolates shaping under a geometric controller.
`stepscore.py` and `scoresummary.py` compared 450,276 active transitions
including repeated prefixes. Candidates and terminal flags matched
exactly (8,062/8,105 native positives, 1,139/442,171 false positives,
0/121,829 false positives during contact). `fullgraph.py` matched eager
and full-graph CPU rewards, done flags and action and state gradients
exactly on 64 endpoints. All seven new regression cases failed against
the baseline and passed under the new reward.

At 06:18 JST, `uv run ruff check src tests` passed and
`uv run pytest -m "not gpu" tests/test_color_sort_rl.py` passed 17/17.
Seven disjoint batches of `uv run pytest -m "not gpu"` passed 526/526
with 31 warnings and 21 GPU exclusions. `suite_verify.py --revision 2`
matched the final collection exactly. Four independent task batches
started early and matched all 550 unaffected source and test hashes.
The other batches matched all 555 hashes. Each batch exited with CUDA
uninitialized. `git diff --check` passed.

## 2026-12-14 08:06 JST · Cup stack v2 reset coverage and contact dynamics (CPU)

Investigated cup_stack_planB_v2 from d7e1c8a. Compared SHA-256 for the
four checkpoints, parameters, event file and interruption record against
the source. All diagnostics used private bwrap device trees and one
thread per CPU math library. No production bank or training run changed.

`critic_logs.py` recovered 18/83 T6 wins at 1350 and 0/93 at 3500.
Exploration was active. The 1350 weights were unavailable. In
`real.py 3501 6,5,2` the small cup stayed pinched in 16/16 T6 worlds
at step 160. Handing control back after 16 closed downward commands
(`real.py 3501 6:16 relay`) gave 15/16 native successes. In the old
16-step objective, `probe.py` measured a first-step grip gradient toward
closing on 16/16 T5 and 13/16 T2 rows at the initial physical states.
The policy nevertheless opened. At T6 step 144 the terminal value
contributed +0.01499 to the mean +0.01616 z gradient for the first action
in the next window. Actor feedback was retained in these local WM
derivatives at real states.

`bridge_capture.py 0 16` measured 117–184 and 105–196 steps from pre-grasp
to hover. Each descent took 18–21. Append eight starts in the cup reset
table, sampling in-flight and second-approach variants by seed parity.
At the old T8 instant, seeds 9 and 12 were still falling (14/16 accepted).
Move T8 one step later, preserving all eight indices. Recollect both
banks to new paths. The new curriculum has 16 bank categories plus home.

In the cup MDP, constrain predicted strokes through the wall and small
drift at the pinched strip. Retain rotation, twist and eccentric slip.
An early rigid projection changed three real transitions in a swinging
grasp, motivating the separate centred-grip condition. Score progress
of both the relative command and measured TCP under moderate load.
Blend into lateral carry before the lift servo settles, centre before
descending and protect acquisition and release from unwanted motion.
Three closing steps in seeds 9 and 13 lost their command slope during
a brief wrist oscillation. Continue a loaded closing stroke within the
nominal grasp tolerance while preserving the tighter start criterion.
`bridge_directions.py final` measured 8,909/8,909 positive local action
projections in 17 groups and 160/160 native candidate recall with 0/9,319
false positives. This isolates the direct shaping term.

## 2026-12-14 09:37 JST · Cup stack CPU validation

The first slip limit also changed 49 real T3 transitions at the large rim.
Keep rim impacts and rebounds free. A T0 single-pad graze looked like a
pinch at 0.264 mm overlap. Require more than 1 mm for off-centre pinches.
Added regression cases for both cups, including release, closure during
wrist oscillation, one-sided contact, slide, lift and lateral alignment.

`bridge_landing.py` and `bridge_reconcile.py` checked seeds 0–15 and
1,000,000–1,000,015. T8 improved from 29/32 at step 15 to 32/32 at step 16.
All 512 starts across 16 categories passed the initial and 0.5 s checks
without replacements. `real_digest` found 800/800 native positives and
0/48,465 false positives on the main traces. Held misses fell from 1,110
to 2, with 129 false positives on both versions. `critic_compare` found
no real increment reconstruction error above 1e-6 in 49,265 transitions.
Mean normalized 16-step WM error fell from 3.2301 to 1.5118 on 1,168
windows, mostly on expert trajectories.

`anchor_precision.py` confirmed the mean gradient signs in 28/28 groups
with FP32. At T6 step 144 the mean z derivative changed from +0.01590
to -0.02582. `over_score.py` found the frozen WM preferred the expert
prefix to the actor in 56/256 T6 rows before and 155/256 after. The old
policy still opposes descent at some starts. A privileged greedy probe
using current geometry completed 16/16 home episodes on Warp CPU.
Production recollection and retraining remain untested.

`uv run ruff check src tests` passed. Six file groups of
`uv run pytest -q -m "not gpu"` passed 532 unique tests, including all
19 cup cases, with 34 warnings. The union matched the 532 selected by
collection out of 553. The three early independent groups matched all
552 unaffected source and test hashes. Rechecked all 555 final hashes,
both original banks and ten downloaded inputs. Each batch asserted
CUDA was uninitialized. `git diff --check` passed.

## 2026-12-14 · WP6 Color Sort, repeated grasp and transport (CPU)

At 12:57 JST, investigated color_sort_planB_v2 from 8ed1662 using frozen
iterations 2000 and 3501. Ran all Python and uv commands in a private
bwrap device namespace with CUDA and NVML hidden. Checked all ten local
input hashes with `sha256sum -c inputs.sha`.

On Warp CPU, `forks.py 3501 2000` replayed the first 16 starts per
category for 160 steps with FP64 impedance. T7/T8 improved from 1/16
and 8/16 to 13/16 and 14/16. At 3501 the five empty-hand starts issued
no close command in 80 episodes. T3 and T5 each placed the held cube
in 13/16 but never pinched the next one. In `relay.py`, T6 handoffs
at pre-grasp, lift start and lift completion gave 0/16 each. Handoff
over the tray gave 14/16. T2 lost all 16 forced grasps seven steps
after handoff.

Median held-out intervals across T2–3, T4–5 and T6–7 were 107.5, 200
and 208 steps. Appended ten categories, preserving the old eight.
Recollect both splits separately for 18 bank categories plus live home.
Use the original held-out file for historical comparisons. On 16 varied
expert episodes, all 48 first bilateral contacts occurred at close
step 12. Sample grasped at step 16 and alternate lift completion with
mid-carry by seed parity. Of 288 new intervals, 192 still exceed 16 steps.

The first 4-world collection passed 71/72. At pre_grasp_1 a seated
cube briefly reached 0.010638 m/s on restore. For the two new later
pre-grasps require matching support, geometry, clearance and drift at
every tick, with native rest at restore and through the last five ticks.
Keep the old categories unchanged. At 12:44 JST a fresh
`uv run clab resets collect --task color_sort --num-envs 4 --per-category 4 --seed-start 0 --device cpu --out "$D/bridge_verified.pt"`
passed 72/72 on the same seeds with no stops, penetration failures,
condition failures or replacement rows.

In imagination, guide aligned closure, lift, transport, descent and
withdrawal. Bound small predicted slip and spontaneous motion of remote
resting cubes. Preserve externally displaced poses, which the first
projection incorrectly erased in test_history_and_integration. After
restricting the projection to local motion, maximum reconstruction
error there fell from 1.965 to 4.18e-7 or less. Require both pad
contacts and use tighter follower geometry and native speed thresholds.
On 81,714 captured endpoints, `contact_main.py` counted 921 native
positives. False positives fell from 198 to zero with no misses.
The projection changed no measured plant target by more than 1e-6.

`bptt.py result one` and `quantify.py result extra` compared 16-step
returns with frozen 3501 networks and policy feedback. Across T0 and
T2–T6, mean expert minus actor objective became positive in six of six
groups on both measured and predicted paths. Individual WM preferences
rose from 23/96 to 74/96. Aligned WM grip misses fell from 383/1104 to
6/1104. The terminal critic still reversed some gradients, including
gripper credit on the T2 expert path. On the extra T6 carry window,
median expert endpoint position error increased from 9.7 to 21.0 mm.
A privileged one-step geometry controller completed 16/16 home episodes.
`servo_check.py servo` reproduced all 8,034 choices with the final score.
No production bank replacement, retraining or GPU evaluation.

At 13:42 JST, `uv run ruff check src tests` and `git diff --check` passed.
Seven disjoint CPU batches of `uv run pytest -m "not gpu"` passed
550/550, including 28 Color Sort tests. `suite_verify.py --revision 2`
matched every selected node to collection (571 total, 21 GPU exclusions,
34 warnings). Verified the four early task groups against unaffected
source hashes and the final batches against all 555 tracked source and
test files. Each batch asserted that CUDA was uninitialized.

## 2026-12-15 · WP6 Color Sort, later descents and rim contact (CPU)

At 09:18 JST, checked the Plan B v3 iteration 6000 replay and scoring
receipts against 6b70cef. Used a private bwrap device tree, masked
driver libraries, one thread per process and Warp CPU with FP64
impedance. Diagnostic script names below refer to the external report
bundle. No change to native rewards, success, hard stops or export.

- `real_fork.py 6,10 13,16 5,4,2 0,18` ran 16 worlds per start for
  200 steps. T6/T10/T13/T16 completed 0/2/4/6 episodes respectively.
  All 16 T6 starts left the previous tray. An expert prefix to about
  60 mm above the next grasp still gave 0/16. Another 16 expert steps
  gave 3/16. Initial expert closure on T10 gave 5/16. In T5 and T18,
  15/16 and 14/16 kept two cubes sorted for half a second.
- `stoprun.py 900 0:20 20:40 40:60 60:80 80:100` found 33 successes,
  57 timeouts and 10 A6 spring displacement violations at the rim
  (nine negative, one positive). The archive reports 34 successes and
  nine infeasible stops without episode IDs. Individual matches are
  unknown.
- Appended approach_1 and approach_2 after the original 18 starts.
  Select a measured open pose 50–80 mm from the grasp and retry
  adjacent poses on the same descent under unchanged hold criteria.
  Fixed offsets of seven and eight steps each passed only 28/32.
  `bridge_select/bridge_collect.py 0 4 8 12` passed 32/32 new outer
  holds after 29/32 first choices. Five original starts failed.
  `bridge_select/bridge_verify.py` passed all 315 admitted rows in
  fresh environments. Median T6 to pre_grasp_2 was 69 steps in the
  held-out bank. Both new starts have a median 12 steps to pre-grasp.
- Preserve eccentric pad overlap and shallow slip in imagination.
  Penalize drift and residual motion while loading, premature descent
  or opening in transit, lifting a narrow pinch at the rim and closing
  again during retreat. These are training signals only.
- `bptt.py rimfix one`, `scoring.py rimfix` and `audit.py rimfix` used
  frozen networks. In all seven groups, mean 16-step expert preference
  increased on rescored physical endpoints and WM rollouts. Mean
  gradient alignment and cosine improved in each group, with 41/49
  component means improving. Positive WM preferences rose from 61 to
  95 of 112. Premature opening still had reverse gradients in 2/10
  probes. Of 46,949 physical endpoints, the success proxy matched all
  220 positives with zero false positives. No production bank was
  replaced and no retraining or post-training evaluation was run.

At 10:20 JST, `uv run ruff check src tests` and `git diff --check`
passed. Seven disjoint `uv run pytest -m "not gpu"` batches passed
580/580, including 37 Color Sort tests and 80/80 fixture holds.
`suite_verify.py --revision 5` matched every selected node to final
collection (601 total, 21 GPU exclusions, 31 warnings) and checked
the relevant file hashes, exit codes and CUDA uninitialized assertions.
Four expert traces matched all 40 native positives without extras
and had strictly increasing stationary values at all ten stages.
`newstarts.py` found that the expert reached within 8 mm on all 32
new starts in 16 steps, the frozen actor on none. `upward.py` avoided
two positive-limit stops by repeated local opening interventions, with
no successes in those windows.

## 2026-12-15 · WP6 Sweep, grasp, push and transfer (CPU)

At 15:47 JST the isolated CPU runs against dc87e94 had verified the
26-category collector and the frozen iteration 6000 objective. Keep the
seven and eighteen original category IDs for evaluation. Recollect into
a new bank for training. In the first 100 held-out rows, 32 T5 and 19 T6
starts already had all three cubes inside. T14 used the second crossing
even when two cubes crossed on the first pass (28 first-pass starts).
The median positive T3 to T15, T4 to T16 and T5 to T6 gaps were 109,
129 and 99.5 control ticks respectively.

Anchor approach-to-entry samples to their own unfinished pass and record
the lift, transfer and lowering windows. Two-pass solves share a transfer.
In an initial 18-world production run, 17 experts solved and 441/442 holds
passed. A cube penetrated the table by 2.080 mm on the fifth hold tick
from the nominal last push. The sweep-only collector now pretests that
pose and checks earlier unfinished frames on the same pass for isolated
penetration failures. One tick earlier measured 1.676 mm. The 2 mm limit
and the independent final hold are unchanged.

Five four-world CPU runs of `collect.collect` on seeds 0 through 19 gave
19 complete sets, 494/494 half-second holds and zero stops, excess
penetrations or failed conditions. Seed 12 timed out after the native
planner skipped the remaining pushes. All 475 nonterminal starts stayed
unfinished throughout the holds. The largest gap was still 78 ticks.

In imagination, separate bilateral contact from tendon preload, limit
free closing lag and resolve one-sided handle compression. Unload the
brush before changing targets, protect seated cubes and penalize lateral,
fast or lifted pushes. Couple normal speed to the corrected displacement,
preserve isolated resting cubes and remove repeated amplification of the
success-count surrogate. Native predicates, rewards and export are intact.

Across 160 matched 16-tick pairs, the mean expert minus actor return
including the frozen critic rose from 0.0616 to 0.4894 on physical traces
and from 0.0068 to 0.3798 in imagination. T4 still had a negative mean
local gradient projection. The 6,144 paired physical frames had exact
hold and success-candidate agreement. Another 43,008 perturbed frames
had two false holds and one missed hold near microscopic contact.
One imagined T9 termination was still early. Privileged gradient control
solved 45/45 on both versions and 16/16 extended home starts on the new
version. This diagnostic used the held-out bank. No policy was retrained.

`uv run ruff check src tests`, `git diff --check` and eight disjoint
`uv run pytest -m "not gpu"` batches passed. All 595 selected node IDs
matched the passing set exactly, including 29 sweep tests. CUDA remained
uninitialized in each isolated batch. Compatibility checks on 64 old-bank
starts matched the first two physical ticks exactly.

At 16:03 JST, the 320-tick actor windows covered 67,619 active steps
from 15 groups of 16 unfinished starts. Zero hard stops. The revised
contact proxy recovered all 62,696 bilateral ticks without extras,
and all 572 candidate ticks and 37 ten-tick events matched. T14 pushed
the current cube inside in 15/16 yet solved only 2/16. On matched actor
failures, a reconstructed expert handing back at the next low stance
rescued 12/14 T14 and 14/15 T5, versus 1/14 and 1/15 at mid-flight.
T0 lifted in 5/16, T2 in 15/16. Across T2, T17, T3 and T18 the actor
scored the first target in 27/64 handoffs at the first low stance.
All 37 misses lifted with a corner still outside.
