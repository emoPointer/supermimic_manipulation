# KUKA port work log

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
