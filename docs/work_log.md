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
