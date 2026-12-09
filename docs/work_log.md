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
