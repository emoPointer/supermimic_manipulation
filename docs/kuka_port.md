# SuperMimic on the KUKA cell: design and plan

Branch `kuka`. This document is the contract every contributor (human or agent) works from. It fixes the
decisions; work packages below say who builds what and how it is accepted. If code and this document disagree,
fix one of them in the same change.

## Goal

Train state-based SuperMimic policies (policy optimization through a learned differentiable world model, with
OmniReset-style reset categories) on CLab's simulated KUKA cell: LBR iiwa 7 R800 + Robotiq 2F-85, driven by CLab's
default **joint impedance controller (`imp`)**, on one local RTX 4090 (24 GB). The policies must be deployable
through CLab's evaluation (sim domain) and, later, on the real cell, so the simulator, controller, timing,
workspace guard and success predicates are CLab's, unchanged.

## What comes from where

| Part | Source | Rule |
| --- | --- | --- |
| Cell (`cell/`), controllers (`control/`), task building blocks (`env/task.py`, `env/placement.py`, `env/parts.py`, `env/make.py`), scripted expert (`expert.py`), the 15 task definitions (`tasks/<name>/task.py` + assets), per-episode dynamics machinery (`eval/dynamics.py`) | CLab-kuka, branch `kuka-benchmark`, commit `d3ebeeb` (`/home/emopointer/CLab-kuka`) | **Vendored, behaviour-identical.** Sim domain only. Edits limited to deletions of Gaussian/visual/camera code paths and the hooks listed under "Hooks in vendored code". Record the upstream commit in `src/clab/VENDORED.md`. |
| SuperMimic algorithm (`algorithms/supermimic`), PPO baseline (`algorithms/ppo`), `cuda_graphs.py`, `simulation.py`, logging | this repo, `main` | Ported; robot-agnostic parts kept, ARX-specific parts removed. |
| ARX5 robot, OSC controller package, ARX scenes, the five ARX task packages, ARX reset collectors | this repo, `main` | **Deleted on this branch** (they stay on `main`). |
| Gaussian domain (`render/`), visual randomization, cameras in training, HDF5 demonstration data (`data/`), evaluation protocols with images (`eval/run.py`, `eval/jitter.py`, `eval/policy.py`, ...), viewers (`viz/`), `tools/` | CLab-kuka | **Not vendored.** No gsplat, no texture library, no asset downloads. |
| RL layer: training env, observations, rewards, terminations, training-mode controller, reset banks, KUKA world-model adapter, per-task RL specs | new | Written here. |

Package layout on this branch (`src/clab/`):

```text
VENDORED.md            upstream commit and the list of local hooks
cell/ control/ env/ expert.py tasks/ eval/dynamics.py      vendored core (sim domain)
rl/
  env_cfg.py           make_train_env_cfg(task_name, ...): ManagerBasedRlEnvCfg for training/eval
  control.py           TrainImpAction: imp in training mode (per-world stops, graph-capturable)
  terms.py             shared observation / reward / termination terms
  randomization.py     training dynamics randomization (EVD2 machinery, wider ranges)
  resets.py            reset-bank format, ResetFromBank event
  collect.py           expert-snapshot reset-bank collector
  kinematics.py        differentiable float32 iiwa FK, TCP, 2F-85 pad geometry, guard margins, setpoint replica
  adapter.py           KUKA SuperMimic adapter base (state capture, fields, integration, obs rebuild)
  tasks/<name>/        per-task RL spec: rewards, reset categories, imagined reward/success (mdp), adapter
algorithms/supermimic algorithms/ppo cuda_graphs.py simulation.py logging/ cli/
```

## Fixed decisions

### Simulation and control (CLab's, unchanged)

- Physics 1 ms, controller (FRI host) cycle 5 ms, policy 20 Hz (decimation 50); implicitfast, elliptic cones.
- Controller `imp` (`cell.control.imp_action_cfg`, `imp_robot_cfg`), float64 internals, cabinet spring with
  measured lag, workspace guard, contact governor. Setpoint limits 0.10 m/s, 0.5 rad/s, 0.5 m/s^2, 2.5 rad/s^2.
- **Policy action: `input_mode="relative"`**, 7-d: TCP position delta and rotation-vector delta in base axes,
  clipped to [-1, 1] and scaled 0.02 m / 0.1 rad, re-anchored at the measured TCP every step; binary gripper
  (raw < 0 closes, >= 0 opens; tendon target moves 0.8 rad/s). Deployment to CLab's absolute-action evaluation is
  `target = measured TCP (+) scaled clipped delta`, exactly what the action term computes.
- Gripper physical range 0 (open) .. 0.8 rad (closed) driver angle.

### Training-mode controller (`rl/control.py`, `TrainImpAction`, a subclass; vendored files keep upstream behaviour by default)

1. **Safety stops: soft in training, hard in evaluation.** Upstream raises `ImpedanceStop` and halts the whole
   batch when any world's guard freezes, a braking bound is infeasible or contact is sustained 0.5 s. The action
   term has `stop_mode`:
   - `"log"` (training): no stop and no termination. The guard does not latch `frozen`, so its wall torques keep
     acting; the contact governor keeps bounding the spring torque; joint-limit braking stays. Every stop
     condition is recorded per world in a device flag `would_stop` (cleared at reset) and logged per reset category
     as `Train/would_stop_rate`. Only a world with non-finite IK velocity is terminated (zero its velocity; upstream
     `graph_flags` device-flag path). Reason: these soft mechanisms are the real controller's dynamics and stay;
     the hard stop as an episode end cuts exactly the near-table, near-object exploration a grasp needs, and
     SuperMimic learns from imagined costs, not from real terminations (`workspace`, `spring_load` below).
   - `"terminate"` (evaluation, and an optional final fine-tuning): a stop ends only that world, as a failure,
     with no exception and no host sync. Evaluation always uses it, so a reported success never contains a stop.
   Never `bool(tensor)` or `.item()` inside the step.
2. **Null-space posture = home** (`HOME_POSE_DEG`) for every episode, whatever the reset state. On the real robot a
   RUN starts at home, so this is what a deployed policy sees. Upstream sets posture = joint angles at reset.
3. **Gripper state at reset** comes from the reset state: for a grasped start the tendon target and goal are
   "closed" (the measured driver angle), and the previous action's gripper entry is -1. Upstream resets the
   gripper target to open, which would drop a grasped object on the first substep.
4. **Graph-capturable.** The impedance SVD goes through `cuda_graphs.graph_break`; with no host syncs in
   `apply_actions`, the whole decimation loop is captured by `simulation.capture_substeps` (`--cuda-graph-mode
   substeps`). The cabinet damping's CPU `mj_fullM` loop at reset stays (reset is outside the graph); optimize only
   if profiling shows it matters.

### Episode, success, reset categories

- Native success = the task's own `task.success(env)` (CLab predicate, includes "released" and "at rest"), called
  exactly once per completed policy step, held for 10 consecutive steps (0.5 s) -> `success` termination, reward
  +10. Drawer's predicate is stateful: never call it twice per step.
- Episode length = `task.horizon_s`. Time-out is truncation (bootstrapped).
- Reset categories are sampled uniformly per episode. **Category 0 = the real task**: robot at home, gripper open,
  layout from the task's own `randomize` (sampled live, not from a bank). Categories >= 1 come from a reset bank
  built from scripted-expert snapshots (below).

### Reset banks (the "data collection" step)

- Collector (`clab resets collect --task T`): run CLab's scripted expert (`task.expert(env)`, absolute imp
  actions, `Expert.vary(1.0, seeds)` for diversity) on seeded layouts; on entering each listed phase, snapshot
  every world that reached it: full `qpos`/`qvel` of the scene, fixture mocap poses, gripper tendon target and
  goal, the expert phase name, the episode seed. Only episodes the expert completes successfully contribute
  (their intermediate states are on a successful path).
- Restore = write the snapshot, zero all velocities, reset the controller at the measured joints (setpoint = TCP),
  gripper target/goal from the snapshot. **Validation** after restore: hold for 0.5 s with zero relative action and
  the snapshot's gripper command; keep the state only if it does not trip any stop, the object stays in its
  category's condition (grasped categories: still grasped and not dropped), and nothing penetrates.
- Bank file: `torch.save` dict `{task, categories: [names], states: {name: {field: tensor}}, meta: {upstream
  commit, seeds, controller preset, physics/policy dt}}`. Training refuses a bank whose dt or controller name
  differ (one check, not a contract system).
- Sizes: 4,000 states per category for training, 256 for the held-out bank (different seed range).

Cup stack keeps the eight previous indices and appends eight more. T8 (`small_released`)
is now sampled 16 commands after lowering. At 15, the small cup can still be falling
when the validator checks the initial state. Recollect **both** splits
at fresh paths for the 16-category curriculum. The live home start is a separate 17th choice.
An old bank can replay its own starts but has no examples of the added phases. Keep it for
paired comparisons on T0–T8. Use the full new split for coverage of T9–T16.

| Index | Cup stack reset | Expert instant |
| --- | --- | --- |
| 9, 10 | `grasped_middle`, `grasped_small` | 14 close commands after the corresponding pre-grasp, still on the table |
| 11, 12 | `lowering_small`, `lowering_middle` | Midpoint between hover and release, still pinching |
| 13 | `release_middle` | End of lowering, before the first open command |
| 14, 15 | `lifted_middle`, `lifted_small` | End of lift on even seeds, mid-carry on odd seeds |
| 16 | `approach_small` | End of approach on even seeds, mid-descent on odd seeds |

Both descents now have a reset within one 16-step horizon of each end. The on-table
starts put first lift within reach. Long translation phases still require local guidance.
Alternation covers two points along a continuous motion with one sampling weight.

### World model (KUKA adapter)

The imp controller has memory (setpoint ramp, IK integrator, cabinet lag), unlike the ARX OSC. The rollout state
therefore includes the controller state, split by whether it depends on the plant:

| Part | Fields | How it advances |
| --- | --- | --- |
| Plant (predicted) | arm `q`, `dq` (7+7); every gripper hinge joint `q`, `dq` (Menagerie 2F-85: 8+8); object position (3), rotation (6, first two matrix columns; increment as world rotation vector), linear/angular velocity (6); task joints (drawer slide, door/knob hinge) `q`, `dq` | world model, normalized increments |
| Controller, plant-coupled (predicted) | `q_des`, `qdot_des`, `command_velocity` (7 each) | world model (the contact governor clamps them against measured `q`) |
| Controller, kinematic (analytic) | setpoint position (3), rotation (6), velocity (6); gripper tendon target (1) | **exact torch replica** of `ImpedanceController.step_pre`'s setpoint `approach` over the 10 host cycles, from the target = FK(measured q) (+) scaled clipped action, clamped into the workspace; gripper target ramp 0.04 rad per policy step toward the commanded end |
| Bookkeeping (analytic) | previous raw action (7), clock (1), success counter (1), task process fields | rules |
| Context (constant per episode) | fixture/target pose; randomized masses, inertias, CoM offsets, friction of collision geoms that touch the task (pads, fingers, object, target, table), arm joint damping/armature/frictionloss, gripper actuator gain, payload; the cabinet damping `D` (7, fixed at reset) | read at reset |

- World-model input: plant + controller state, context, and the step's command: the analytic setpoint increment
  (position 3, rotation vector 3), the new setpoint velocity (6), the new gripper target (1), and the scaled clipped
  raw delta (6) with the binary gripper command (1; sigmoid straight-through backward). Output: normalized
  increments of the predicted fields.
- Networks, losses, schedule: as on `main` (MLP 5 x 2048 world model, 8-step open-loop windows, 16-step
  imagination, TD(lambda) critic, BF16 autocast, 1,000 world-model-only iterations).
- **Optimizer: Muon** (maintainer decision) for world model, actor and critic, with `torch.optim.Muon` (torch
  2.9.1): Muon on the 2D weight matrices of every linear layer except each network's output layer; AdamW (main's
  betas: world model and critic (0.9, 0.999), actor (0.9, 0.95)) on output layers, biases and LayerNorm.
  `adjust_lr_fn="match_rms_adamw"` so `main`'s learning rate (2e-4) and cosine schedule carry over unchanged to both
  groups; `weight_decay=0` in both (torch's Muon defaults to 0.1, `main`'s Adam had none); momentum 0.95, Nesterov,
  5 Newton-Schulz steps; gradient clipping (norm 1) before the step as on `main`. A world-model ensemble with
  stacked (K, out, in) weights gets Muon per member. `--optimizer adam` keeps `main`'s three Adams for comparison.
  Before the first training run, an offline check on a fixed replay of real transitions: Adam vs Muon, world-model
  8-step validation loss against updates and wall-clock; the optimizer step's cost goes into the performance
  gate's table.
- Differentiable kinematics in `rl/kinematics.py` (float32): iiwa FK from the controller's chain
  (`cell.control.control_links`, identical geometry to the plant; verify against MuJoCo body poses), TCP, 2F-85 pad
  boxes from the compiled model's gripper chain, guard margins (`WorkspaceGuard.update`'s margin math).
  Acceptance: actor observations rebuilt from captured real states match the env's to <= 1e-5; the setpoint
  replica matches the running controller to <= 1e-9 in float64 over random trajectories, including saturation.
  For packed float32 replay states, match the source controller's dtype in the replica.
  WP4a measured <= 1e-5 against both the float32 training controller and the float64
  evaluation controller. The learner sets `TRITON_DEFAULT_FP_FUSION=0` before compiling
  CUDA updates and stores those kernels under `clab-no-fma` in the Inductor cache.

### Observations

- **Actor** uses five frames of 51 values (255 total) for the easy suite and square.
  Mug hang adds the handle-to-target displacement in tree axes to each frame (5 × 54 = 270).
  Drawer adds slide position and velocity to each physical frame and appends the 13 current
  process features once (5 × 53 + 13 = 278). Pass those 13 values as `extra` to
  `DeployedKukaPolicy.act(frame, tcp_pos, tcp_quat_wxyz, extra)` on every drawer step.
  Drawer clips previous actions in actor and critic inputs to ±1 per pose axis and ±3 for the
  gripper, keeping raw commands in rollout state for delayed control and action costs.
  The 51 shared values are the object pose in the target frame (9), previous action (7),
  arm joint positions (7), gripper driver angle (1), TCP pose
  in the base frame (9), object pose in the TCP frame (9), and target pose in the TCP frame (9).
  Articulated tasks use the corresponding moving key and goal frames. Each pose stores its
  position in metres followed by the first and second columns of its rotation matrix, in
  that order. The six rotation entries vary continuously through half turns. Real and
  imagined actor observations use the same packing function. Training adds small observation
  noise. Evaluation uses clean observations.
- **Critic** combines rollout state, context and actor observation. The world model predicts
  shortest-turn rotation-vector increments.
  For Drawer alone, the critic encodes the six-step release witness by interpolating
  from release to push and from zero to the current slide reference. Its old standalone
  fraction slot stays zero. This avoids a rare input exceeding 60 standard deviations
  while keeping the actor observation and checkpoint dimensions unchanged.
  For tee_place, the critic uses a minimum standard deviation of one step for the
  consecutive success count. Rare partial holds otherwise amplify the release signal.
  Replay stores the raw count and the ten-step threshold stays unchanged.
  Drawer and tee_place limit finite bootstrap values to ±12 for both the actor and TD(λ) targets.
  This engineering limit allows the +10 event and the dense credit in a 16-step window.
  The critic still fits raw predictions and step costs retain their full magnitude.

### Rewards (native; imagination recomputes the same terms analytically from imagined states)

Shared terms, weights per second (scaled by `policy_dt = 0.05 s`, matching `main`; `success` pays a one-time +10 event):

| Term | Definition | Weight |
| --- | --- | --- |
| `action_l2` | squared raw action | -1e-4 |
| `action_rate` | squared change of raw action | -1e-3 |
| `joint_vel` | squared arm joint speed | -1e-2 |
| `reaching` | mean of `1 - tanh(d / 0.5)` (far) and `1 - tanh(d / 0.05)` (near), `d` = TCP-to-grasp-pose distance (position + 0.05 m/rad x the angle to the expert's grasp rotation, minimized over the object's symmetries); pays only an open hand or a grasp; stops paying once the object is placed | 0.2 |
| `transport` | mean of `1 - tanh(d / 0.5)` and `1 - tanh(d / 0.05)`, `d` = object-to-goal distance (the expert's goal), while grasped or placed | 0.2 |
| `success` | native success event (held 0.5 s) | +10 once |
| `workspace` | `sum(relu(1 - margin / 0.03)^2)` over the guard's TCP x/y/reach margins and the floor margins of links 2-7, flange and tool body. **Not** the fingertip floor or the TCP floor: fingers near the table are how objects are grasped, and the table stops them physically | -0.5 |
| `spring_load` | `sum_j (relu(load_j - 0.6) / 0.4)^2`, `load_j = |q_cmd - q| K / cap`: the contact governor's load; sustained load >= 1 is what stops the real robot | -0.5 |

No stop penalty and no stop termination in training (see "Safety stops"). `workspace` and `spring_load` are
differentiable in imagination (FK of predicted `q`; `q_cmd = q_des + lead * qdot_des` from predicted controller
state); they are how imagination sees the real robot's safety stops. Evaluation reports success (stops count as
failures) and the stop rate separately; if the stop rate exceeds 2 %, raise these two weights first, then add an
analytic stop predicate to imagination (hard forward, straight-through backward, -5 terminal).
Imagination-only shaping keeps what `main` learned the hard way (`git show main:docs/supermimic.md`, "Imagined
reward and success"); apply all of it from the start, not after the failure reappears:

1. Success surrogate: native geometry, hard forward, sigmoid straight-through backward, actor gradient scaled by
   0.02 (critic sees the full +10); the 0.5 s hold as an analytic counter. For box_in_bin all 12 moving gripper
   collision geoms must clear the box by more than 1 mm. Use the four pad boxes and all eight moving meshes.
   Test the mesh enclosures and the support of their true convex hulls along the box face normals. Estimate bin support by proximity (at most 1 mm) to the
   floor or a wall. The other tasks' contact proxies are listed in `docs/kuka_tasks.md`.
2. Imagined reaching pays quarter weight to an empty closed hand and full weight to an open hand or a hand
   aligned to close within 25 mm of the grasp pose. The readiness and holding weights are detached. A held
   object earns full reach credit until placement, when release shaping takes over. Drawer retains full
   grasp credit once the grasp is confirmed and adds panel approach credit after release.
3. Imagined grasp proxies use straight-through geometry and an upper opening gate. Box in bin also keeps its
   fitted lower opening gate. The other tasks reject empty closures below 2 mm, or 1 mm for mug hang. At and
   above the floor the lower opening gate contributes no gradient. The upper gate still supplies a release
   gradient. Banana's landing XY threshold uses the plate root, and transport uses the footprint-centred goal.
4. Except for Drawer, placement replaces grasp reaching and preserves transport credit.
   Pad opening adds up to 0.2/s.
5. Charge premature opening and continued closing on the **pre-action** state with a one-unit raw command
   hinge margin. Box in bin keeps both costs at 2/s. All other tasks charge 0.5/s for premature opening
   and 0.2/s for continued closing at the goal.
6. `action_bound_weight` (0.05 / s): squared cost of raw pose axes beyond +-1 (the relative-input clip) and of the raw
   gripper beyond +-3, where the clip has no derivative.

Banana, shelf place, knob turn, door open and mug hang pay 0.5/s for placement at the predicted endpoint.
Banana and shelf place allow a 15 mm landing gap with a 10 mm sigmoid width. Support still requires the
1 mm contact proxy. Mug hang requires branch engagement. Square pays 0.5/s for threading and 0.25/s for
an open command in the drop zone. Drawer pays 0.25/s while alive from seating in stage 1 through stages 2–3.
These credits keep a closed grasp rewarding across the boundary while the fingers take time to open.

Drawer counts the remaining descent in the distance via each raised waypoint, both
before grasp and during placement. This prevents a lateral error from bringing the
waypoint closer and earning more credit. Split empty-hand reach equally between
approach and closing. A close command earns the second half when the pod starts
between the pads and the TCP is within the same 25 mm used for readiness. Scale
that half by the near and far reach kernels on each pad's remaining travel, half
the excess opening above the loaded band. A smaller opening earns no further
credit once the band is reached. Score the close command through the first
predicted grasp so the following step's hold cost takes over without a gap.
Score the approach against the expert wrist orientation. Exchanging the jaws
by a half turn preserves the pinch but changes the posture for the handoff to carry.
An empty hand in stage 0 also pays 0.2/s for commanding open while aligned,
matching the cost of premature closing beyond 40 mm. Score the reduction in
distance to the pre-step waypoint requested by the clipped relative translation,
in units of the position scale, clamped to ±1 at 0.2/s. Once aligned, aim
directly at the grasp pose. This gives a retreat or overshoot an immediate
cost even before the arm responds. Disable this displacement term when the
pre-step peak spring load exceeds 60%. Before confirmation, multiply lift
progress by the predicted bilateral grasp. Keep all six contact samples for
confirmation and the 40 mm lift for entry into stage 1.
Stage 1 splits placement credit equally between
the pod and TCP. The TCP target retains up to 60 mm carry height as lateral error grows.
For a seated pod, the imagined grasp ends above the nominal 48.6 mm width. Keep the
extra 2 mm tilt allowance during carry. Charge opening while held
until the pod is inside, then charge closing through the first 40 mm of withdrawal
from the grasp pose. In stage 2 the TCP approaches a waypoint 110 mm above the housing
origin before descending outside the rim. Its target moves from 20 mm in front of the
panel during the push to 70 mm in stage 3 for retreat. Detach the slide in this moving
target so only close progress supplies a slide gradient during the push.
Above 60% peak spring load, charge continued translation towards the current setpoint
at 0.5/s times the squared positive projection of the clipped command onto the TCP
lag direction. Scale this linearly to full weight at 100% load. This uses the measured
pre-step load in replay or the corresponding imagined state.
The imagined final hold requires a positive gap between the hand and object or fixture boxes,
pod speeds at most 0.03 m/s and 0.5 rad/s, and slide speed at most 0.03 m/s.

Square uses lateral offset, two-sided tilt and `sin²(2 yaw)` in the peg frame to score alignment
(up to 0.2/s). As alignment rises from zero to one, the single transport target moves from 65 mm
above the peg centre to the seat at −20 mm. To tolerate world-model error at the seat, imagination
allows 8 mm each for lower axial overrun, height error and penetration, and 10° of two-sided tilt.
The upper peg end, support and hand clearance retain their 1 mm thresholds. The threading surrogate
uses sigmoid widths of 2 mm for the axis and 10 mm each for the axial and hole margins. Only aligned
entry needs its downward pull, so the backward pass scales it by alignment until threading and
leaves further descent to transport and insertion.

Cup stack uses the wall at the upper grip strip for each pinch. With preload, both
pad faces within 0.5 mm of the wall and more than 1 mm of vertical overlap can
witness a swinging grip even when the vertical through the cup base misses the
nominal grasp. For predicted increments
in model fitting and imagination, stop an aligned or held closing stroke that
crosses below the loaded width band. Interpolate the linkage toward the band
centre and zero its velocity on impact. In flight, limit small predicted slip at
the strip centre to 0.1 mm per axis per step for centred grips. Leave the cup
free to slide near the stack, where its base can strike the rim and rebound.
The model still predicts rotation and twist. Eccentric grips, large displacements
and opening commands are outside this slip constraint. This approximates contact locally.

In imagination only, start closing within 3 mm laterally and 7 mm vertically.
While the tendon is closing and the pads are still wider than the loaded band,
continue inside a 7 mm ball around the grasp to tolerate transient wrist motion.
Penalize opening and moving away during acquisition, wrist motion during acquisition
and carry, and translation during release. Blend lateral motion over the last
command length of the lift. Attenuate descent outside the 3 mm radial play while
pinching. Score both the relative command and the achieved TCP displacement toward
the same pre-step waypoint. Disable these progress terms above 60% peak spring load.
The grip proxy never supplies a success witness.

Real collection and every evaluation use the native terms only.

### Domain randomization (training)

Per world at startup, with `eval/dynamics.py`'s machinery and ranges widened 1.5x over CLab's eval100-v2 (EVD2):
object mass x U[0.85, 1.15] with inertia, CoM +-3 mm; surface and pad friction factors x U[0.85, 1.15]; arm link
mass/inertia x U[0.925, 1.075] with gravcomp kept nominal; payload U[-0.15, 0.15] kg; arm joint damping,
frictionloss, armature x U[0.85, 1.15]; gripper gain and joint damping x U[0.85, 1.15]. Control latency: off in
phase 1; a one-step latency option comes in phase 5 (eval100-v2 has it). The controller keeps the nominal model.

### Hardware budget (RTX 4090, 24 GB, shared with the desktop)

Measured by WP-B on the exclusive 4090 (FP32 controller, substep graphs): 7,049 / 7,014 / 6,547 world-steps/s at
1,024 worlds for box_in_bin / banana / door_open (10,466 / 10,375 / 8,750 at 2,048), estimated training footprint
14.9-15.4 GiB at 1,024 and 22.1-23.1 GiB at 2,048 before the capacity and replay changes.
**Use `--num-envs 2048` for the first box_in_bin training run and both E1 forks.**
The combined gate measured 1.723 s per ordinary joint iteration at 2,048 worlds and 2.184 s at
1,024. Process peaks were 13,460 and 11,692 MiB respectively. Both collected 10,240 transitions
per iteration (5 or 10 vector steps), with a 1,024,000-transition replay, 2,048-window model batches
and 4,096 imagined starts. Run one training process at a time on the GPU.
Policy-step profile at 1,024 worlds (box_in_bin, 150 ms): physics 66 ms, auto-reset 27 ms (door 48 ms), GPU idle
gaps 32 ms, SVD 4.6 ms, the CPU cabinet-damping loop < 1 %. The native SVD stays.

### Performance gate (before any full training run)

No full training run starts before one complete SuperMimic iteration on the 4090 has been profiled and optimized
(WP-P). Measure the iteration as collection (env steps, resets, observation/reward/capture), world-model update,
imagination + actor update, critic update, logging; then fix the largest items. Required, in this order of
expected payoff:

1. **Env step without launch overhead or host syncs**: the whole decimation loop (impedance controller + physics)
   as substep CUDA graphs (`--cuda-graph-mode substeps`), no `.item()`/`bool(tensor)`/CPU copies inside a step, the
   reset path off the CPU where it costs (the cabinet damping's `mj_fullM` loop), each step's FK computed once and
   shared by observations, rewards and capture.
2. **Training runs the impedance controller in float32** (maintainer decision: lower precision is allowed for
   training; the 4090 runs FP64 at 1/64 rate). `TrainImpAction` takes a `dtype`, float32 for training; evaluation
   keeps the upstream float64 code, so reported success stays comparable with CLab. Report, not gate: float32 vs
   float64 joint-trajectory divergence over 1,000 policy steps, and the `would_stop` rates of both on identical
   runs (the upstream 1e-9/1e-10 tolerances are below float32 resolution; a spurious flag only affects logging in
   `"log"` mode). Then profile FK, Jacobian, the batched 6x7 SVD (an eager graph break 10 times per policy step),
   guard and cabinet per host cycle; if the SVD dominates, replace it in training by the algebraically identical
   `J^T (J J^T + lambda^2 I)^-1` with `lambda` from the smallest eigenvalue of the 6x6 Gram matrix, computed by
   capturable tensor ops (e.g. a fixed-sweep batched Jacobi), so the whole decimation loop is one graph.
3. **Imagination and updates compiled**: `torch.compile` the imagined transition (kinematics, analytic fields,
   world model, reward, observation advance) and the world-model loss, static shapes, no recompiles after warm-up
   (log recompilations); BF16 autocast for MLPs, TF32 matmuls, fused Adam; logging reductions every N iterations,
   not per step.
4. **Batch sizes and `num_envs`** chosen for throughput under 21 GB, from measurements.
5. **Resets** (18-30 % of a policy step in WP-B's profile): category-0 layouts drawn from a GPU pool pre-sampled in
   large batches by the task's own `randomize` machinery (refilled when exhausted) instead of rejection sampling
   per reset; bank restores as pure tensor writes; no host sync in the reset path beyond the cabinet-damping loop.
6. **Imagined transition per task**: compiled forward at 4,096 rows (contended) measured 25 ms (box_in_bin), 69 ms
   (knob_turn), 105 ms (door_open); the articulated release tests project finger hulls against every moving
   fixture box. Re-measure uncontended with the backward pass; cheapen the geometry (fewer, tighter boxes; skip
   the release test where the hand is far from the fixture) until imagination costs no more than collection.
7. **Memory for 2,048 worlds**: `nconmax`/`njmax` per task at about 2-3x the peak measured in rollouts (as `main`
   did for PPO), replay capacity in transitions rather than steps per world.

Acceptance: a before/after table of seconds per iteration by phase; compile warm-up time; peak memory; and the
first 50 iterations' world-model loss with the optimizations on vs off on the same seed agree within run-to-run
noise.

## Tasks and stages

**The easy suite first**: CLab's five easy tasks. Three are pick-and-place of a free object onto a fixture; two
are articulated fixtures (a hinge the gripper turns or swings), where the "object" of the world model is the hinge
(`q`, `dq`) and its key frame (knob body, door pull bar) follows by forward kinematics of the fixture.

| Order | Task | Kind | Horizon | Success (CLab, native) |
| --- | --- | --- | --- | --- |
| 1 | `box_in_bin` | free object -> fixture | 20 s | box inside the bin footprint, resting on the floor, touching the bin, at rest, released |
| 2 | `banana` | free object -> fixture | 32 s | within 5 cm of the plate in xy, height band, banana-plate contact, at rest, released |
| 3 | `shelf_place` | free object -> fixture | 20 s | bowl over the box top, height within 3 mm, tilt <= 10 deg, supported, at rest, released |
| 4 | `knob_turn` | articulated (hinge) | 19 s | stripe within +-10 deg of the goal direction, hinge speed <= 0.1 rad/s, released |
| 5 | `door_open` | articulated (hinge) | 20 s | door angle >= 40 deg, hinge speed <= 0.1 rad/s, released |

Then the medium/hard counterparts of `main`'s tasks (`square`, `mug_hang`, `drawer`), with the same machinery.

Reset categories (`end of X` = snapshot when the expert finishes phase X; pick = approach, descend, close, lift;
place = carry, hover, lower, release, retreat; map to each expert's real phase names and document the mapping):

| Task | 0 | 1 | 2 | 3 | 4 |
| --- | --- | --- | --- | --- | --- |
| `box_in_bin` | full task | pre-grasp (end of `descend`) | grasped on table (end of `close`) | grasped in air (end of `lift`) | over the bin (end of `hover`) |
| `banana` | full task | pre-grasp | grasped on table | grasped in air | over the plate (end of `hover`) |
| `shelf_place` | full task | pre-grasp at the rim | rim grasped on table | bowl lifted / carried (end of `lift`, mid carry) | over the box top (end of `hover`) |
| `knob_turn` | full task | pre-grasp on the knob axis, wrist pre-wound, open | knob grasped (end of `close`) | mid turn (half the required turn) | turned to the goal, still grasped (end of `turn`) |
| `door_open` | full task | pre-grasp at the pull bar, open | pull bar grasped, door closed | door partly open (~20 deg, mid swing) | door at 45 deg, still grasped (end of swing) |

Category 0 is always the real task: home pose, open gripper, layout from the task's own `randomize`.

Square banks store `approach`, `pre_grasp`, `grasped_on_table`, `grasped_in_air`, `over_peg`
(end of `place_hover`) and `threaded` (end of `place_lower`, before `open`), in that order.
During the 0.5 s hold, `threaded` requires both pads on the handle, native threading geometry
and a nut centre within 5 mm of the expert release height (−17 mm in the peg frame).
Evaluation uses the categories stored in the bank, so older five-category banks remain valid.

Drawer preserves the first seven bank entries in order (`grasped_on_table`, `grasped_in_air`,
`held_above_open_drawer`, `released_in_open_drawer`, `partly_closed`, `approach`, `pre_grasp`).
Append `lowering_into_open_drawer` at the midpoint of `place_lower` with the same bilateral
hold as the hover, then `releasing_in_open_drawer` two open commands past the end of
`place_lower`. The latter hold continues opening in stage 1 with the pod inside the open
tray and between the pads. Require bilateral contact or a positive native release count.
Append `closing_on_table` last (category 10), ten close commands after `pick_descend`.
This starts before contact, about seven steps from confirmation in a 16-step rollout.
The restored tendon target is partway through its stroke and the saved goal is closed.
Require zero initial grasp count, the stationary pod between the pads in stage 0,
and confirmed bilateral contact by the end of the 0.5 s hold. Retain the measured
gripper target and process fields for every category. Collect a fresh ten-category
training bank to include this start. Existing seven- and nine-category banks keep
their indices and remain usable for evaluation.

Grasp points and goals for `reaching` / `transport` come from each task's expert (`grasp(ctx)`, `goal(ctx)`), so
the dense rewards point where the scripted expert goes. For the articulated tasks `transport` becomes progress of
the hinge toward its goal (knob: angle to the goal direction; door: opening angle toward 45 deg), with the same far
+ near kernel shape.

## Hooks in vendored code

Only these edits to vendored files are allowed; each keeps the upstream default behaviour:

1. `control/impedance.py`: `ImpedanceController.step` wraps the SVD in `clab.cuda_graphs.graph_break` (identity
   outside a capture). Nothing else in the vendored core imports the RL layer.
2. `control/impedance.py` and the impedance action term: a `dtype` (default `torch.float64`, i.e. upstream) used
   wherever upstream hard-codes float64 (`.double()`, `dtype=torch.float64`), so training can run float32. With the
   default the code path and results are bitwise upstream's.
3. Deletions: camera sensors become optional and default off in `make_env`; Gaussian, visual-randomization and
   eval-jitter branches of `make_env` are removed; `cell/scene.py` keeps the D455 stand geometry (it is a physical
   obstacle) and drops camera sensors unless `cameras=True`.

Everything else (training-mode controller, posture, gripper reset, stop handling) lives in subclasses in `rl/`.

## Work packages

| WP | Scope | Depends on | Acceptance |
| --- | --- | --- | --- |
| 0 | Branch skeleton: delete ARX code, vendor the sim-domain core, pyproject (`uv sync` works), CLab's unit tests that apply (layering adapted, placement, task helpers, registry) pass, `clab expert <task>` runs | - | For the easy suite (box_in_bin, banana, shelf_place, knob_turn, door_open) and square, mug_hang, drawer: scripted-expert success on seeds 0..63 is identical to CLab-kuka's (same per-seed outcome), compiled-model fingerprints equal |
| A | Kinematics + setpoint replica + guard margins (`rl/kinematics.py`) | - (prototype against CLab-kuka's package) | tolerances above; tests |
| B | `TrainImpAction`, substep CUDA graphs with the imp controller, throughput benchmark on the 4090 | - (prototype as a subclass against CLab-kuka) | `stop_mode="log"`: a forced guard breach in one world flags `would_stop` there only, walls keep acting, nothing terminates; `"terminate"`: it ends only that world; graph replay bitwise equal to eager over 50 steps; table of steps/s and memory for 512..4096 worlds, box_in_bin, banana and door_open |
| C | Reset-bank collector + restore + validation, box_in_bin first, then the rest of the easy suite | WP0 for integration | per-category acceptance rate and counts; restored grasped states keep the object for 0.5 s in >= 95 % |
| 1 | Training env (`rl/env_cfg.py`, terms, DR) | 0, B | env steps with all terms finite; reward and success logged per category |
| 2 | KUKA SuperMimic adapter + box_in_bin MDP | 0, A, 1 | `clab train supermimic --task box_in_bin --smoke` passes; native observation rebuild error <= 1e-5; candidate agreement rates reported |
| P | Performance gate: profile and optimize one full iteration (see "Performance gate") | 2, B | before/after table by phase; parity of the loss curves; recommended `num_envs` and batch sizes |
| 3 | box_in_bin full training + evaluation | 2, C, P | held-out success per category; category 0 success with CLab eval seeds 10,000,000 + i |
| 4 | banana, shelf_place, knob_turn, door_open (the rest of the easy suite) | 3 | as 3 |
| 5 | square, mug_hang, drawer; one-step latency option; real-robot export of the actor | 4 | as 3 |

## Experiments

### E1: collection without action noise (maintainer request)

On `main` collection adds Gaussian noise (`action_noise` 0.1, all seven raw axes) to the deterministic actor for
the whole run. Hypothesis: after the world-model-only phase the noise hurts more than it helps on this cell: noise
on the raw gripper flips its binary decision when the command is near 0 and drops held objects, and the data then
differ from the deterministic policy that is evaluated. During the world-model-only phase the noise stays: the
actor is a fixed random initialization with near-zero outputs, so noise-free data would show the world model almost
no action variation, and the action derivatives the policy is later optimized through would be unidentified.

- Runner settings: `action_noise` (default 0.1) for the world-model-only phase and
  `action_noise_after_model_phase` (default: equal to `action_noise`).
- Runs (box_in_bin, same seed, bank, budget and settings otherwise): **E1-A** 0.1 throughout (`main`'s default);
  **E1-B** 0.1 during the world-model-only phase, 0 after. If E1-B wins on success but its world model's
  validation loss on fresh data degrades, add **E1-C**: noise on the six pose axes only, the gripper noise-free.
- Compare every 1,000 iterations: held-out success per category and category 0 on CLab's eval seeds; world-model
  8-step validation loss; `Model/candidate_{surrogate_only,native_only}_rate`; imagined vs native reward gap;
  `would_stop` rate; collection success (with E1-B this is the deterministic policy's own success on the training
  bank).

### E2: Muon vs Adam

All KUKA runs use Muon (see "World model"). **E2** is one reference run with `--optimizer adam` on box_in_bin,
using E1's better noise setting, so the optimizer's effect on success, world-model loss and wall-clock is measured,
not assumed. Same comparison metrics as E1.

## Evaluation

`clab eval policy --task T --checkpoint ... --bank held_out.pt`: complete episodes per reset category with the
deterministic actor, native success. Category 0 additionally with CLab's protocol seeds (episode i uses layout seed
10,000,000 + i, 100 episodes, horizon 1x and 2x) so numbers line up with CLab's sim-domain `eval100`.

To evaluate all saved checkpoints in a run, use the held-out bank and start one
evaluator process per checkpoint. The default is 256 episodes per category and
100 CLab seeds at each horizon. Rerun the same command to pick up new checkpoints.

```bash
uv run python tests/eval_report.py eval-run --task box_in_bin --run-dir runs/e1b
uv run python tests/eval_report.py compare E1-A=runs/e1a E1-B=runs/e1b --out-dir runs/e1
```

The first command writes per-checkpoint JSON and `summary.md` under the run's
`eval/` directory. The second writes `comparison.md` and `curves.png` for the
supplied runs, including runs still training. Scalars use the latest sample at or
before each checkpoint. Native evaluation rates appear at their measured checkpoint.
