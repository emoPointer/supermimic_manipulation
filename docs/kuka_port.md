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

1. **Per-world stops.** Upstream raises `ImpedanceStop` and halts the whole batch when any world's guard freezes,
   a braking bound is infeasible or contact is sustained 0.5 s. In training a stop **terminates only that world**:
   no exception and no host sync; `stopped` (N,) bool is latched on device, the episode ends at the end of the
   policy step as a failure (`terminated`, not `time_out`) with reward `stop_penalty` (-5). Non-finite IK velocity
   in a world: that world is zeroed and stopped likewise (use the upstream `graph_flags` device-flag path, never
   `bool(tensor)` in the step).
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
- Differentiable kinematics in `rl/kinematics.py` (float32): iiwa FK from the controller's chain
  (`cell.control.control_links`, identical geometry to the plant; verify against MuJoCo body poses), TCP, 2F-85 pad
  boxes from the compiled model's gripper chain, guard margins (`WorkspaceGuard.update`'s margin math).
  Acceptance: actor observations rebuilt from captured real states match the env's to <= 1e-5; the setpoint
  replica matches the running controller to <= 1e-9 in float64 over random trajectories, including saturation.

### Observations

- **Actor** (deployable: only what the real client has), 5-frame history, per frame 39: object pose in target
  frame (6: position + axis-angle), previous action (7), arm `q` (7), gripper driver angle (1), TCP pose in base (6),
  object pose in TCP frame (6), target pose in TCP frame (6). Tasks may append extras (drawer slide, hinge angle).
  Small noise in training (`enable_corruption`), none in evaluation.
- **Critic**: rollout state + context + actor observation (privileged).

### Rewards (native; imagination recomputes the same terms analytically from imagined states)

Shared terms, weights per step (20 Hz):

| Term | Definition | Weight |
| --- | --- | --- |
| `action_l2` | squared raw action | -1e-4 |
| `action_rate` | squared change of raw action | -1e-3 |
| `joint_vel` | squared arm joint speed | -1e-2 |
| `reaching` | mean of `1 - tanh(d / 0.5)` (far) and `1 - tanh(d / 0.05)` (near), `d` = TCP-to-grasp-pose distance (position + 0.05 m/rad x the angle to the expert's grasp rotation, minimized over the object's symmetries); pays only an open hand or a grasp; stops paying once the object is placed | 0.2 |
| `transport` | mean of `1 - tanh(d / 0.5)` and `1 - tanh(d / 0.05)`, `d` = object-to-goal distance (the expert's goal), while grasped or placed | 0.2 |
| `success` | native success event (held 0.5 s) | +10 once |
| `guard` | `sum(relu(1 - margin / band)^2)` over guard margins (TCP box, floors), band = guard's own bands + 2 cm | -0.5 |
| `spring_saturation` | `sum(relu(|q_cmd - q| K / cap - 0.5)^2)`: the contact governor's load | -0.5 |
| `stop` | impedance stop (guard freeze, infeasible bound, sustained contact) | -5 once, terminate |

`guard` and `spring_saturation` are differentiable in imagination (FK of predicted `q`; `q_cmd = q_des + lead *
qdot_des` from predicted controller state); they are how imagination sees the real robot's safety stops.
Imagination-only shaping keeps what `main` learned the hard way (`git show main:docs/supermimic.md`, "Imagined
reward and success"); apply all of it from the start, not after the failure reappears:

1. Success surrogate: native geometry, hard forward, sigmoid straight-through backward, actor gradient scaled by
   0.02 (critic sees the full +10); the 0.5 s hold as an analytic counter. "Released" = both pads clear the object
   by 1 mm (pad boxes from `rl/kinematics.py`), not an opening threshold.
2. Reaching pays only an open hand or a grasp (a closed hand beside the object otherwise earns reaching and the
   policy never opens).
3. Grasp proxies (object between the pads, pads in the closed-on-object band) are straight-through, so losing the
   grasp by opening has a derivative.
4. Once placed, reaching stops paying and `release_weight` (0.2) x pad opening progress is added; holding a placed
   object earns nothing.
5. Opening a held object away from the goal costs `early_release_penalty` (2) on the raw gripper command, with the
   hinge derivative of `main` (constant until past the decision boundary by `gripper_margin` 1, zero beyond).
6. `action_bound_weight` (0.05 / s): squared cost of raw pose axes beyond +-1 (the relative-input clip) and of the raw
   gripper beyond +-3, where the clip has no derivative.

Real collection and every evaluation use the native terms only.

### Domain randomization (training)

Per world at startup, with `eval/dynamics.py`'s machinery and ranges widened 1.5x over CLab's eval100-v2 (EVD2):
object mass x U[0.85, 1.15] with inertia, CoM +-3 mm; surface and pad friction factors x U[0.85, 1.15]; arm link
mass/inertia x U[0.925, 1.075] with gravcomp kept nominal; payload U[-0.15, 0.15] kg; arm joint damping,
frictionloss, armature x U[0.85, 1.15]; gripper gain and joint damping x U[0.85, 1.15]. Control latency: off in
phase 1; a one-step latency option comes in phase 5 (eval100-v2 has it). The controller keeps the nominal model.

### Hardware budget (RTX 4090, 24 GB, shared with the desktop)

`num_envs` is chosen from the WP-C benchmark (target: the largest power of two that fits 21 GB with the world
model and replay; expected 2,048). One training run at a time on the GPU. Collection of 10,240 transitions per
iteration as on `main` (steps per env = 10,240 / num_envs).

## Tasks and stages

Phase-1 to -4 tasks are the KUKA counterparts of the five `main` tasks; CLab-kuka defines all five.

| `main` (ARX) | KUKA task | Horizon | Order |
| --- | --- | --- | --- |
| `box_in_bin` | `box_in_bin` | 20 s | 1st (pipeline bring-up) |
| `lemon` | `banana` | 32 s | 2nd |
| `square` | `square` | 20 s | 3rd |
| `mug_hang` | `mug_hang` | 24 s | 3rd |
| `drawer` | `drawer` | 60 s | 4th |

Reset categories (`end of X` = snapshot when the expert finishes phase X; pick = approach, descend, close, lift;
place = carry, hover, lower, release, retreat):

| Task | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| `box_in_bin` | full task | pre-grasp (end of `descend`) | grasped on table (end of `close`) | grasped in air (end of `lift`) | over the bin (end of `hover`) | |
| `banana` | full task | pre-grasp | grasped on table | grasped in air | over the plate (end of `hover`) | |
| `square` | full task | pre-grasp | grasped on table | grasped in air (incl. after the in-air turn) | nut over the peg, aligned (end of `hover`) | nut on the peg, partly lowered (mid `lower`) |
| `mug_hang` | full task | pre-grasp | grasped on table | grasped in air | pre-thread (end of `carry`) | threaded (end of `thread`) |
| `drawer` | full task | pre-grasp | grasped on table | pod over the drawer (end of `hover`) | pod released in the drawer (end of `retreat`) | mid push |

Grasp points and goals for `reaching` / `transport` come from each task's expert (`grasp(ctx)`, `goal(ctx)`), so
the dense rewards point where the scripted expert goes.

## Hooks in vendored code

Only these edits to vendored files are allowed; each keeps the upstream default behaviour:

1. `control/impedance.py`: `ImpedanceController.step` wraps the SVD in `clab.cuda_graphs.graph_break` (identity
   outside a capture). Nothing else in the vendored core imports the RL layer.
2. Deletions: camera sensors become optional and default off in `make_env`; Gaussian, visual-randomization and
   eval-jitter branches of `make_env` are removed; `cell/scene.py` keeps the D455 stand geometry (it is a physical
   obstacle) and drops camera sensors unless `cameras=True`.

Everything else (training-mode controller, posture, gripper reset, stop handling) lives in subclasses in `rl/`.

## Work packages

| WP | Scope | Depends on | Acceptance |
| --- | --- | --- | --- |
| 0 | Branch skeleton: delete ARX code, vendor the sim-domain core, pyproject (`uv sync` works), CLab's unit tests that apply (layering adapted, placement, task helpers, registry) pass, `clab expert <task>` runs | - | For box_in_bin, banana, square, mug_hang, drawer: scripted-expert success on seeds 0..63 is identical to CLab-kuka's (same per-seed outcome), compiled-model fingerprints equal |
| A | Kinematics + setpoint replica + guard margins (`rl/kinematics.py`) | - (prototype against CLab-kuka's package) | tolerances above; tests |
| B | `TrainImpAction`, substep CUDA graphs with the imp controller, throughput benchmark on the 4090 | - (prototype as a subclass against CLab-kuka) | per-world stop works (forced guard breach in one world ends only it); graph replay bitwise equal to eager over 50 steps; table of steps/s and memory for 512..4096 worlds, box_in_bin and mug_hang |
| C | Reset-bank collector + restore + validation, box_in_bin first, then the other four | WP0 for integration | per-category acceptance rate and counts; restored grasped states keep the object for 0.5 s in >= 95 % |
| 1 | Training env (`rl/env_cfg.py`, terms, DR) | 0, B | env steps with all terms finite; reward and success logged per category |
| 2 | KUKA SuperMimic adapter + box_in_bin MDP | 0, A, 1 | `clab train supermimic --task box_in_bin --smoke` passes; native observation rebuild error <= 1e-5; candidate agreement rates reported |
| 3 | box_in_bin full training + evaluation | 2, C | held-out success per category; category 0 success with CLab eval seeds 10,000,000 + i |
| 4 | banana, square, mug_hang | 3 | as 3 |
| 5 | drawer; one-step latency option; real-robot export of the actor | 4 | as 3 |

## Evaluation

`clab eval policy --task T --checkpoint ... --bank held_out.pt`: complete episodes per reset category with the
deterministic actor, native success. Category 0 additionally with CLab's protocol seeds (episode i uses layout seed
10,000,000 + i, 100 episodes, horizon 1x and 2x) so numbers line up with CLab's sim-domain `eval100`.
