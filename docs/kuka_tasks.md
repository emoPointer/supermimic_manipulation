# KUKA easy-suite task geometry

`clab.rl.task_geometry` and each `clab.rl.tasks.<name>.geometry` module supply the expert targets, exact state-based conditions and contact approximations for imagination. Poses are in `iiwa_link_0`, positions in metres, hinge and wrist angles in radians, quaternions in wxyz order, and rotations are local-to-base matrices. Each input batch has one row per world. For example, `position, rotation = box_grasp_pose(box_pos, box_quat)`. A position-only object goal returns `(position, None)`.

The geometry modules read task thresholds and landmarks from the vendored KUKA tasks. `part_boxes` compiles the manifest's colliders with MuJoCo and returns centres, half extents and orientation matrices in the part frame. Each primitive box is exact. Meshes and round primitives use an enclosing oriented box per collider. `part_boxes_on` caches them on the caller's device. Four pad boxes come from gripper FK, in left-1, left-2, right-1, right-2 order. The validation supplies their measured MuJoCo poses and compiled half extents. The pad tuple is `(world_centres[N,4,3], world_rotations[N,4,3,3], half_extents[4,3])`.

`pad_gaps_at_pose` checks the six face normals and nine edge cross products of an oriented-box pair. Its signed gap gives a lower bound on Euclidean clearance for separated boxes. The release proxy uses the smallest gap to all relevant pieces and requires **more than 1 mm**. Native release senses the entire robot subtree. None of the five easy tasks has a support-force or penetration threshold. The three free-object tasks use contact detection for support. The hinge tasks use a release contact test.

## Binding a training task

`make_train_env_cfg` and `KukaAdapter` use the same five rows in
`clab.rl.tasks.TASK_BINDINGS`. Each row supplies an MDP, context fields,
simulator capture and native measurements for box in bin, banana, shelf
placement, knob turning or door opening. The measurement class supplies task
sensors, actor noise bounds and measured reward terms. Free-object replay
stores the native success streak. Hinge replay counts consecutive steps meeting
the imagined hinge and clearance conditions. The native streak determines
real termination for all five tasks. The MDP reconstructs the clean
actor frame from the captured state and advances the five-frame history in
imagination. Its success hold produces an absorbing terminal. The episode
time limit truncates real collection and retains the value bootstrap.

## Shared use in imagination

- **Reaching.** Use the live grasp point and the angle to its rotation, with 0.05 m/rad converting angle into distance. The expert latches the measured grasp on entry to `pick_approach`. Evaluating the callback on the live state lets reaching follow the object after pickup. `grasp_angle` minimizes SO(3) distance over the two frames returned by `grasp_symmetries`, related by jaw exchange at the same pinch point. For the round knob, the axial option minimizes over every twist about the approach axis. None of these five grasp callbacks chooses yaw by comparing to the current TCP. The folded yaws below are relative to the home wrist convention.
- **Grasp and carry.** Pay reaching only to an open hand or a grasp. Use an object-between-pads condition and an object-specific closed-on-object finger band with a straight-through gradient. For reaching and free-object transport, average `1 − tanh(d / 0.5)` and `1 − tanh(d / 0.05)`, with d in metres. For hinge transport the corresponding scales are **0.5 and 0.05 rad**, with d the absolute angular distance to the target. The hinge helpers return this ungated kernel; the reward caller gates transport on grasped or placed and applies the 0.2 weight.
- **Release.** Once the placement or hinge target is reached, retire reaching and add 0.2 times pad-opening progress. Charge 2 for an open command on a held object away from the release region. Use the binary command in the forward pass and the hinge derivative through a raw-command margin of 1. This gives the gripper a direct gradient even when the world model has seen only binary targets.
- **Success.** Conjoin the task's geometric booleans with the release and, where applicable, support proxies. Each continuous margin is positive on the passing side. `straight_through_gate(hard, margin, width)` preserves the native threshold's inclusivity in the forward pass and uses a sigmoid in the backward pass. Choose widths in the units of each margin. Advance the per-world streak once per 20 Hz step, resetting it on a false candidate. Ten consecutive candidates yield the +10 event. Scale only the actor derivative of that event by 0.02. Real collection and evaluation use the native predicates.
- **Action and workspace costs.** In imagination charge 0.05/s times the squared raw pose excess above magnitude 1 and raw gripper excess above magnitude 3. The updated shared `workspace` cost covers the guard's TCP x/y/reach margins and the floors of links 2–7, flange and tool body. Fingertip-floor and TCP-floor margins are excluded. Training uses soft workspace and spring-load costs. Evaluation counts a native impedance stop as failure.

## Box in bin

| Native quantity | Tensor calculation or surrogate |
| --- | --- |
| Grasp and symmetry | `box_grasp_pose` targets 25 mm above the box root along base z. Fold the projected box x-axis yaw modulo π about zero and use a top-down wrist. Rotating the box by π about its upright local z preserves this centred grasp. |
| Goal | `box_goal` targets the bin root plus 64 mm in base z (9.5 mm floor, 50.5 mm box half-height, 4 mm release gap). Placement specifies position only. |
| Inside and resting height | `box_success_geometry` tests the **root** against the bin-yaw-frame half widths of 102.5 and 67.5 mm, both strict. The root's height above the bin is within **strictly** 15 mm of floor plus box half-height. The native predicate uses neither corner containment nor a separate tilt test. |
| At rest | Separate linear and angular root-link speed limits, ≤0.01 m/s and ≤0.1 rad/s. |
| Box touching the bin | `box_contact_margins` tests the box against the bin floor and four walls with a 1 mm proximity band. The solved sensor can register wall contact as well as floor contact. |
| Released | WP2 requires clearance greater than 1 mm from all 12 moving gripper colliders. The four pads use their exact boxes. Each of the eight finger meshes uses its compiled bounding box, including its local centre offset, and the extreme vertices of its collision hull along the three box-face normals. The box half extents are (56.5, 22.5, 50.5) mm from its manifest. Its eight local corners are the signed half extents around the local centre. |

**Reset categories.** 0 is the live home layout. 1 enters `close` after `pick_descend`. 2 enters `pick_lift` after `close`. 3 enters `place_carry` after `pick_lift`. 4 enters `place_lower` after `place_hover`. The following release phase is named `open`. The place skill latches its lift height, hover offset and wrist rotation on entry to `place_carry`.

**Shaping.** Guide the held box over the bin centre and down toward the 4 mm release gap. Stop reaching and reward opening when the box is inside at placing height. Retain the separate rest and support requirements for the final success bonus.

## Banana

| Native quantity | Tensor calculation or surrogate |
| --- | --- |
| Grasp and symmetry | `banana_grasp_pose` rotates the manifest's middle-section grasp point with the fruit, then adds 6 mm in base z. The jaws close along the projected local narrow x axis. Their top-down yaw is the axis azimuth minus π/2, folded modulo π. The jaws can exchange sides at that point. Spinning the curved fruit by π moves its off-centre grasp and footprint. |
| Goal | `banana_goal` centres the rotated footprint over the plate, then uses all 640 hull samples to find the root height that gives 5 mm clearance from the native floor/sloped-rim profile. The goal updates with the fruit's current in-hand rotation. |
| XY and height | `banana_success_geometry` tests root-to-root XY distance strictly below 50 mm and root height above the plate strictly between 3 and 120 mm. |
| At rest | Separate linear and angular root-link limits, ≤0.01 m/s and ≤0.1 rad/s. |
| Banana touching the plate | Native uses a current touch or negative contact distance anywhere in the last 50 physics substeps. `banana_contact_margins` uses a hull sample within 1 mm of the analytic surface vertically and no farther than 1 mm beyond the rim radially. Only the present pose is available. |
| Released | All four pads clear the eight collision hull enclosures. `HULL_POINTS`, `GRASP_POINT`, `FOOTPRINT_CENTRE` and the plate dimensions originate in the scan-derived manifest. |

**Reset categories.** 0 is live. 1 enters `close`, 2 enters `pick_lift`, 3 enters `place_carry`, and 4 enters `place_lower`. Their preceding phases are `pick_descend`, `close`, `pick_lift`, and `place_hover`, respectively. The shared pick and place latches are the same as for the box.

**Shaping.** Carry the held fruit toward the tilt-dependent goal. Use its footprint and low hull-to-plate clearance to enable opening near the landing surface. The broad native root-height band alone includes airborne fruit. Penalize opening outside that region and retire reaching after placement.

## Shelf place

| Native condition or target | Tensor calculation or imagination surrogate |
| --- | --- |
| Rim pinch | `shelf_grasp_pose(bowl_pos, shelf_pos)` takes the horizontal perpendicular to the base-to-bowl line that points away from the shelf. The TCP is at rim radius minus half the wall thickness (55.4 mm), bowl height minus 14 mm (45.06 mm above the bottom centre). The fingers close radially. The expert folds yaw modulo π about zero. The bowl's rotation and current TCP yaw do not enter this calculation. `pick_approach` latches the pose once. Dense reaching uses the same callback on the current state. |
| Grasp symmetries | At this selected pinch point the jaws can exchange sides, a π tool-axis rotation. A spin of the bowl about its axis leaves the expert's selected world point unchanged. The physical profile is round and the collider wall uses 12 repeated sectors. Choosing another rim point would change the TCP position and its required closing direction. |
| Object goal | `shelf_goal(bowl_quat, shelf_pos, shelf_quat)` transforms the top-board centre from the shelf frame. It adjusts world z until the lowest of 24 foot-ring samples on the currently tilted bowl is 4 mm above that centre. The task specifies no target bowl yaw. |
| Footprint | `shelf_success_geometry` returns separate strict x and y bounds on the **bottom centre** in the shelf's yaw frame, around the board's 1.5 mm x offset, using its 155.11 by 176.33 mm full size. |
| Height and tilt | The bowl's bottom centre must lie within ±3 mm of the board top (142.12 mm above the shelf root). Its local z axis dotted with world z must be ≥0.9848. Both bounds are inclusive. |
| At rest | Compare linear and angular speed independently with CLab's native rest limits. |
| Supported | Native `bowl_support` detects any bowl–shelf contact, including the sides and pulls. `shelf_contact_margins` compares all 37 bowl colliders with all four shelf boxes and estimates contact within 1 mm. The bowl's cylindrical floor and its 36 convex wall pieces use their own compiled enclosing boxes. This retains the opening between the walls. |
| Released | Native checks all bowl–robot contacts. The surrogate requires >1 mm separation between each of the four pad colliders and every bowl collider enclosure. The mesh and cylinder enclosures make this a conservative pad clearance test. |

Reset phases are **0** live full task, **1** entry to `close` after `pick_descend` (open at rim), **2** entry to `pick_lift` after `close`, **3** entry to or midway through `place_carry` after `pick_lift`, and **4** entry to `place_lower` after `place_hover`.

For imagination, target the selected rim segment while reaching. Use the two pads straddling the wall and their closed-on-wall band as the straight-through grasp gate. Carry toward the foot-compensated expert goal. Permit the opening reward when the foot reaches its release height over the board; the bowl can hang at roughly 12° while held and settle inside the native 10° limit after release. Stop reaching there, and charge early opening outside the landing region. Keep the final success gate on the full native footprint, height, tilt and speed terms plus the contact proxies.

## Knob turn

| Native success condition | Imagination test |
| --- | --- |
| `on_mark` | `knob_success_geometry` compares the absolute shortest signed angle from the stripe to the robot base axis with 10° (inclusive). |
| `still` | The absolute hinge speed is at most 0.1 rad/s (inclusive). |
| `released` | `knob_release_margin > 0` requires every pad box to clear the complete fixture by more than 1 mm. The two stationary colliders (base and collar) stay in the fixture frame. The knob hull and stripe box rotate with the hinge. For the round grip and collar, the pad-face projection also uses the five radial slices from the collision mesh and the exact collar-cylinder profile. This removes empty corners of their enclosing boxes. Native release includes the whole robot. |

The positive hinge axis is fixture +z. `knob_key_frame` places the moving knob body 60.1 mm above the fixture origin and applies the positive hinge rotation. `knob_stripe_pose` gives the collision stripe centre and rotation, with stripe direction in column 0. The height and collider transforms come from the asset manifest. The fixture stays level at its randomized yaw. `knob_goal` returns the nearest unwrapped target hinge angle and the unit direction from the knob axis toward J1 in the horizontal plane.

`knob_grasp_pose` puts the fingertips on the hinge axis, 18 mm below the 29.6 mm knob top. Its top-down yaw is minus half of the shortest signed angle to the goal. The round knob admits any gripper twist about that axis (`knob_grasp_symmetries(twist)`, minimized analytically by `grasp_angle(..., axial=True)`), though the expert pre-winds its wrist to leave joint 7 enough travel. To use that exact wrist strategy for reaching, score against the returned orientation directly. The grip target latches on entry to `pick_approach`; the tensor function re-evaluates it from the input state. At `turn` entry, `knob_planned_turn` uses the remembered grasp rotation and current stripe error to compensate slip while preserving the planned turn direction at the ±π seam.

| Reset category | Snapshot |
| --- | --- |
| 0 full task | Home, gripper open, live layout. Initial stripe lies 30–180° from the goal along its shortest arc. |
| 1 pre-grasp | End `pick_descend`, entering `close`; pre-wound wrist on the knob axis. |
| 2 grasped | End `close`, entering `turn`. This expert omits the pick lift. |
| 3 mid-turn | Inside `turn`, where measured signed hinge travel from turn entry first reaches half the required turn in the planned direction. |
| 4 turned, still grasped | End `turn`, on entry to `open`, while still grasped. The final phase is `retreat`. |

Use `knob_transport` while grasped or on mark. It averages `1 − tanh(abs(error) / scale)` at 0.5 and 0.05 rad, so an angle just across ±π receives the same transport as its equivalent wrapped value. Gate reaching on an open hand or a grasp, and keep the closed-on-knob grasp proxy straight-through. Once on mark, stop reaching and reward opening progress. Penalize opening a held knob before it reaches the angular window. Keep the native speed criterion and ten-step success hold, with the shared actor-gradient scaling and action bounds.

The articulated MDP scores the expert's pre-wound wrist directly. For a grasp, both jaws must straddle the knob axis and each must have a pad within 1 mm of the moving grip. The pad-opening band is 57.2 ± 2 mm, set by the flared skirt. Release tests all 12 moving gripper colliders against the base, collar, knob and stripe. To distinguish finger-mesh clearance from overlap of the enclosing boxes, it also projects the convex finger hulls and the knob's circumscribing cylinder onto the jaw, tangent and hinge axes. [WP4b measurements](work_log.md#2026-12-10-jst--wp4b-articulated-mdp-prototypes)

## Door opening (`door_open`)

| Native target or condition | Tensor counterpart |
| --- | --- |
| Door body at the hinge | `door_body_pose(cabinet_pos, cabinet_quat, hinge_q)` puts the origin at the manifest's `carcass.hinge`, transformed by the fixed cabinet pose. A positive opening rotates about cabinet **−z**, so the body rotation is cabinet rotation times Rz(−q). |
| Vertical pull bar | `door_key_frame` transforms the centre and orientation of the handle's first collision box into base coordinates. The other two boxes are the lower and upper returns. The geometry reference is the compiled `cabinet/handle_collision_0` geom. |
| Expert grasp TCP | `door_grasp_pose` uses the door-frame bar axis with the expert's 4 mm outward offset in −x. TCP height is bar top minus 25 mm. The top-down yaw is the live door-frame yaw folded modulo π toward home. Jaw exchange gives equivalent wrists at 0 and π about the grasp axis. The pick skill latches this pose on `pick_approach` entry. The tensor function evaluates the supplied hinge state. |
| Swing goal and transport | `door_goal_q` returns 45° in radians and `door_goal` gives the pull-bar pose there. `door_swing_angle` returns the remaining signed base-z turn, q − 45°, for the upright cabinet. The expert latches this turn, the measured TCP pose and hinge pivot on entering `swing`. Its TCP follows the circular arc at up to 0.25 rad/s using that latch. Object transport uses the live angular distance abs(q − 45°) and the shared far/near kernel. |
| Native open angle | `door_success_geometry(q, dq)["open"]` is q ≥ 40°. Overtravel satisfies the native angle predicate. |
| Native stopped hinge | `door_success_geometry(q, dq)["still"]` is abs(dq) ≤ 0.1 rad/s. |
| No robot contact with the cabinet subtree | `door_contact_margins(cabinet_pos, cabinet_quat, q, pads)["released"]` is the minimum signed separating-axis gap minus 1 mm. Test all pad boxes against fixed carcass, display and dial, and against the rotated door frame and entire pull. The primitive box colliders are exact. The fixed dial uses its compiled cylinder pose and radius to refine the enclosing-box gap on the pad-face axes. Native senses the whole robot, including contact away from the pads. There is no force or support test. |

**Reset categories.** 0 samples the closed cabinet layout with the robot at home. 1 enters `close` at the end of `pick_descend` with the hand open. 2 enters `swing` at the end of `close` while holding the closed door. 3 is the first crossing of approximately 20° during `swing`, while still grasped. 4 enters `open` at the end of `swing` while holding the pull at approximately 45°. These are the expert's actual phase names. There is no lift or carry phase.

**Imagination shaping.** Use the moving pull's grasp pose for reaching. Pay reaching to an open hand or a jaw grasp on the pull. While held, pay the hinge-distance kernel for progress toward the expert endpoint. Gate the early-open command cost on being held short of the opening threshold. Once open, retire reaching and reward jaw opening, stillness and clearance from the entire cabinet so a policy can back away while the hinge settles. The 40° acceptance threshold and the 45° swing target play different roles. Use the shared straight-through gates and ten-step success hold.

The articulated MDP requires the jaws to straddle the vertical bar, with one pad per jaw within 1 mm of it and opening within 2 mm of its 14.98 mm width. Release tests all 12 moving gripper colliders against the whole cabinet subtree. The four door-frame boxes and all three pull boxes share face normals. Each finger hull is projected once onto those normals and tested against each box's individual extents, including the upper and lower pull returns. For both hinge tasks, opening by 2 mm beyond the grasp width earns the full 0.2 opening reward. Once the hinge meets the angle and speed criteria, whole-fixture clearance earns up to an additional 0.05, increasing linearly from 1 mm to 21 mm. [WP4b measurements](work_log.md#2026-12-10-jst--wp4b-articulated-mdp-prototypes)

## Validation log · 2026-12-10 JST

Design revision `37ef477`, CLab-kuka `d3ebeeb`, one RTX 4090. Captured 32 worlds per task with the unmodified absolute `imp` expert, distinct layout/variation seeds 0–31, `expert.vary(1.0, seeds)`, and no cameras. Ran each task to its full native horizon, including all steps after its first successful hold. Each row pairs post-action state with that same step's native predicate, expert callback and sensor outputs. Replayed the frozen tensors independently. Grasp positions use Euclidean distance and rotations use the relative SO(3) angle computed in float64.

| Task | World-steps | Max grasp position (m) | Max grasp rotation (rad) | Max goal position (m) | Exact condition mismatches | Native / surrogate episodes with ten-step hold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Box in bin | 12,800 | 0 | 5.13e−7 | 0 | 0 | 32 / 32 |
| Banana | 20,480 | 6.19e−8 | 5.49e−7 | 8.70e−8 | 0 | 32 / 32 |
| Shelf place | 12,800 | 6.14e−8 | 4.91e−7 | 1.49e−8 | 0 | 32 / 32 |
| Knob turn | 12,160 | 1.49e−8 | 6.11e−7 | angular goal below | 0 | 32 / 32 |
| Door open | 12,800 | 1.23e−7 | 5.47e−7 | 8.56e−8 | 0 | 32 / 32 |

The table reports float32 CPU replay against the native CUDA references. The knob body frame differed by up to 1.49e−8 m and 2.49e−7 rad. Its stripe collider differed by 6.32e−8 m and 2.54e−7 rad. The world goal unit-vector component error was 2.40e−7, target hinge angle error 1.07e−6 rad, and slip-corrected turn error 1.19e−6 rad. The door pull bar differed by 1.23e−7 m and 2.10e−7 rad; its goal pose differed by 2.78e−7 rad in orientation and the target hinge angle by 5.96e−8 rad. Maximum transport errors were 4.53e−6 for the knob and 5.96e−8 for the door.

Independent CUDA replay gave the same confusion counts and zero mismatches across all 364,160 exact Boolean comparisons. Its largest pose errors were 1.34e−7 m and 5.13e−7 rad. On CUDA the knob goal, signed turn and transport each had a maximum absolute error of zero.

Each confusion entry counts world-steps. “Both true” and “both false” give the denominators for interpreting the two disagreement columns. The combined candidate uses all exact and approximate conditions together, before the ten-step hold.

| Task | Condition | Both true | Surrogate only | Native only | Both false |
| --- | --- | ---: | ---: | ---: | ---: |
| `box_in_bin` | released | 7,702 | 0 | 42 | 5,056 |
| `box_in_bin` | supported | 4,349 | 45 | 0 | 8,406 |
| `box_in_bin` | candidate | 4,255 | 0 | 0 | 8,545 |
| `banana` | released | 15,182 | 0 | 256 | 5,042 |
| `banana` | supported | 12,012 | 3 | 21 | 8,444 |
| `banana` | candidate | 11,757 | 0 | 21 | 8,702 |
| `shelf_place` | released | 7,476 | 0 | 234 | 5,090 |
| `shelf_place` | supported | 4,082 | 36 | 0 | 8,682 |
| `shelf_place` | candidate | 3,817 | 0 | 25 | 8,958 |
| `knob_turn` | released | 8,172 | 0 | 32 | 3,956 |
| `knob_turn` | candidate | 4,927 | 0 | 32 | 7,201 |
| `door_open` | released | 9,950 | 0 | 316 | 2,534 |
| `door_open` | candidate | 6,501 | 0 | 32 | 6,267 |

The combined surrogate added zero candidate steps across these expert traces. It missed 110 native-positive candidate steps across the five tasks. For the knob, each world had one native-released sample immediately after contact ended before the 1 mm proxy passed. On the shelf, the held bowl's tilt and the wall hull enclosures distinguish the release region used for shaping from the stricter final candidate. These counts characterize expert trajectories. Other policies can also put the wrist or another unmodelled robot link in contact with the object.

Run from the branch root. Capture writes post-action tensors under `runs/wpd/`.

```bash
mkdir -p runs/wpd
for task in box_in_bin banana shelf_place knob_turn door_open; do
  uv run python tests/test_task_geometry.py capture "$task" --worlds 32 --first-seed 0 --out "runs/wpd/$task.pt" || exit 1
done
uv run python tests/test_task_geometry.py compare runs/wpd/{box_in_bin,banana,shelf_place,knob_turn,door_open}.pt
uv run pytest -q tests/test_task_geometry.py
```

In the prototype, eight tests passed on CPU and eight on CUDA, covering float32 gradients for random and degenerate inputs, jaw symmetry, exact hinge boundaries, separating axes and reuse of cached collider tensors after inference.
