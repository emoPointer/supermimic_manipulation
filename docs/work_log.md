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
