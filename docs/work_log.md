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
