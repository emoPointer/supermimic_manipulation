# CLab KUKA simulation core

The simulator and scripted experts come from `emoPointer/CLab`, branch `kuka-benchmark`,
commit `d3ebeebba22d80ebd3704b771d8871905f7f08ff`. CLab's BSD-3-Clause notice is
in `LICENCE.CLab`. The iiwa and 2F-85 models carry their own licence files under
`cell/assets/`. [Upstream source at this commit](https://github.com/emoPointer/CLab/tree/d3ebeebba22d80ebd3704b771d8871905f7f08ff)

## Vendored paths

Paths below are relative to `src/clab/` in both repositories.

| Path | Contents |
| --- | --- |
| `camera.py`, `cell/` | Camera transforms, cell presets, MuJoCo models, layout, dynamics and robot and fixture assets. Both hand-eye calibrations locate hardware in the compiled scene. The two ChArUco board PDFs and their JSON descriptions are offline calibration tools and were omitted. |
| `control/` | Arm kinematics, impedance and OSC controllers, cabinet model and action terms. |
| `env/{__init__,task,placement,parts,make}.py` | Task record, layout sampler, part geometry, sim environment construction and seeded resets. |
| `expert.py` | Scripted expert, phases and skills. |
| `tasks/` | All 15 task packages with their committed assets, including `square/geometry.py`. The tier table and loader are upstream's. CAD generators and the registry's `build_assets` function were omitted. |
| `eval/{__init__,dynamics}.py` | Per-episode dynamics randomization. |

## Local hooks

- `ImpedanceController.step` passes its Jacobian to a reduced
  `torch.linalg.svd(full_matrices=False)` through `clab.cuda_graphs.graph_break`.
  Outside capture this calls the same SVD directly.
- `ImpCartesianActionCfg.dtype` defaults to `torch.float64`. The impedance action
  term, `ImpedanceController`, `Arm64`, cabinet and workspace guard use this precision
  for the upstream float64 conversions, constants and buffers. Training can select
  `imp_action_cfg(dtype=torch.float32)`. Simulator state and the exposed TCP observations
  retain their native precision.
- `env.make.make_env` constructs the sim domain. Gaussian compositing, asset downloads,
  visual randomization and evaluation jitter were removed with their arguments and accessors.
  The camera flag defaults to false. `cell.scene.make_scene_cfg` installs its three image
  sensors when requested. The two calibrated camera frames, the D455 stand, fixtures
  and task contact sensors remain in the headless model.

## Pending (WP2)

The retained algorithms still contain two imports from the deleted ARX registry.

| Caller | Unresolved import | Use |
| --- | --- | --- |
| `algorithms/ppo/runner.py`, `ClabPpoRunner.__init__` | `from clab.tasks.registry import load_task` | Constructs the imagined-reward adapter. |
| `algorithms/ppo/train.py`, `train` | `from clab.tasks.registry import register_mjlab_tasks` | Registers the old training tasks with mjlab. |

Training also relies on the old task object's adapter and environment factory methods.
WP2 will connect those callers to the KUKA RL layer. To inspect the original ARX
implementation, use `git show main:<path>`.
