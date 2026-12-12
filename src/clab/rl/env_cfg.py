"""Compose native KUKA physics, reset banks and state-based policy signals.

Build `ManagerBasedRlEnv(make_train_env_cfg("box_in_bin", 8), device="cpu")`.
Set play=True for nominal dynamics, clean observations and per-world hard stops.
Arm commands are relative TCP deltas in iiwa_link_0 (metres and radians after
scaling). The environment and SuperMimic scale continuous reward weights by the
50 ms policy step; native success pays a one-time +10 event.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.recorder_manager import RecorderTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.noise.noise_cfg import UniformNoiseCfg

from clab.cell import names
from clab.cell.control import DECIMATION, POLICY_DT, imp_action_cfg, imp_robot_cfg, sim_cfg
from clab.cell.scene import make_scene_cfg
from clab.cell.workspace import TABLE_Z
from clab.env.make import _root_body
from clab.env.task import contact_sensor
from clab.rl import terms
from clab.rl.adapter import install_capture
from clab.rl.control import TrainImpActionCfg
from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.randomization import randomize_dynamics
from clab.rl.resets import ResetFromBank, maintain_layout_pool, prepare_layout_pool
from clab.rl.tasks import TASK_BINDINGS
from clab.rl.tasks.color_sort import binding as color_sort_binding
from clab.rl.tasks.cup_stack import binding as cup_stack_binding
from clab.rl.tasks.drawer import binding as drawer_binding
from clab.rl.tasks.gear_mesh import binding as gear_mesh_binding
from clab.rl.tasks.hook_pull import binding as hook_pull_binding
from clab.rl.tasks.mug_hang import binding as mug_hang_binding
from clab.rl.tasks.shape_sorter import binding as shape_sorter_binding
from clab.rl.tasks.square import binding as square_binding
from clab.rl.tasks.sweep import binding as sweep_binding
from clab.rl.tasks.tee_place import binding as tee_place_binding
from clab.tasks import load_task

# Per-world contact records and constraint rows during training.
_CONTACT_CAPACITY = {
    "cup_stack": cup_stack_binding.CONTACT_CAPACITY,
    "box_in_bin": (48, 168),
    "banana": (40, 160),
    "door_open": (48, 176),
    "shelf_place": (112, 360),
    "knob_turn": (28, 120),
    "square": square_binding.CONTACT_CAPACITY,
    "sweep": sweep_binding.CONTACT_CAPACITY,
    "mug_hang": mug_hang_binding.CONTACT_CAPACITY,
    "drawer": drawer_binding.CONTACT_CAPACITY,
    "color_sort": color_sort_binding.CONTACT_CAPACITY,
    "shape_sorter": shape_sorter_binding.CONTACT_CAPACITY,
    "hook_pull": hook_pull_binding.CONTACT_CAPACITY,
    "tee_place": tee_place_binding.CONTACT_CAPACITY,
    "gear_mesh": gear_mesh_binding.CONTACT_CAPACITY,
}


def collection_sim_cfg(task):
    """Size the training contact/constraint workspaces, keeping the native physics preset."""
    contacts, constraints = _CONTACT_CAPACITY[task.name]
    cfg = sim_cfg(nconmax=contacts, njmax=constraints)
    if task.name in ("shelf_place", "mug_hang", "gear_mesh", "cup_stack", "shape_sorter"):
        # Compound colliders and multi-piece mesh hulls can exceed the default 64 matches.
        cfg.contact_sensor_maxmatch = task.nconmax
    return cfg


def collection_startup_scene(task, scene):
    """Separate props whose overlapping origins exceed the rollout budget before reset."""
    if task.name == "color_sort":
        from clab.tasks.color_sort.task import COLORS, CUBE_HALF

        def separate(spec):
            scene.spec_fn(spec)
            for color, y in zip(COLORS, (-0.18, 0.0, 0.18), strict=True):
                spec.body(f"tray_{color}/tray_{color}").pos = (0.6, y, TABLE_Z)
                spec.body(f"cube_{color}/cube_{color}").pos = (0.4, y, TABLE_Z + CUBE_HALF)

        return replace(scene, spec_fn=separate)

    fixture_z, movable_z = TABLE_Z, TABLE_Z + 0.0005
    if task.name == "shape_sorter":
        from clab.tasks.shape_sorter.task import HALF_HEIGHT, SHAPES

        def separate(spec):
            scene.spec_fn(spec)
            spec.body("base/base").pos = (0.55, 0.0, fixture_z)
            for name, y in zip(SHAPES, (-0.25, -0.16, 0.16, 0.25), strict=True):
                spec.body(f"{name}/{name}").pos = (0.55, y, movable_z + HALF_HEIGHT)

        return replace(scene, spec_fn=separate)
    if task.name == "sweep":
        from clab.tasks.sweep.task import CUBE_HALF

        def separate(spec):
            scene.spec_fn(spec)
            spec.body("broom/broom").pos = (0.55, -0.20, movable_z)
            for i, name in enumerate(task.objects):
                spec.body(f"{name}/{name}").pos = (0.55, 0.10 * i, movable_z + CUBE_HALF)

        return replace(scene, spec_fn=separate)
    if task.name == "banana":
        fixture, movable = "plate", "banana"
    elif task.name == "shelf_place":
        fixture, movable = "shelf", "bowl"
    elif task.name == "gear_mesh":
        fixture, movable = "gear_base", "gear"
    elif task.name == "mug_hang":
        from clab.tasks.mug_hang.task import MUG_BOTTOM_OFFSET, TREE_BOTTOM_OFFSET

        fixture, movable = "tree", "mug"
        fixture_z -= TREE_BOTTOM_OFFSET
        movable_z -= MUG_BOTTOM_OFFSET
    else:
        return scene

    def configure(spec):
        scene.spec_fn(spec)
        # Graph warmup steps qpos0 before the first randomized task layout.
        spec.body(f"{fixture}/{fixture}").pos = (0.55, 0.15, fixture_z)
        spec.body(f"{movable}/{movable}").pos = (0.55, -0.20, movable_z)

    return replace(scene, spec_fn=configure)


def _workspace_cost(env):
    margins = env.action_manager.get_term("arm").policy_workspace_margins()
    return torch.relu(1 - margins / 0.03).square().sum(-1)


def make_train_env_cfg(
    task_name: str,
    num_envs: int = 1,
    bank: str | Path | None = None,
    play: bool = False,
    *,
    seed: int = 0,
    forced_category=None,
    episode_seeds=None,
    latency_steps: tuple[int, ...] = (0,),
) -> ManagerBasedRlEnvCfg:
    """Build a KUKA task, using native category zero when no bank is given.

    Each episode draws uniformly from `latency_steps` in units of 50 ms.
    """
    task = load_task(task_name)
    if task.name not in TASK_BINDINGS:
        raise ValueError(f"No SuperMimic training environment defined for {task.name}")
    scene = make_scene_cfg(
        num_envs=num_envs, joint_pos=np.radians(names.HOME_POSE_DEG), actuation="torque"
    )
    sim = collection_sim_cfg(task)
    if play and task.name in (
        "square", "mug_hang", "drawer", "tee_place", "gear_mesh", "hook_pull", "sweep",
        "color_sort", "cup_stack", "shape_sorter",
    ):
        # Keep the native startup poses and the budgets that accommodate them.
        sim.nconmax, sim.njmax = task.nconmax, task.njmax
    else:
        scene = collection_startup_scene(task, scene)
    props = task.entities()
    sensors = [
        contact_sensor(f"robot_{name}", ("robot", names.ROOT_BODY), (name, _root_body(props[name])))
        for name in task.objects
    ]
    measurements = TASK_BINDINGS[task_name].measurements
    sensors.extend(measurements.sensors())
    scene = replace(
        scene,
        entities={**scene.entities, "robot": imp_robot_cfg(scene.entities["robot"]), **props},
        sensors=(*sensors, *task.sensors),
    )

    mode, dtype = ("terminate", torch.float64) if play else ("log", torch.float32)
    action = TrainImpActionCfg(
        **vars(imp_action_cfg(input_mode="relative", dtype=dtype)),
        stop_mode=mode,
        latency_steps=latency_steps,
    )
    reset = EventTermCfg(
        func=ResetFromBank,
        mode="reset",
        params=dict(
            task=task,
            bank_path=bank,
            category=forced_category,
            seed=seed,
            episode_seeds=episode_seeds,
        ),
    )
    events = {"reset_from_bank": reset}
    if not play:
        events["dynamics"] = EventTermCfg(
            func=randomize_dynamics, mode="startup", params={"seed": seed}
        )
    events["prepare_layout_pool"] = EventTermCfg(func=prepare_layout_pool, mode="startup")
    events["maintain_layout_pool"] = EventTermCfg(func=maintain_layout_pool, mode="step")
    amplitude = measurements.noise
    frame = ObservationTermCfg(
        func=terms.actor_observation,
        params={"task_name": task.name},
        history_length=5,
        noise=UniformNoiseCfg(n_min=tuple(-x for x in amplitude), n_max=amplitude),
    )
    cfg = ManagerBasedRlEnvCfg(
        seed=seed,
        scene=scene,
        actions={"arm": action},
        events=events,
        observations={
            "actor": ObservationGroupCfg(terms={"frame": frame}, enable_corruption=not play),
            "critic": ObservationGroupCfg(
                terms={
                    "features": ObservationTermCfg(
                        func=terms.critic_observation, params={"task_name": task.name}
                    )
                }
            ),
        },
        rewards={
            "action_l2": RewardTermCfg(func=terms.action_l2, weight=-1e-4),
            "action_rate": RewardTermCfg(func=terms.action_rate, weight=-1e-3),
            "joint_vel": RewardTermCfg(func=terms.joint_vel, weight=-1e-2),
            "reaching": RewardTermCfg(
                func=terms.reaching, params={"task_name": task.name}, weight=0.2
            ),
            "transport": RewardTermCfg(
                func=terms.transport, params={"task_name": task.name}, weight=0.2
            ),
            "success": RewardTermCfg(func=terms.success_reward, weight=10.0 / POLICY_DT),
            "workspace": RewardTermCfg(
                func=terms.workspace_cost if play else _workspace_cost, weight=-0.5
            ),
            "spring_load": RewardTermCfg(func=terms.spring_cost, weight=-0.5),
        },
        terminations={
            "success": TerminationTermCfg(
                func=terms.TrainingSuccess, params={"predicate": task.success}
            ),
            "impedance_stopped": TerminationTermCfg(func=terms.hard_stop),
            "nonfinite": TerminationTermCfg(func=terms.nonfinite),
            "time_out": TerminationTermCfg(func=terms.expired, time_out=True),
        },
        recorders={"episode": RecorderTermCfg(func=terms.EpisodeOutcomes)},
        sim=sim,
        decimation=DECIMATION,
        episode_length_s=task.horizon_s,
        scale_rewards_by_dt=True,
        is_finite_horizon=False,
        auto_reset=True,
    )
    if not play and issubclass(measurements, FreeObjectMeasurements):
        entity = ("hook", "cube") if task.name == "hook_pull" else measurements.entities[0]
        if task.name in ("color_sort", "cup_stack"):
            entity = task.objects
        elif task.name == "shape_sorter":
            from clab.tasks.shape_sorter.task import SHAPES

            entity = SHAPES
        cfg.terminations["object_fell"] = TerminationTermCfg(
            func=terms.object_fell, params={"entity_name": entity}, time_out=True
        )
        if task.name == "sweep":
            for name in task.objects:
                cfg.terminations[f"{name}_fell"] = TerminationTermCfg(
                    func=terms.object_fell, params={"entity_name": name}, time_out=True
                )
    install_capture(cfg)
    if task.name == "drawer":
        drawer_binding.configure_drawer(cfg)
    return cfg
