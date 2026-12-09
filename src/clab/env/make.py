"""The environment of a task: the cell, the task's props, absolute Cartesian actions, a seeded task reset.

Owns `make_env`, the seeded reset event, `reset_batch`, `reset_episodes`, camera image access and the
success hold. Experts and policies read the simulator directly.

    from clab.env.make import camera_images, make_env, reset_episodes
    env = make_env(load_task("square"), num_envs=8, device="cuda:0", cameras=True, controller="imp")
    reset_episodes(env, list(range(8)))
    rgb = camera_images(env)["env_camera"]        # (8, 180, 320, 3) uint8

World = iiwa_link_0 in every parallel world (the robot is not offset per world), so poses are never shifted by
env origins; metres, radians. Actions are absolute TCP targets in that frame (x, y, z, rotation vector, gripper).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.sensor import CameraSensor

from clab.cell import names as D
from clab.cell.control import (
    DECIMATION,
    POLICY_DT,
    imp_action_cfg,
    imp_robot_cfg,
    osc_action_cfg,
    sim_cfg,
)
from clab.cell.scene import make_scene_cfg
from clab.env.task import Task, contact_sensor

SUCCESS_HOLD_S = 0.5  # the suite's rule: 10 consecutive 20 Hz checks
# Per-env state lives in env.extras under these keys; read it through the accessors below. The names are kept:
# the metadata of published datasets describes seeded replay by "kuka_episode_seeds".
EPISODE_SEEDS = "kuka_episode_seeds"  # (N,) per-world episode seeds of the next reset (reset_episodes)
GENERATOR = "kuka_generator"  # the batch's layout generator otherwise (reset_batch)


def _reset(env, env_ids, task: Task, seed: int):
    robot = env.scene["robot"]
    robot.write_joint_state_to_sim(robot.data.default_joint_pos[env_ids], robot.data.default_joint_vel[env_ids],
                                   env_ids=env_ids)
    seeds = env.extras.get(EPISODE_SEEDS)
    if seeds is not None:  # one generator per world: its layout depends on its own seed only
        for world in torch.as_tensor(env_ids, device=env.device).flatten().tolist():
            task.randomize(env, torch.tensor([world], device=env.device),
                           torch.Generator(env.device).manual_seed(int(seeds[world])))
        return
    if env.extras.get(GENERATOR) is None:
        env.extras[GENERATOR] = torch.Generator(env.device).manual_seed(seed)
    task.randomize(env, env_ids, env.extras[GENERATOR])


def reset_batch(env, seed):
    """Reset every world from one seed. Resets the explicit task generator too; env.reset(seed) alone does not
    do that."""
    env.extras[GENERATOR] = torch.Generator(env.device).manual_seed(seed)
    env.reset(seed=seed)


def reset_episodes(env, seeds):
    """Reset every world to its own episode seed (its layout depends on that seed alone, see _reset); spare
    worlds of a short batch repeat the last seed. Returns the padded per-world seeds (Expert.vary takes them)."""
    padded = seeds + seeds[-1:] * (env.num_envs - len(seeds))  # spare worlds idle
    env.extras[EPISODE_SEEDS] = torch.tensor(padded, device=env.device)
    env.reset(seed=seeds[0])
    return padded


def make_env(task: Task, *, num_envs: int, device: str, seed: int = 0, cameras: bool = False, width=320,
             height=180, render_mode=None, controller: str = "imp") -> ManagerBasedRlEnv:
    """Absolute Cartesian actions in the base frame with joint impedance (imp) or operational space control (osc).
    Set cameras=True for the wrist, environment and overview images."""
    if controller not in ("osc", "imp"):
        raise ValueError("controller must be osc or imp")
    scene = make_scene_cfg(num_envs=num_envs, width=width, height=height, joint_pos=np.radians(D.HOME_POSE_DEG),
                           actuation="torque", cameras=cameras)
    if controller == "imp":
        scene = replace(scene, entities={**scene.entities, "robot": imp_robot_cfg(scene.entities["robot"])})
    robot = ("robot", D.ROOT_BODY)
    entities = task.entities()
    touches = tuple(contact_sensor(f"robot_{name}", robot, (name, _root_body(entities[name])))
                    for name in task.objects)
    scene = replace(scene, entities={**scene.entities, **entities}, sensors=(*scene.sensors, *touches, *task.sensors))
    cfg = ManagerBasedRlEnvCfg(
        scene=scene,
        observations={},
        actions={"arm": (imp_action_cfg if controller == "imp" else osc_action_cfg)(input_mode="absolute")},
        events={"reset": EventTermCfg(func=_reset, mode="reset", params=dict(task=task, seed=seed))},
        rewards={},
        terminations={},
        sim=sim_cfg(nconmax=task.nconmax, njmax=task.njmax),
        decimation=DECIMATION,
        episode_length_s=task.horizon_s + 10.0,
    )
    return ManagerBasedRlEnv(cfg, device=device, render_mode=render_mode)


def camera_images(env) -> dict[str, torch.Tensor]:
    """Camera name -> (num_envs, H, W, 3) uint8 as of the last step."""
    return {name: s.data.rgb for name, s in env.scene.sensors.items() if isinstance(s, CameraSensor)}


def _root_body(entity_cfg) -> str:
    """Name of a prop's root body."""
    return entity_cfg.spec_fn().worldbody.first_body().name


def success_steps() -> int:
    return round(SUCCESS_HOLD_S / POLICY_DT)
