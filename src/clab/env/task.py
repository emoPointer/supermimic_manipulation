"""The `Task` record every task module exports, and the small state helpers tasks are written with.

Owns the task binding (`Task`), the contact sensors between entity subtrees (`contact_sensor`, `robot_touches`),
writing a prop's pose (`write_state`, `yaw_quaternion`, `rotation_z`), the suite's "at rest" rule (`at_rest`) and
per-episode task state kept on the env (`task_state`, `select`). It does not sample layouts (env.placement), build
the env (env.make) or know any task (clab.tasks).

    from clab.env.task import Task, at_rest, contact_sensor, robot_touches
    TASK = Task(name="box_in_bin", horizon_s=20.0, instruction="Put the red box into the yellow bin", ...)

Frames and units: base frame (iiwa_link_0 = the MuJoCo world in every parallel world), metres, radians, wxyz
quaternions; tensors are batched over worlds (N, ...).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
from mjlab.sensor import ContactMatch, ContactSensorCfg

REST_LINEAR = 0.01  # [m/s] a free prop at rest moves slower than this ...
REST_ANGULAR = 0.1  # [rad/s] ... and turns slower than this


@dataclass
class Task:
    """One task's binding. `instruction` is the sentence a language-conditioned policy gets (exactly the training
    data's string). `randomize(env, ids, generator)` writes prop states for those worlds. `objects` are entities
    that get a robot contact sensor (`robot_touches`). `success(env)` is the per-step physical predicate, called
    exactly once per completed policy step (it may keep state), and `expert(env)` builds the scripted expert.
    `sensors` adds task contact sensors. `success_terms(env)`, where a task has one, returns the named conditions
    whose conjunction is `success`, for evaluation diagnostics. `episode_info(env)`, where a task has one, returns
    per-world reset facts (name -> (N,) tensor) that collection adds to each episode's start record. `tier` (easy,
    medium, hard) is filled in by `clab.tasks.load_task` from the registry's table."""

    name: str
    horizon_s: float
    instruction: str
    entities: Callable[[], dict]
    randomize: Callable
    success: Callable
    expert: Callable
    objects: tuple[str, ...] = ()
    sensors: tuple = ()
    nconmax: int = 256
    njmax: int = 1024
    success_terms: Callable | None = None
    episode_info: Callable | None = None
    tier: str = ""


def contact_sensor(name, first, second, *, fields=("found",), reduce="none", num_slots=1) -> ContactSensorCfg:
    """Contacts between two (entity, root body) subtrees."""
    entity_a, body_a = first
    entity_b, body_b = second
    return ContactSensorCfg(name=name, primary=ContactMatch(mode="subtree", pattern=body_a, entity=entity_a),
                            secondary=ContactMatch(mode="subtree", pattern=body_b, entity=entity_b), fields=fields,
                            reduce=reduce, num_slots=num_slots)


def robot_touches(env, entity: str) -> torch.Tensor:
    """Worlds where any robot geom touches the entity's subtree."""
    return env.scene[f"robot_{entity}"].data.found.flatten(1).sum(1) > 0


def at_rest(data) -> torch.Tensor:
    """Worlds (N,) where a free prop (its entity `data`) moves at most REST_LINEAR and turns at most REST_ANGULAR."""
    return (data.root_link_lin_vel_w.norm(dim=-1) <= REST_LINEAR) & (data.root_link_ang_vel_w.norm(dim=-1) <= REST_ANGULAR)


def write_state(env, entity: str, ids, position, quaternion) -> None:
    """Pose a prop's root: a free body at rest, or a mocap fixture."""
    item = env.scene[entity]
    pose = torch.cat((position, quaternion), -1)
    if item.is_fixed_base:
        item.write_mocap_pose_to_sim(pose, env_ids=ids)
    else:
        item.write_root_state_to_sim(torch.cat((pose, torch.zeros_like(pose[..., :6])), -1), env_ids=ids)


def yaw_quaternion(yaw: torch.Tensor) -> torch.Tensor:
    """wxyz quaternions (N, 4) of rotations by `yaw` (N,) [rad] about z."""
    half = yaw / 2
    zero = torch.zeros_like(half)
    return torch.stack((half.cos(), zero, zero, half.sin()), -1)


def rotation_z(yaw: torch.Tensor) -> torch.Tensor:
    """Rotation matrices (N, 3, 3) by `yaw` (N,) [rad] about z."""
    c, s = yaw.cos(), yaw.sin()
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, -s, zero, s, c, zero, zero, zero, one), -1).reshape(-1, 3, 3)


def task_state(env, key: str, make: Callable):
    """A task's own per-world state on the env (round counters, milestone machines): `make()` on first use."""
    if key not in env.extras:
        env.extras[key] = make()
    return env.extras[key]


def select(values: list, index: torch.Tensor) -> torch.Tensor:
    """Per world, the entry of `values` (a list of (N, ...) tensors) that its `index` (N,) names."""
    stacked = torch.stack(values, 1)
    return stacked[torch.arange(stacked.shape[0], device=stacked.device), index]
