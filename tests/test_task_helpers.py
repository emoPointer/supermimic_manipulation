"""The small helpers tasks and experts are written with: rotations, the at-rest rule, per-world selection, state.

Covers clab.env.task (rotation_z, yaw_quaternion, at_rest, select, task_state), clab.expert's pure pose helpers
and go_home / fixed_pose (documented authoring API without a caller in the suite), and the stop exception's
contract. CPU tensors only; no env.

    pytest tests/test_task_helpers.py
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.control.actions import STOP_PREFIX, ImpedanceStop
from clab.env.task import (
    REST_ANGULAR,
    REST_LINEAR,
    at_rest,
    rotation_z,
    select,
    task_state,
    yaw_quaternion,
)
from clab.expert import HOME_ROTATION, Phase, fixed_pose, fold_yaw, go_home, planar_yaw, top_down


def test_rotation_z_matches_the_quaternion():
    yaw = torch.tensor([0.0, 0.3, -2.0, math.pi])
    rotation = rotation_z(yaw)
    assert rotation.shape == (4, 3, 3)
    assert torch.allclose(rotation, matrix_from_quat(yaw_quaternion(yaw)), atol=1e-6)
    assert torch.allclose(planar_yaw(rotation[:3]), yaw[:3], atol=1e-6)


def test_top_down_is_home_at_zero_yaw():
    assert torch.equal(top_down(torch.zeros(2)), torch.tensor(HOME_ROTATION).expand(2, 3, 3))
    assert torch.allclose(top_down(torch.tensor([0.7]))[0, :, 2], torch.tensor([0.0, 0.0, -1.0]))  # tool z down


def test_fold_yaw_wraps_into_half_a_period():
    folded = fold_yaw(torch.tensor([0.0, 1.6, -1.6, 3.0]), math.pi)
    assert torch.allclose(folded, torch.tensor([0.0, 1.6 - math.pi, math.pi - 1.6, 3.0 - math.pi]), atol=1e-6)


def test_at_rest_thresholds_are_inclusive():
    data = SimpleNamespace(
        root_link_lin_vel_w=torch.tensor([[REST_LINEAR, 0, 0], [0.011, 0, 0], [0, 0, 0]]),
        root_link_ang_vel_w=torch.tensor([[0, REST_ANGULAR, 0], [0, 0, 0], [0, 0.11, 0]]))
    assert at_rest(data).tolist() == [True, False, False]
    assert (REST_LINEAR, REST_ANGULAR) == (0.01, 0.1)  # the suite's rule; published successes depend on it


def test_select_picks_each_worlds_entry():
    values = [torch.full((3, 2), float(k)) for k in range(4)]
    assert select(values, torch.tensor([2, 0, 3])).tolist() == [[2.0, 2.0], [0.0, 0.0], [3.0, 3.0]]


def test_task_state_is_made_once():
    env, made = SimpleNamespace(extras={}), []
    first = task_state(env, "key", lambda: made.append(1) or torch.zeros(2))
    first[0] = 5
    assert task_state(env, "key", lambda: made.append(1) or torch.zeros(2)) is first and len(made) == 1


def test_go_home_holds_the_fixed_home_pose():
    phase = go_home()
    assert isinstance(phase, Phase) and phase.name == "home" and phase.travel == 0.05
    position, rotation = phase.target(SimpleNamespace(device="cpu", num_envs=3))
    assert position.shape == (3, 3) and rotation.shape == (3, 3, 3)
    assert torch.allclose(position[1], torch.tensor([0.425, 0.0, 0.208]))
    assert torch.equal(rotation[2], torch.tensor(HOME_ROTATION))
    position, _ = fixed_pose(torch.tensor([0.5, 0.1, 0.2]), HOME_ROTATION)(SimpleNamespace(device="cpu", num_envs=2))
    assert torch.equal(position, torch.tensor([[0.5, 0.1, 0.2]] * 2))


def test_impedance_stop_keeps_its_message_prefix():
    stop = ImpedanceStop(f"{STOP_PREFIX} workspace guard, minimum margin -0.001000 m")
    assert isinstance(stop, RuntimeError) and str(stop).startswith("Impedance RUN stopped:")
