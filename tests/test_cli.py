"""Exercise the KUKA command help and the printed task inventory without a simulator.

    pytest tests/test_cli.py
"""

import pytest

from clab.cli import main
from clab.tasks import TASKS


@pytest.mark.parametrize("command", ["tasks", "expert"])
def test_help(command, capsys):
    with pytest.raises(SystemExit) as exit_info:
        main([command, "--help"])
    assert exit_info.value.code == 0 and "usage: clab" in capsys.readouterr().out


def test_tasks_lists_the_suite(capsys):
    main(["tasks"])
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines if line.startswith("  ")] == list(TASKS)
    assert "  square         20.0 s  Put the green square nut onto the red peg" in lines


def test_expert_seed_batches_and_success_hold(monkeypatch, capsys):
    from unittest.mock import Mock

    import torch

    import clab.cli
    from clab.cell import workspace
    from clab.control import actions
    from clab.env import make

    env = Mock(device="cpu", num_envs=2, extras={})
    seeds_at_reset = []

    def reset(seed):
        seeds_at_reset.append(env.extras[make.EPISODE_SEEDS].tolist())
        env.step.reset_mock()

    env.reset.side_effect = reset
    monkeypatch.setattr(make, "make_env", lambda *args, **kwargs: env)
    arm = Mock()
    arm.joint_state.return_value = (None, None)
    arm.tcp_pose.return_value = (None, None)
    monkeypatch.setattr(actions, "arm_term", lambda _: arm)
    clearance = Mock()
    clearance.margins.return_value = tuple(torch.full((2,), value) for value in [0.3, 0.2, 0.1])
    monkeypatch.setattr(workspace, "ArmClearance", lambda _: clearance)

    def success(env):
        # Even seeds succeed for ten steps, odd seeds for nine; both are false at the horizon.
        return env.step.call_count <= 10 - env.extras[make.EPISODE_SEEDS] % 2

    task = Mock(horizon_s=11 * make.POLICY_DT, success=Mock(side_effect=success))
    monkeypatch.setattr(clab.cli, "load_task", lambda _: task)
    main(["expert", "box_in_bin", "--seeds", "4", "6", "--num-envs", "2", "--device", "cpu"])

    assert seeds_at_reset == [[4, 5], [6, 6]]
    assert task.success.call_count == 2 * 11
    env.close.assert_called_once()
    assert capsys.readouterr().out.splitlines() == [
        f"seed={seed} success={ok} min_tcp_m=0.300000 min_body_floor_m=0.200000 "
        "min_finger_floor_m=0.100000" for seed, ok in [(4, 1), (5, 0), (6, 1)]
    ]
