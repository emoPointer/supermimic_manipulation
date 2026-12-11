"""Check seeded live and bank starts through the training env's reset sequence on CPU.

Run `pytest tests/test_rl_resets.py`. A temporary bank holds two native layouts
in iiwa_link_0 (SI, wxyz), with distinct gripper settings to trace each row.
"""

from types import SimpleNamespace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.cell.names import HOME_POSE_DEG
from clab.control.actions import arm_term
from clab.env.make import EPISODE_SEEDS, make_env, reset_episodes
from clab.rl.reset_categories import categories_for
from clab.rl.resets import ResetFromBank, snapshot
from clab.tasks import load_task


def test_bank_controller_and_timing_must_match(tmp_path):
    env = SimpleNamespace(device="cpu", physics_dt=0.001, step_dt=0.05)
    path = tmp_path / "bank.pt"
    torch.save({"task": "box_in_bin", "meta": {"controller": "osc", "physics_dt": 0.001, "policy_dt": 0.05}}, path)
    cfg = SimpleNamespace(params={"bank_path": path, "task": load_task("box_in_bin")})
    with pytest.raises(ValueError, match="expected task/controller/dt"):
        ResetFromBank(cfg, env)


def test_live_bank_and_partial_resets(tmp_path):
    from clab.rl.env_cfg import make_train_env_cfg

    task = load_task("box_in_bin")
    native = make_env(task, num_envs=2, device="cpu")
    try:
        reset_episodes(native, [13, 21])
        rows = snapshot(native, torch.arange(2))
        rows["qvel"].fill_(1)  # Original velocities are recorded and discarded at restore.
        rows["gripper_goal"][1] = 0.8
        rows["gripper_target"][1] = 0.63
        categories = list(categories_for(task.name))
        bank = {
            "task": task.name,
            "categories": categories,
            "states": {name: rows for name in categories},
            "meta": {"controller": "imp", "physics_dt": native.physics_dt, "policy_dt": native.step_dt},
        }
        reset_episodes(native, [26, 9])
        reference = snapshot(native, torch.tensor([0]))
    finally:
        native.close()

    path = tmp_path / "bank.pt"
    torch.save(bank, path)
    cfg = make_train_env_cfg(task.name, num_envs=3, bank=path, play=True, forced_category=[0, 1, 2],
                             seed=7, episode_seeds=[26, 8])
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        assert env.extras[EPISODE_SEEDS].tolist() == [26, 8, 8]
        assert torch.equal(env.sim.data.qpos[2], rows["qpos"][0])
        reset_episodes(env, [26, 8, 9])
        arm = arm_term(env)
        categories = env.extras["reset_category"]
        assert categories.tolist() == [0, 1, 2]
        for key in ("qpos", "mocap_pos", "mocap_quat"):
            values = getattr(env.sim.data, key)
            assert torch.equal(values[[0]], reference[key])
            assert torch.equal(values[[1, 2]], rows[key])
        assert not env.sim.data.qvel[:].any()
        assert torch.equal(arm._gripper_target[1:], rows["gripper_target"])
        assert torch.equal(arm._gripper_goal[1:], rows["gripper_goal"])
        for history in (arm.raw_action, env.action_manager.action, env.action_manager.prev_action,
                        env.action_manager.prev_prev_action):
            assert history[1:, 6].tolist() == [1, -1]
        home = arm.controller.posture.new_tensor(HOME_POSE_DEG).deg2rad()
        torch.testing.assert_close(arm.controller.posture, home.expand(3, -1))
        q, _ = arm.joint_state()
        position, rotation = arm.controller.tcp_pose(q)
        torch.testing.assert_close(arm.controller.setpoint_position, position)
        torch.testing.assert_close(arm.controller.setpoint_rotation, rotation)

        params = env.event_manager.get_term_cfg("reset_from_bank").params
        params["category"][:] = [2, 0, 1]
        prior = env.sim.data.qpos[:].clone()
        env.reset(env_ids=torch.tensor([2, 0]))
        assert categories.tolist() == [2, 1, 1]
        assert torch.equal(env.sim.data.qpos[[2, 0]], rows["qpos"][[1, 0]])
        assert torch.equal(env.sim.data.qpos[1], prior[1])
        params["category"] = 0
        env.reset(env_ids=torch.tensor([0]))
        assert categories.tolist() == [0, 1, 1]
        assert torch.equal(env.sim.data.qpos[[0]], reference["qpos"])

        params["category"] = None
        env.reset(seed=42)
        first = categories.clone()
        env.reset(seed=42)
        assert torch.equal(categories, first)
        event = env.event_manager.get_term_cfg("reset_from_bank").func
        assert event.pool is None

        del env.extras[EPISODE_SEEDS]
        counts = torch.zeros(event.num_categories, dtype=torch.long)
        for _ in range(1000):
            event(env, torch.arange(env.num_envs), **params)
            counts += torch.bincount(categories, minlength=event.num_categories)
        # 3,000 independently drawn rows across six categories, including the live reset.
        assert len(counts) == 6
        assert ((counts - 500).abs() < 105).all()
    finally:
        env.close()


@pytest.mark.parametrize("task_name", ["box_in_bin", "banana", "shelf_place", "door_open", "knob_turn"])
def test_pooled_layouts_refill_with_native_states(monkeypatch, task_name):
    from clab.rl import resets

    # Two batches of four exercise the same native writer and rollover as the GPU pool.
    monkeypatch.setattr(resets, "_MIN_LAYOUT_BATCH", 4)
    task = load_task(task_name)
    env = make_env(task, num_envs=4, device="cpu")
    ids = torch.arange(4)
    keys = ("qpos", "mocap_pos", "mocap_quat")
    try:
        event = ResetFromBank(SimpleNamespace(params={"task": task}), env)
        original = {key: getattr(env.sim.data, key)[:].clone() for key in (*keys, "qvel")}
        event.prepare_pool(task, 19)
        for key, value in original.items():
            assert torch.equal(getattr(env.sim.data, key)[:], value)

        env.reset()
        generator = torch.Generator().manual_seed(19)
        expected = []
        for _ in range(2):
            task.randomize(env, ids, generator)
            rows = {key: getattr(env.sim.data, key)[:].clone() for key in keys}
            if task_name == "knob_turn":
                rows["knob_start_q"] = env.scene["knob"].data.joint_pos[:, 0].clone()
            expected.append(rows)
        assert any(not torch.equal(expected[0][key], expected[1][key]) for key in keys)
        expected = {key: torch.cat([batch[key] for batch in expected]) for key in expected[0]}

        partial = torch.tensor([3, 1])
        env.sim.data.qvel[:] = 3.0
        event(env, partial, task=task, seed=19, category=0)
        for key in keys:
            assert torch.equal(getattr(env.sim.data, key)[partial], expected[key][:2])
            assert torch.equal(getattr(env.sim.data, key)[[0, 2]], expected[key][[4, 6]])
        assert (env.sim.data.qvel[partial] == 0).all()
        assert (env.sim.data.qvel[[0, 2]] == 3).all()

        event.pool.prefetch()
        before = {key: getattr(env.sim.data, key)[:].clone() for key in (*keys, "qvel")}
        event.pool.next_batch.result()
        for key, value in before.items():
            assert torch.equal(getattr(env.sim.data, key)[:], value)
        event(env, ids, task=task, seed=19, category=0)
        for key in keys:
            assert torch.equal(getattr(env.sim.data, key)[:], expected[key][2:6])
        if task_name == "knob_turn":
            assert torch.equal(env.extras["knob_start_q"], expected["knob_start_q"][2:6])
        assert not env.sim.data.qvel[:].any()
    finally:
        env.close()


def test_masked_reset_preserves_survivors_and_unconsumed_rows(monkeypatch):
    from clab.rl import resets

    monkeypatch.setattr(resets, "_MIN_LAYOUT_BATCH", 4)
    task = load_task("box_in_bin")
    env = make_env(task, num_envs=4, device="cpu")
    try:
        env.reset()
        event = ResetFromBank(SimpleNamespace(params={"task": task}), env)
        event.prepare_masked_pool(task, 19)
        pool = event.masked_pool
        # A reference FIFO draws the very same seeded native batches in sequence.
        reference = resets._LayoutPool(env, task, 19 ^ 0x504F4F4C, capacity=pool.source.size)
        fields = ("qpos", "mocap_pos", "mocap_quat")
        addresses = {key: pool.rows[key].data_ptr() for key in fields}
        refills = 0
        for mask in ([torch.tensor([False, True, False, True]), torch.ones(4, dtype=torch.bool),
                      torch.zeros(4, dtype=torch.bool)] * 20):
            cursor = int(pool.cursor - pool.start)
            tail = {key: pool.rows[key][cursor:].clone() for key in fields}
            event.maintain_masked_pool()
            if int(pool.cursor) % 5 == 0:
                # A late background cursor reading can trigger an early refill.
                pool._refill()
            if cursor and int(pool.cursor - pool.start) == 0:
                for key, remaining in tail.items():
                    assert torch.equal(pool.rows[key][:len(remaining)], remaining)
                refills += 1
            before = {key: getattr(env.sim.data, key)[:].clone() for key in fields}
            env.sim.data.qvel[:] = 3
            event.reset_masked(env, mask)
            expected = reference.take(int(mask.sum()))
            for key in fields:
                actual = getattr(env.sim.data, key)[:]
                assert torch.equal(actual[mask], expected[key])
                assert torch.equal(actual[~mask], before[key][~mask])
                assert pool.rows[key].data_ptr() == addresses[key]
            assert (env.sim.data.qvel[mask] == 0).all()
            assert (env.sim.data.qvel[~mask] == 3).all()
        assert refills >= 3
    finally:
        env.close()
