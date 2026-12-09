"""Check native and imagined door streaks at a production training-env autoreset.

Run `uv run pytest -q tests/test_hinge_capture.py -m 'not gpu'` on CPU.
With exclusive GPU access use `-m gpu` for the FP32 substep graph. Two worlds start with the door opened 45 degrees about its passive hinge.
The native hold ends one episode, and both terminal replay streaks remain readable.
"""

from unittest.mock import patch

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.env.make import EPISODE_SEEDS, reset_episodes
from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.kinematics import IiwaKinematics
from clab.rl.tasks.knob_turn.geometry import knob_goal
from clab.rl.terms import actor_observation
from clab.simulation import configure_cuda_graph
from clab.tasks.door_open.task import EXPERT_ANGLE


@pytest.mark.parametrize("task", ["door_open", "knob_turn"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
@torch.no_grad()
def test_training_width_hinge_frames_match_mujoco(task, device, monkeypatch):
    """Check all four actor poses against native measurements at full collection width."""
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    seeds = [17, 29, 43, 57]
    env = ManagerBasedRlEnv(make_train_env_cfg(task, len(seeds), seed=17), device="cpu")
    try:
        reset_episodes(env, seeds)
        adapter = KukaAdapter(env)
        hinge = adapter.binding.fixture
        q = torch.tensor([[0.05], [0.23], [0.58], [0.77]])
        hinge.write_joint_state_to_sim(q, torch.zeros_like(q))
        env.sim.forward()
        env.sim.sense()
        state, context = adapter.read()
        native = actor_observation(env, task)
        # A 1024-row batch exercises the same TF32 dispatch as training, using
        # four independent measured worlds and no extra simulated worlds.
        state, context, native = (t.to(device).repeat(256, 1) for t in (state, context, native))
        torch.testing.assert_close(adapter.mdp.observe(state, context), native, atol=1e-5, rtol=0)
    finally:
        env.close()


@pytest.mark.parametrize("task", ["door_open", "knob_turn"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
@torch.no_grad()
def test_hinge_capture_reuses_endpoint_fk(task, device, monkeypatch):
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    env = ManagerBasedRlEnv(make_train_env_cfg(task, 2, seed=47), device=device)
    try:
        reset_episodes(env, [47, 53])
        binding = KukaAdapter(env).binding
        fixture = binding.fixture
        q = fixture.data.joint_pos.clone()
        if task == "door_open":
            q[0] = EXPERT_ANGLE
        else:
            goal, _ = knob_goal(
                fixture.data.root_link_pos_w, fixture.data.root_link_quat_w, q[:, 0]
            )
            q[0] = goal[0]
        fixture.write_joint_state_to_sim(q, torch.zeros_like(q))
        env.sim.forward()
        env.sim.sense()
        state, context = binding.state(), binding.context()
        explicit_hand = binding.mdp._hand(state)
        candidate = binding.mdp._candidate(state, context) > 0.5
        assert candidate.tolist() == [True, False]
        binding.replay_hold.counter.fill_(3)
        binding.arm.invalidate_policy_frames()
        with patch.object(IiwaKinematics, "frames", wraps=IiwaKinematics.frames) as fk:
            env.reward_manager.compute(env.step_dt)
            assert fk.call_count == 1
            with patch.object(
                binding.mdp, "candidate_from_hand", wraps=binding.mdp.candidate_from_hand
            ) as measured:
                post = binding.completed_state()
            assert fk.call_count == 1
        actual_hand = measured.call_args.args[-1]
        for field in ("body_position", "body_rotation", "geom_position", "geom_rotation"):
            torch.testing.assert_close(
                getattr(actual_hand, field), getattr(explicit_hand, field), atol=0, rtol=0
            )
        counts = binding.layout.get(post, "success_count").flatten()
        torch.testing.assert_close(counts, torch.where(candidate, 4.0, 0.0), atol=0, rtol=0)
    finally:
        env.close()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
@torch.no_grad()
def test_hinge_streak_across_partial_autoreset(device, monkeypatch):
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    env = ManagerBasedRlEnv(make_train_env_cfg("door_open", 2, seed=47), device=device)
    try:
        adapter = KukaAdapter(env)
        if device == "cuda:0":
            configure_cuda_graph(env, "substeps")
        reset_episodes(env, [47, 53])
        del env.extras[EPISODE_SEEDS]  # Follow the seeded start with normal training autoresets.
        cabinet = env.scene["cabinet"]
        opened = torch.full_like(cabinet.data.joint_pos, EXPERT_ANGLE)
        cabinet.write_joint_state_to_sim(opened, torch.zeros_like(opened))
        env.sim.forward()
        env.sim.sense()
        action = torch.zeros(2, 7, device=device)
        action[:, 6] = 1
        streak = adapter.mdp.state.slices["success_count"]

        env.step(action)
        assert adapter.native_counter.tolist() == [1, 1]
        assert adapter.read()[0][:, streak].flatten().tolist() == [1, 1]

        # Earlier native-only hits can end an episode before its replay hold.
        # Both physical doors still satisfy the candidate on the second step.
        adapter.native_counter[0] = adapter.mdp.required_steps - 1
        observations, _, terminated, truncated, _ = env.step(action)
        assert terminated.tolist() == [True, False]
        assert not truncated.any()
        terminal = adapter.post_step()
        assert terminal[:, streak].flatten().tolist() == [2, 2]
        assert adapter.native_counter.tolist() == [0, 2]
        assert adapter.read(observations)[0][:, streak].flatten().tolist() == [0, 2]
        for _ in range(2):
            live, _ = adapter.read()
            assert live[:, streak].flatten().tolist() == [0, 2]
            torch.testing.assert_close(adapter.post_step(), terminal, rtol=0, atol=0)

        saved = terminal.clone()
        observations, _ = env.reset(env_ids=torch.tensor([1], device=device))
        assert adapter.read()[0][:, streak].flatten().tolist() == [0, 0]
        assert adapter.read(observations)[0][:, streak].flatten().tolist() == [0, 0]
        assert adapter.native_counter.tolist() == [0, 0]
        env.step(action)
        torch.testing.assert_close(terminal, saved, rtol=0, atol=0)
    finally:
        env.close()
