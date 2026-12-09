"""Check native and imagined door streaks at a production training-env autoreset.

Run `CUDA_VISIBLE_DEVICES='' uv run pytest -q tests/test_hinge_capture.py`.
Two CPU worlds start with the door opened 45 degrees about its passive hinge.
The native hold ends one episode, and both terminal replay streaks remain readable.
"""

import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.env.make import reset_episodes
from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg
from clab.tasks.door_open.task import EXPERT_ANGLE


@torch.inference_mode()
def test_hinge_streak_across_partial_autoreset():
    env = ManagerBasedRlEnv(make_train_env_cfg("door_open", 2, seed=47), device="cpu")
    try:
        reset_episodes(env, [47, 53])
        adapter = KukaAdapter(env)
        cabinet = env.scene["cabinet"]
        opened = torch.full_like(cabinet.data.joint_pos, EXPERT_ANGLE)
        cabinet.write_joint_state_to_sim(opened, torch.zeros_like(opened))
        env.sim.forward()
        env.sim.sense()
        action = torch.zeros(2, 7)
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

        observations, _ = env.reset(env_ids=torch.tensor([1]))
        assert adapter.read()[0][:, streak].flatten().tolist() == [0, 0]
        assert adapter.read(observations)[0][:, streak].flatten().tolist() == [0, 0]
        assert adapter.native_counter.tolist() == [0, 0]
    finally:
        env.close()
