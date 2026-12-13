"""Branch a CPU box checkpoint with the CLI and verify the saved learning state.

Run `uv run pytest tests/test_supermimic_resume.py`. A miniature Muon agent learns
from real KUKA transitions in iiwa_link_0; its checkpoint stays in pytest's temp dir.
"""

from dataclasses import replace

import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.algorithms.supermimic.config import SuperMimicConfig
from clab.algorithms.supermimic.runner import RunConfig, SuperMimicRunner
from clab.cli import main
from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.resets import snapshot


def test_branch_checkpoint_with_independent_collection_noise(tmp_path, monkeypatch):
    from clab.algorithms.supermimic import train as training

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    bank = tmp_path / "custom-bank.pt"
    native = ManagerBasedRlEnv(make_train_env_cfg("box_in_bin", 1, seed=7), device="cpu")
    try:
        native.reset()
        torch.save({
            "task": "box_in_bin",
            "categories": ["native_snapshot"],
            "states": {"native_snapshot": snapshot(native, torch.tensor([0]))},
            "meta": {"controller": "imp", "physics_dt": native.physics_dt, "policy_dt": native.step_dt},
        }, bank)
    finally:
        native.close()
    config = SuperMimicConfig(
        optimizer="muon", amp="none", wm_hidden=(16,), policy_hidden=(16,), critic_hidden=(8,),
        wm_batch_size=4, policy_batch_size=6, wm_window=2, horizon=2, critic_epochs=1,
        critic_minibatches=1, policy_microbatch_size=3,
    )
    run = RunConfig(
        buffer_steps=8, warmup_steps=2, iterations=1, world_model_only_iterations=0,
        world_model_schedule="batches", world_model_batches=1, updates_per_sim_step=1,
        action_noise=0.23, validation_fraction=0, compile_world_model=False, compile_policy_update=False,
    )

    def build(directory, algorithm, run_cfg, seed, bank):
        directory.mkdir()
        env = ManagerBasedRlEnv(make_train_env_cfg("box_in_bin", 4, bank, seed=seed), device="cpu")
        return SuperMimicRunner(
            env=env, adapter=KukaAdapter(env), output=directory, task="box_in_bin",
            config=algorithm, run_config=run_cfg, logger="none",
        )

    source = build(tmp_path / "source", config, run, 7, bank)
    try:
        checkpoint, completed = source.run()
        assert completed and source.iteration == 1
        original = source.agent.state_dict()
        for norm in (source.agent.wm.in_norm, source.agent.wm.out_norm, source.agent.policy.obs_norm,
                     source.agent.critic.norm):
            assert norm.count > 0

        def resume_on_cpu(task, *, algorithm, run, output, resume, num_envs, seed, reset_bank, **kwargs):
            assert task == "box_in_bin" and num_envs == 4
            expected_micro = {"E1-A": None, "E1-B": 3, "override": 2}
            assert algorithm == replace(config, policy_microbatch_size=expected_micro[output.name])
            assert run.iterations == 2
            assert run.world_model_only_iterations == 1 and run.action_noise == 0.23
            assert (seed, reset_bank) == (7, bank)
            branch = build(output, algorithm, run, seed, reset_bank)
            try:
                branch.load(resume)
                assert branch.iteration == source.iteration
                loaded = branch.agent.state_dict()
                for network in ("world_model", "policy", "critic"):
                    # Each network's state_dict includes all its normalization buffers.
                    torch.testing.assert_close(loaded[network], original[network], atol=0, rtol=0)
                    key = network + "_optimizer"
                    for kind in ("muon", "adamw"):
                        expected, restored = original[key][kind], loaded[key][kind]
                        assert expected["state"] and expected["param_groups"] == restored["param_groups"]
                        torch.testing.assert_close(restored["state"], expected["state"], atol=0, rtol=0)
                assert loaded["world_model_updates"] == loaded["policy_updates"] == 1

                policy = branch.agent.policy(branch.observations["actor"]).detach()
                branch.collect(1)
                realized = branch.buffer.data["a"][0]
                if output.name == "E1-A":
                    assert run.action_noise_after_model_phase is None
                    assert not torch.equal(realized, policy)
                else:
                    assert run.action_noise_after_model_phase == 0
                    torch.testing.assert_close(realized, policy, atol=0, rtol=0)
            finally:
                branch.close()
                branch.env.close()

        monkeypatch.setattr(training, "train", resume_on_cpu)
        legacy = torch.load(checkpoint, weights_only=True)
        assert legacy["config"].pop("critic_huber_delta") == 5.0
        assert legacy["config"].pop("policy_microbatch_size") == 3
        legacy_path = tmp_path / "legacy.pt"
        torch.save(legacy, legacy_path)
        for name, options in (
            ("E1-A", []),
            ("E1-B", ["--action-noise-after-model-phase", "0"]),
            ("override", ["--action-noise-after-model-phase", "0", "--policy-microbatch-size", "2"]),
        ):
            path = legacy_path if name == "E1-A" else checkpoint
            main(["train", "supermimic", "--resume", str(path), "--output", name,
                  "--iterations", "2", "--world-model-only-iterations", "1", *options])
    finally:
        source.close()
        source.env.close()
