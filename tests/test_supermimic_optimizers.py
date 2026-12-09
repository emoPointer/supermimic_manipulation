"""Test SuperMimic optimizer membership and exact resumption on CPU.

Run `uv run pytest tests/test_supermimic_optimizers.py`. The test networks
use dimensionless synthetic gradients and require no simulator or replay.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from clab.algorithms.supermimic import SuperMimicAgent, SuperMimicConfig


def _agent(optimizer, members):
    mdp = SimpleNamespace(
        state_dim=3,
        delta_dim=3,
        obs_dim=4,
        action_dim=2,
        input_dim=6,
        context_dim=1,
        critic_dim=8,
        error_floor=[0.1] * 3,
    )
    cfg = SuperMimicConfig(
        optimizer=optimizer,
        wm_ensemble_size=members,
        wm_hidden=(8, 4),
        policy_hidden=(6, 4),
        critic_hidden=(8, 4),
    )
    return SuperMimicAgent(mdp, cfg, "cpu")


def _networks(agent):
    return (
        (agent.wm, agent.wm_optimizer, (0.9, 0.999)),
        (agent.policy, agent.policy_optimizer, (0.9, 0.95)),
        (agent.critic, agent.critic_optimizer, (0.9, 0.999)),
    )


@pytest.mark.parametrize("members", [1, 2])
def test_muon_split(members):
    agent = _agent("muon", members)
    assert SuperMimicConfig().optimizer == "muon"
    for model, optimizer, betas in _networks(agent):
        assert isinstance(optimizer.muon, torch.optim.Muon)
        assert isinstance(optimizer.adamw, torch.optim.AdamW)
        muon, adamw = optimizer.param_groups
        assert (muon["momentum"], muon["nesterov"], muon["ns_steps"]) == (0.95, True, 5)
        assert muon["adjust_lr_fn"] == "match_rms_adamw"
        assert adamw["betas"] == betas
        assert muon["lr"] == adamw["lr"] == 2e-4
        assert muon["weight_decay"] == adamw["weight_decay"] == 0

        assigned = muon["params"] + adamw["params"]
        assert len(assigned) == len(set(assigned))
        assert set(assigned) == set(model.parameters())
        muon_params = set(muon["params"])
        mlps = model.nets if model is agent.wm and members > 1 else (model.net,)
        for net in mlps:
            output = net[-1]
            assert isinstance(output, nn.Linear)
            for layer in net:
                for name, param in layer.named_parameters():
                    hidden_weight = (
                        isinstance(layer, nn.Linear) and layer is not output and name == "weight"
                    )
                    assert (param in muon_params) == hidden_weight


def test_adam_matches_reference():
    agent = _agent("adam", 1)
    for model, optimizer, betas in _networks(agent):
        reference = torch.optim.Adam(model.parameters(), lr=2e-4, betas=betas)
        assert type(optimizer) is torch.optim.Adam
        assert optimizer.state_dict() == reference.state_dict()
        assert [id(p) for p in optimizer.param_groups[0]["params"]] == [
            id(p) for p in model.parameters()
        ]


def _step(agent, seed):
    rng = torch.Generator().manual_seed(seed)
    for model, optimizer, _ in _networks(agent):
        optimizer.zero_grad(set_to_none=True)
        for param in model.parameters():
            param.grad = torch.randn(param.shape, generator=rng)
        optimizer.step()


@pytest.mark.parametrize("kind", ["adam", "muon"])
def test_checkpoint_resumes_exact_next_step(tmp_path, kind):
    agent = _agent(kind, 2)
    _step(agent, 17)
    agent.world_model_updates = 3
    agent.policy_updates = 2
    agent.set_learning_rate(1.3e-4)
    checkpoint = tmp_path / "agent.pt"
    torch.save(agent.state_dict(), checkpoint)

    resumed = _agent(kind, 2)
    resumed.load_state_dict(torch.load(checkpoint, weights_only=True))
    assert (resumed.world_model_updates, resumed.policy_updates) == (3, 2)
    for _, optimizer, _ in _networks(resumed):
        assert all(group["lr"] == 1.3e-4 for group in optimizer.param_groups)
    _step(agent, 29)
    _step(resumed, 29)
    for (original, _, _), (loaded, _, _) in zip(_networks(agent), _networks(resumed), strict=True):
        for param, restored in zip(original.parameters(), loaded.parameters(), strict=True):
            torch.testing.assert_close(param, restored, rtol=0, atol=0)
