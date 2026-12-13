"""CPU checks for SuperMimic imagination, including live saved activation bytes.

Run uv run pytest -qs tests/test_policy_microbatch.py. The small differentiable
MDP uses dimensionless features and soft terminations, without a physical frame.
"""

from types import SimpleNamespace
from unittest.mock import Mock
from weakref import finalize

import pytest
import torch

from clab.algorithms.supermimic import SuperMimicAgent, SuperMimicConfig


class _MDP:
    state_dim = obs_dim = action_dim = delta_dim = 4
    context_dim = 1
    critic_dim = input_dim = 9
    error_floor = [0.1] * 4

    def critic_features(self, state, context, obs):
        return torch.cat((state, context, obs), -1)

    def command_inputs(self, state, action, context):
        return torch.cat((state, context, action), -1), None, None

    def imagine_endpoint(self, state, action, context, obs, delta, setpoint, tendon):
        state = 0.8 * state + delta + action
        reward = state.sin().mean(-1)
        # Unequal survival across chunks detects incorrectly averaged disagreement.
        done = (state[:, 0] + context[:, 0] - 2).sigmoid()
        return state, reward, done, state.tanh()


def _agent(members, micro):
    torch.manual_seed(47)
    cfg = SuperMimicConfig(
        wm_hidden=(32,), policy_hidden=(32,), critic_hidden=(16,), amp="none",
        policy_batch_size=32, policy_microbatch_size=micro, wm_ensemble_size=members,
        uncertainty_penalty=0.1 if members > 1 else 0.0,
    )
    agent = SuperMimicAgent(_MDP(), cfg, "cpu")
    with torch.no_grad():
        # Nonzero output heads make member draws and terminal bootstrap observable.
        for net in [agent.wm.net] if members == 1 else agent.wm.nets:
            net[-1].weight.normal_(std=0.02)
        agent.critic.net[-1].weight.normal_(std=0.05)
    return agent


class _SavedBytes:
    """Count each storage once until the last saved view is released."""

    def __init__(self, agent, start):
        self.exclude = {t.untyped_storage().data_ptr() for t in start.values()}
        for module in (agent.policy, agent.wm, agent.critic):
            self.exclude.update(t.untyped_storage().data_ptr() for t in module.state_dict().values())
        self.refs = {}
        self.current = self.peak = 0

    def pack(self, tensor):
        saved = tensor.detach()
        storage = saved.untyped_storage()
        ptr, size = storage.data_ptr(), storage.nbytes()
        if ptr not in self.exclude:
            if ptr not in self.refs:
                self.current += size
                self.peak = max(self.peak, self.current)
            self.refs[ptr] = self.refs.get(ptr, 0) + 1
            finalize(saved, self.release, ptr, size)
        return saved

    def release(self, ptr, size):
        self.refs[ptr] -= 1
        if not self.refs[ptr]:
            del self.refs[ptr]
            self.current -= size


@pytest.mark.parametrize("members", [1, 2])
def test_actor_and_warmup(members):
    torch.manual_seed(31)
    start = dict(s=torch.randn(32, 4), obs=torch.randn(32, 4), context=torch.linspace(-2, 2, 32)[:, None])
    buffer = SimpleNamespace(sample_starts=lambda *args, **kwargs: start)
    for micro in (None, 32, 16, 8):
        agent = _agent(members, micro)
        saved = _SavedBytes(agent, start)
        rng = torch.get_rng_state()
        with torch.autograd.graph.saved_tensors_hooks(saved.pack, lambda t: t):
            inputs, metrics, flags = agent._update_actor(start)
        assert flags.all() and not any(t.requires_grad for t in inputs)
        assert saved.current == 0
        if members > 1:
            assert metrics["imagined_disagreement"] > 0
        values = {
            "grad": torch.cat([p.grad.flatten() for p in agent.policy.parameters()]),
            "weight": torch.cat([p.detach().flatten() for p in agent.policy.parameters()]),
            **metrics, **dict(zip(("x", "reward", "done", "before"), inputs, strict=True)),
        }
        if micro is None:
            reference, full = values, saved.peak
        errors = {k: (v - reference[k]).abs().max().item() for k, v in values.items()}
        print(f"K={members} micro={micro} bytes={saved.peak} max_abs={errors}")
        assert all(error < 1e-5 for error in errors.values())
        assert saved.peak / full == pytest.approx((micro or 32) / 32, rel=0.05)

        # Restore the pre-update actor and the same random sequence for critic warmup.
        agent = _agent(members, micro)
        torch.set_rng_state(rng)
        agent._update_critic = Mock(return_value=(torch.tensor(0.0), torch.ones(3, dtype=torch.bool)))
        agent.update_critic_only(buffer)
        agent._update_critic.assert_called_once()
        torch.testing.assert_close(agent._update_critic.call_args.args, inputs, rtol=0, atol=1e-6)


@pytest.mark.parametrize("members", [1, 2])
def test_one_static_imagination_graph(members):
    from torch._dynamo.testing import CompileCounter

    agent = _agent(members, 8)
    counter = CompileCounter()
    agent._compiled_imagine_step = torch.compile(
        agent._imagine_step, backend=counter, fullgraph=True, dynamic=False
    )
    for _ in range(2):
        start = dict(s=torch.randn(32, 4), obs=torch.randn(32, 4), context=torch.randn(32, 1))
        _, _, flags = agent._update_actor(start)
        assert flags.all()
    assert counter.frame_count == 1


@pytest.mark.parametrize("micro", [-1, 0, 3, 64])
def test_invalid_microbatch(micro):
    with pytest.raises(ValueError, match="policy_microbatch_size"):
        SuperMimicConfig(policy_batch_size=32, policy_microbatch_size=micro)


def test_microbatch_skips_policy_cuda_graph(monkeypatch):
    from clab.algorithms.supermimic import agent as agent_mod

    sentinel = object()
    monkeypatch.setattr(agent_mod, "PolicyUpdateGraph", lambda *_args: sentinel)
    for micro, expected in ((None, sentinel), (32, sentinel), (16, None)):
        agent = _agent(1, micro)
        agent.device = torch.device("cuda:0")
        agent.enable_policy_update_compile(True)
        assert agent._compiled_imagine_step is not None
        assert agent._policy_graph is expected
