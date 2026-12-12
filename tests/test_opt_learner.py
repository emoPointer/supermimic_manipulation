"""CPU parity and integration checks for the SuperMimic learner.

Run `uv run pytest -s tests/test_opt_learner.py` to print maximum differences.
Optimizer and critic fixtures are dimensionless. Integration uses synthetic
box-in-bin transitions in SI units in iiwa_link_0 and pytest's temporary checkpoint.
"""

import os
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from test_kuka_mdp import _rollout_inputs

from clab.algorithms.supermimic import SuperMimicAgent, SuperMimicConfig
from clab.algorithms.supermimic.agent import _MuonAndAdamW, _survival_weights, lambda_returns
from clab.algorithms.supermimic.buffer import ReplayBuffer
from clab.algorithms.supermimic.networks import Policy, WorldModel, WorldModelEnsemble


@pytest.fixture
def cpu_only():
    initialized = torch.cuda.is_initialized()
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        assert not initialized
    yield
    assert torch.cuda.is_initialized() == initialized


def _assert_optimizer_state(actual, expected):
    if "param_groups" in expected:
        assert actual["param_groups"] == expected["param_groups"]
        torch.testing.assert_close(actual["state"], expected["state"], rtol=0, atol=0)
        return
    assert actual.keys() == expected.keys() == {"muon", "adamw"}
    for key in actual:
        _assert_optimizer_state(actual[key], expected[key])


@pytest.mark.parametrize("network", ["world_model", "ensemble", "policy"])
def test_batched_muon_resumes_native_checkpoints(network, cpu_only):
    torch.manual_seed(257)
    mdp = SimpleNamespace(input_dim=8, delta_dim=3)
    if network == "world_model":
        model = WorldModel(mdp, (16,) * 5)
    elif network == "ensemble":
        model = WorldModelEnsemble(mdp, (16,) * 5, members=2)
    else:
        # Both tall and wide hidden matrices recur, exercising both transpose branches.
        model = Policy(8, 2, (24, 12, 24, 12, 24))
    serial = deepcopy(model)
    betas = (0.9, 0.95) if network == "policy" else (0.9, 0.999)
    batch_opt = _MuonAndAdamW(model, 2e-4, betas)
    native = _MuonAndAdamW(serial, 2e-4, betas)

    largest = 0.0
    for step in range(3):
        if step == 1:
            # The old on-disk format was exactly these two native optimizer dicts.
            batch_opt.load_state_dict(deepcopy({
                "muon": native.muon.state_dict(), "adamw": native.adamw.state_dict(),
            }))
        if step == 2:
            checkpoint = deepcopy(batch_opt.state_dict())
            native.muon.load_state_dict(checkpoint["muon"])
            native.adamw.load_state_dict(checkpoint["adamw"])
        old_buffers = {p: s["momentum_buffer"] for p, s in batch_opt.muon.state.items()}
        for p, ref in zip(model.parameters(), serial.parameters(), strict=True):
            p.grad = torch.randn_like(p)
            ref.grad = p.grad.clone()
        batch_opt.step()
        native.muon.step()
        native.adamw.step()
        for p, old in old_buffers.items():
            assert batch_opt.muon.state[p]["momentum_buffer"] is old
        for p, ref in zip(model.parameters(), serial.parameters(), strict=True):
            largest = max(largest, (p.detach() - ref.detach()).abs().max().item())
        _assert_optimizer_state(batch_opt.state_dict(), {
            "muon": native.muon.state_dict(), "adamw": native.adamw.state_dict(),
        })
    print(f"{network} native Muon max parameter difference {largest:.10g}")
    assert largest <= 1e-6


@pytest.mark.parametrize("supports_out", [False, True])
def test_world_model_sampling_after_capture(supports_out, cpu_only):
    # Emulate only graph replay. Both sampler signatures pass through the real
    # update_world_model dispatcher, including its held-out environment range.
    static = [{"s": torch.empty(6)} for _ in range(2)]
    calls = []

    def sample(batch, window, *, keys, env_range):
        assert (batch, window, keys, env_range) == (16, 3, ("s", "s1", "a", "context"), (1, 4))
        calls.append(None)
        return {"s": torch.full((6,), float(len(calls)))}

    def sample_into(batch, window, *, keys, env_range, out):
        assert (batch, window, keys, env_range) == (16, 3, ("s", "s1", "a", "context"), (1, 4))
        calls.append(out["s"].data_ptr())
        out["s"].fill_(len(calls))

    def run_sampled(fit, sampler):
        sampler(static)
        return fit(static)

    agent = SimpleNamespace(
        cfg=SimpleNamespace(wm_batch_size=16, wm_window=3, wm_ensemble_size=2),
        _world_model_graph=SimpleNamespace(
            graph=object(), run=lambda fit, batches: fit(batches), run_sampled=run_sampled,
        ),
        _fit_world_model=lambda batches: batches[0]["s"] + batches[1]["s"],
        world_model_updates=0,
    )
    buffer = SimpleNamespace(sample_windows=sample_into if supports_out else sample)
    result = SuperMimicAgent.update_world_model(agent, buffer, env_range=(1, 4))
    assert calls == ([v["s"].data_ptr() for v in static] if supports_out else [None, None])
    assert all(v.item() == 3 for v in result.values())
    assert agent.world_model_updates == 1


def test_survival_weights_preserve_gradients_at_hard_terminals(cpu_only):
    rng = torch.Generator().manual_seed(21)
    done = torch.rand(16, 4, generator=rng, dtype=torch.float64)
    done[1, 0] = done[7, 0] = done[3, 1] = 1
    done.requires_grad_()
    before, final = _survival_weights(done.unbind())
    alive = (1 - done).cumprod(0)
    expected = torch.cat((torch.ones_like(alive[:1]), alive[:-1]))
    weights = torch.randn(16, 4, generator=rng, dtype=torch.float64)
    grad = torch.autograd.grad((before * weights).sum() + final.sum(), done)[0]
    reference = torch.autograd.grad((expected * weights).sum() + alive[-1].sum(), done)[0]
    torch.testing.assert_close(before, expected)
    torch.testing.assert_close(final, alive[-1])
    torch.testing.assert_close(grad, reference)


@pytest.mark.parametrize("delta", [-1.0, float("nan"), float("inf"), True])
def test_invalid_critic_huber_delta(delta):
    with pytest.raises(ValueError, match="critic_huber_delta"):
        SuperMimicConfig(critic_huber_delta=delta)


def test_critic_huber_preserves_mse_and_limits_one_outlier(cpu_only):
    mdp = SimpleNamespace(
        input_dim=6, delta_dim=3, state_dim=3, obs_dim=4, action_dim=2,
        context_dim=1, critic_dim=8, error_floor=[0.1] * 3,
    )
    batch = 512
    torch.manual_seed(27)
    x = torch.randn(2, batch, mdp.critic_dim)
    targets = torch.linspace(-5, 5, batch)[None]

    def update(delta):
        # Identical initialization and permutation. Terminal rows make rewards exact targets
        # for the zero-initialized critic head. Keep clipping inactive to measure raw gradients.
        torch.manual_seed(13)
        cfg = SuperMimicConfig(
            wm_hidden=(8,), policy_hidden=(8,), critic_hidden=(8,), amp="none",
            horizon=1, policy_batch_size=batch, critic_epochs=1, critic_minibatches=1,
            max_grad_norm=1e9, critic_huber_delta=delta,
        )
        agent = SuperMimicAgent(mdp, cfg, "cpu")
        ones = torch.ones_like(targets)
        loss, checks = agent._update_critic(x, targets, ones, ones)
        assert checks.all()
        return loss, torch.cat([p.grad.flatten() for p in agent.critic.parameters()])

    mse, grad = update(0.0)
    huber, robust_grad = update(5.0)
    assert torch.equal(huber, mse) and torch.equal(robust_grad, grad)
    targets[0, 0] = -50_000
    mse, grad = update(0.0)
    huber, robust_grad = update(5.0)
    assert mse > 1e6 and huber < mse / 10
    assert grad.norm() > 100 and robust_grad.norm() < grad.norm() / 10
    print(f"MSE/Huber loss {mse:g}/{huber:g}, grad norm {grad.norm():g}/{robust_grad.norm():g}")


def test_bootstrap_limits_actor_and_td_but_not_critic_fit(monkeypatch, cpu_only):
    from clab.rl.tasks.drawer.mdp import DrawerMDP

    mdp = SimpleNamespace(
        input_dim=2, delta_dim=1, state_dim=1, obs_dim=1, action_dim=1,
        context_dim=0, critic_dim=1, error_floor=[0.1],
    )
    cfg = SuperMimicConfig(
        wm_hidden=(4,), policy_hidden=(4,), critic_hidden=(4,), amp="none", optimizer="adam",
        horizon=1, policy_batch_size=4, critic_epochs=1, critic_minibatches=1,
    )
    agent = SuperMimicAgent(mdp, cfg, "cpu")
    # The measured failure was a steep terminal value in a single row. Keep
    # the raw critic differentiable outside the target range so it can recover.
    bias = agent.critic.net[-1].bias
    monkeypatch.setattr(agent.critic, "forward", lambda x: x[..., 0] + bias[0])
    x = torch.tensor([[1.0], [-3.0], [10.0], [-7360.0]], requires_grad=True)
    assert torch.equal(agent._bootstrap_value(x), agent.critic(x))
    mdp.bootstrap_limit = DrawerMDP.bootstrap_limit
    projected = agent._bootstrap_value(x)
    assert torch.equal(projected[:3], agent.critic(x)[:3])
    assert projected[-1] == -mdp.bootstrap_limit
    (dx,) = torch.autograd.grad(projected.sum(), x)
    assert dx[:, 0].tolist() == [1, 1, 1, 0]

    # Exercise both consumers. Without projection the last row dominates the mean.
    weight = agent.policy.net[-1].bias
    terminal = x.detach() + weight * x.detach()
    zeros = torch.zeros(1, 4)
    feats = [torch.zeros_like(x), terminal]
    rollout = (feats, zeros, zeros, zeros + 1, zeros[0] + 1, [], torch.ones(6, dtype=torch.bool),
               torch.tensor(True))
    monkeypatch.setattr(agent, "_imagine_rollout", lambda start: rollout)
    _, metrics, flags = agent._update_actor({})
    assert flags.all()
    torch.testing.assert_close(metrics["policy_grad_norm"], cfg.gamma * x[:3].sum().detach() / 4)
    # One terminal bootstrap contributes to each target. The fitted raw value
    # starts above the cap, so clipping the prediction would erase its gradient.
    features = torch.stack([torch.full_like(x, 20.0), x.detach()])
    loss, checks = agent._update_critic(features, zeros, zeros, zeros + 1)
    expected = 2 * torch.nn.functional.huber_loss(
        features[0, :, 0], cfg.gamma * projected.detach(), delta=cfg.critic_huber_delta
    )
    torch.testing.assert_close(loss, expected)
    assert checks.all() and bias.grad.item() > 0


@pytest.mark.parametrize("early_done", [False, True])
def test_masked_critic_matches_sliced_minibatches(early_done, monkeypatch, cpu_only):
    torch.manual_seed(1307)
    horizon, batch, groups = 4, 8, 4
    mdp = SimpleNamespace(
        input_dim=6, delta_dim=3, state_dim=3, obs_dim=4, action_dim=2,
        context_dim=1, critic_dim=8, error_floor=[0.1] * 3,
    )
    cfg = SuperMimicConfig(
        wm_hidden=(8,), policy_hidden=(8,), critic_hidden=(8, 8),
        horizon=horizon, policy_batch_size=batch, critic_epochs=1, critic_minibatches=groups,
        normalizer_max_count=10, amp="none",
    )
    agent = SuperMimicAgent(mdp, cfg, "cpu")
    agent.critic.norm.update(torch.randn(4, mdp.critic_dim))
    ref = deepcopy(agent.critic)
    opt = _MuonAndAdamW(ref, cfg.learning_rate, (0.9, 0.999))
    x = torch.randn(horizon + 1, batch, mdp.critic_dim)
    rewards = torch.randn(horizon, batch)
    dones = torch.zeros_like(rewards)
    if early_done:
        dones[0, :4] = 1
        dones[1, 5] = 0.4
    before = torch.cat((torch.ones_like(dones[:1]), (1 - dones).cumprod(0)[:-1]))
    live = torch.where(before.flatten() > 0)[0]
    dead = torch.where(before.flatten() == 0)[0]
    order = torch.randperm(len(live))
    # Each fixed-size chunk has exactly the live rows of the corresponding
    # sliced reference chunk. Independent shuffles would change optimizer steps.
    permutation = torch.cat(
        (live[order].reshape(groups, -1), dead.reshape(groups, -1)), 1
    ).flatten()

    def fixed_permutation(n, device):
        assert n == horizon * batch
        return permutation.to(device)

    monkeypatch.setattr(torch, "randperm", fixed_permutation)
    loss, *_ = agent._update_critic(x, rewards, dones, before)

    with torch.no_grad():
        xf = x[:-1].flatten(0, 1)[live]
        ref.norm.update(xf)
        targets = lambda_returns(rewards, dones, ref(x), cfg.gamma, cfg.lambda_return)
        yf, weights = targets.flatten()[live], before.flatten()[live]
    losses = []
    for indices in order.tensor_split(groups):
        error = (ref(xf[indices]) - yf[indices]).square()
        old_loss = (error * weights[indices]).sum() / weights[indices].sum()
        opt.zero_grad(set_to_none=True)
        old_loss.backward()
        torch.nn.utils.clip_grad_norm_(ref.parameters(), cfg.max_grad_norm, error_if_nonfinite=True)
        opt.step()
        losses.append(old_loss.detach())

    torch.testing.assert_close(agent.critic.norm.state_dict(), ref.norm.state_dict(), rtol=0, atol=1e-6)
    loss_diff = (loss - torch.stack(losses).mean()).abs().item()
    weight_diff = max(
        (p.detach() - q.detach()).abs().max().item()
        for p, q in zip(agent.critic.parameters(), ref.parameters(), strict=True)
    )
    print(f"early_done={early_done} critic loss difference {loss_diff:.10g}, "
          f"max parameter difference {weight_diff:.10g}")
    assert loss_diff <= 1e-6
    assert weight_diff <= 1e-6


@pytest.mark.parametrize("hidden", [(1024,) * 5, (1024,) * 4, (512,) * 4], ids=["1024x5", "1024x4", "512x4"])
def test_box_learner_large_batches(hidden, tmp_path, cpu_only):
    _check_box_learner(hidden, "muon", 4096, tmp_path)


def test_hybrid_updates_and_checkpoint(tmp_path, cpu_only):
    _check_box_learner((16,), "hybrid", 8, tmp_path)


def _check_box_learner(hidden, optimizer, batch_size, tmp_path):
    torch.manual_seed(311)
    worlds = 8
    mdp, state, context = _rollout_inputs(worlds, "cpu", torch.float32)
    cfg = SuperMimicConfig(
        optimizer=optimizer, wm_hidden=hidden, policy_hidden=(1024, 512, 256), wm_batch_size=batch_size, wm_window=1,
        policy_batch_size=worlds, amp="none",
    )
    agent = SuperMimicAgent(mdp, cfg, "cpu")
    if optimizer == "hybrid":
        assert isinstance(agent.wm_optimizer, _MuonAndAdamW)
        for opt, beta2 in ((agent.policy_optimizer, 0.95), (agent.critic_optimizer, 0.999)):
            assert isinstance(opt, torch.optim.Adam)
            assert opt.param_groups[0]["betas"] == (0.9, beta2)
        agent.enable_world_model_compile(True)
        agent.enable_policy_update_compile(True)
        agent.set_learning_rate(cfg.learning_rate / 2)
        for opt in (agent.wm_optimizer, agent.policy_optimizer, agent.critic_optimizer):
            assert all(group["lr"] == cfg.learning_rate / 2 for group in opt.param_groups)
    buffer = ReplayBuffer(1, worlds, mdp.state_dim, mdp.action_dim, mdp.context_dim, mdp.obs_dim, "cpu")
    obs = mdp.observe(state, context).repeat(1, 5)
    action = torch.randn(worlds, mdp.action_dim)
    delta = 0.001 * torch.randn(worlds, mdp.delta_dim)
    after = mdp.integrate(state, delta, action, context)
    done = torch.zeros(worlds, dtype=torch.bool)
    buffer.add(dict(s=state, a=action, s1=after, obs=obs, context=context,
                    reward=torch.zeros(worlds), terminated=done, truncated=done))
    agent.observe_actor_observation(mdp.advance_obs(obs, after, action, context))
    assert agent.observe_transitions(state[None], after[None], action[None], context[None], ~done[None])
    # The normal constructor zeroes the WM output. A nonzero output exercises
    # the hidden-layer Newton-Schulz updates on the first fitted minibatch.
    with torch.no_grad():
        agent.wm.net[-1].weight.normal_(std=1e-4)
    tracked = [model.net[0].weight for model in (agent.wm, agent.policy, agent.critic)]
    initial = [p.detach().clone() for p in tracked]
    wm = agent.update_world_model(buffer)
    agent.check_world_model_updates()
    policy = agent.update_policy(buffer)
    assert all(torch.isfinite(v) for v in (*wm.values(), *policy.values()))
    assert wm["wm_valid_steps"].item() == cfg.wm_batch_size
    assert all(not torch.equal(p, old) for p, old in zip(tracked, initial, strict=True))

    path = tmp_path / "agent.pt"
    torch.save(agent.state_dict(), path)
    restored = SuperMimicAgent(mdp, cfg, "cpu")
    restored.load_state_dict(torch.load(path, weights_only=True))
    loaded, expected = restored.state_dict(), agent.state_dict()
    for key in ("world_model", "policy", "critic"):
        torch.testing.assert_close(loaded[key], expected[key], rtol=0, atol=0)
        _assert_optimizer_state(loaded[key + "_optimizer"], expected[key + "_optimizer"])
    assert restored.world_model_updates == restored.policy_updates == 1
    print(f"{hidden[0]}x{len(hidden)} box-in-bin WM {wm['wm_loss'].item():.10g}, "
          f"policy {policy['policy_loss'].item():.10g}, critic {policy['critic_loss'].item():.10g}")


@pytest.mark.gpu
@pytest.mark.parametrize("kind", ["adam", "muon"])
def test_policy_graph_replays_schedule_timing_and_validity(kind):
    """Exercise compiled updates, including actor/critic timing and restore, on CUDA."""
    def endpoint(state, action, context, obs, delta, command, tendon):
        successor = state + delta + action
        reward = action.sum(-1) - successor.square().mean(-1)
        # KUKA termination is hard in the forward pass with a straight-through derivative.
        termination = context[:, 0] + 0.02 * (action[:, 0] - action[:, 0].detach())
        return successor, reward, termination, successor

    mdp = SimpleNamespace(
        state_dim=3, delta_dim=3, obs_dim=3, action_dim=3, context_dim=1, input_dim=7,
        critic_dim=7, error_floor=[0.1] * 3,
        command_inputs=lambda s, a, c: (torch.cat((s, a, c), -1), None, None),
        imagine_endpoint=endpoint, critic_features=lambda s, c, o: torch.cat((s, c, o), -1),
    )
    cfg = SuperMimicConfig(
        optimizer=kind, wm_hidden=(8,), policy_hidden=(16,) * 3, critic_hidden=(16,) * 3,
        horizon=3, policy_batch_size=8, critic_epochs=2, critic_minibatches=2, amp="none",
    )
    torch.manual_seed(134)
    reference = SuperMimicAgent(mdp, cfg, "cuda")
    graphed = SuperMimicAgent(mdp, cfg, "cuda")
    graphed.load_state_dict(deepcopy(reference.state_dict()))
    # Use the same compiled kernels to isolate capture and replay.
    for agent in (reference, graphed):
        agent.enable_policy_update_compile()
    reference._policy_graph = None
    context = (torch.arange(8, device="cuda") % 3 == 0).float().unsqueeze(-1)
    start = {"context": context}
    buffer = SimpleNamespace(sample_starts=lambda *args, **kwargs: start)
    actor_opt = getattr(graphed.policy_optimizer, "adamw", graphed.policy_optimizer)
    critic_opt = getattr(graphed.critic_optimizer, "adamw", graphed.critic_optimizer)
    boundaries = []

    def timed_boundary(*_):
        # The runner's timer synchronizes. This also observes exactly which optimizer ran.
        actor_step = next(iter(actor_opt.state.values()))["step"].item()
        critic_step = next(iter(critic_opt.state.values()))["step"].item() if critic_opt.state else 0
        boundaries.append((actor_step, critic_step))

    for i, lr in enumerate((2e-4, 4e-4, 8e-4, 3e-4, 1e-4, 6e-4)):
        start.update(s=torch.randn(8, 3, device="cuda"), obs=torch.randn(8, 3, device="cuda"))
        for agent in (reference, graphed):
            agent.set_learning_rate(lr)
        torch.cuda.manual_seed(600 + i)
        expected = reference.update_policy(buffer)
        hook = actor_opt.register_step_post_hook(timed_boundary) if i in (0, 2, 5) else None
        torch.cuda.manual_seed(600 + i)
        try:
            metrics = graphed.update_policy(buffer)
        finally:
            if hook is not None:
                hook.remove()
        torch.testing.assert_close(metrics, expected, rtol=3e-5, atol=1e-6)
        for attr in ("policy", "critic"):
            torch.testing.assert_close(
                getattr(graphed, attr).state_dict(), getattr(reference, attr).state_dict(),
                rtol=3e-5, atol=1e-6,
            )
            actual = getattr(graphed, attr + "_optimizer").state_dict()
            expected_opt = getattr(reference, attr + "_optimizer").state_dict()
            if kind == "adam":
                actual, expected_opt = {"adam": actual}, {"adam": expected_opt}
            for name, state in actual.items():
                assert state["param_groups"] == expected_opt[name]["param_groups"]
                torch.testing.assert_close(
                    state["state"], expected_opt[name]["state"], rtol=3e-5, atol=1e-6
                )
        if i == 2:
            assert graphed._policy_graph.actor_graph is not None
            assert graphed._policy_graph.critic_graph is not None
            graphed.load_state_dict(deepcopy(reference.state_dict()))
            assert graphed._policy_graph.actor_graph is None
    assert boundaries == [(1, 0), (3, 8), (6, 20)]
    context[0] = 1.5
    for agent in (reference, graphed):
        with pytest.raises(ValueError, match=r"MDP imagined termination must be in \[0, 1\]"):
            agent.update_policy(buffer)


@pytest.mark.parametrize("policy_lr", [None, 3e-5])
def test_initial_value_and_learning_rates(policy_lr, cpu_only):
    mdp, _, _ = _rollout_inputs(2, "cpu", torch.float32)
    cfg = SuperMimicConfig(policy_learning_rate=policy_lr)
    agent = SuperMimicAgent(mdp, cfg, "cpu")
    assert torch.count_nonzero(agent.critic(torch.randn(4, mdp.critic_dim))) == 0
    for fraction in (1.0, 0.25):
        if fraction < 1:
            agent.set_learning_rate(cfg.learning_rate * fraction)
        for opt, base in ((agent.wm_optimizer, cfg.learning_rate),
                          (agent.policy_optimizer, policy_lr or cfg.learning_rate),
                          (agent.critic_optimizer, policy_lr or cfg.learning_rate)):
            assert all(group["lr"] == pytest.approx(base * fraction) for group in opt.param_groups)
