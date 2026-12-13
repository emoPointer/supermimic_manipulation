"""World-model fitting, analytic BPTT policy updates and imagined TD(lambda).

The update equations follow zita-ch/supermimic_vibed (REFERENCE_LICENSE).
Unlike the humanoid implementation, the task owns state coordinates, observation
history and analytic reward/termination. No learned reward head is introduced.
"""

from __future__ import annotations

import inspect
import math
import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz

from .config import SuperMimicConfig
from .networks import Critic, Policy, WorldModel, WorldModelEnsemble
from .wm_graph import PolicyUpdateGraph, WorldModelUpdateGraph


@lru_cache(maxsize=1)
def _samples_into_windows(sample_windows):
    return "out" in inspect.signature(sample_windows).parameters


def _finite(name: str, value: torch.Tensor) -> None:
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"SuperMimic non-finite {name}")


def _load_optimizer(optimizer, state):
    if isinstance(optimizer, torch.optim.Adam):
        # Fused CUDA Adam hosts its step counter on device. Select that execution
        # mode before PyTorch restores the counters, including older CPU checkpoints.
        state = {
            **state,
            "param_groups": [
                {**saved, "fused": current["fused"]}
                for saved, current in zip(state["param_groups"], optimizer.param_groups, strict=True)
            ],
        }
    optimizer.load_state_dict(state)


def _captured_adam_step(optimizer, learning_rate):
    # Adam's fused kernel accepts a device learning rate. Keep the checkpoint's
    # ordinary scalar schedule and optimizer flags outside graph construction.
    (group,) = optimizer.param_groups
    old_lr, old_capturable = group["lr"], group["capturable"]
    group["lr"], group["capturable"] = learning_rate, True
    try:
        optimizer.step()
    finally:
        group["lr"], group["capturable"] = old_lr, old_capturable


def _batched_newton_schulz(x, coefficients, steps):
    """Orthogonalize normalized BF16 matrices, one per layer or ensemble member."""
    a, b, c = coefficients
    for _ in range(steps):
        gram = torch.bmm(x, x.mT)
        update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.baddbmm(x, update, x, beta=a)
    return x


def _muon_directions(grads, buffers, group, batched_ns):
    """Update per-weight moments in place and orthogonalize equal-shaped matrices."""
    momentum = group["momentum"]
    torch._foreach_lerp_(buffers, grads, 1 - momentum)
    updates = torch._foreach_lerp(grads, buffers, momentum) if group["nesterov"] else buffers
    coefficients, steps, eps = group["ns_coefficients"], group["ns_steps"], group["eps"]
    # On the 4090, the 2048-wide WM is faster with individual GEMMs. The
    # 1024-wide hidden layers benefit from a batched polynomial instead.
    if len(updates) == 1 or (updates[0].is_cuda and min(updates[0].shape) >= 2048):
        return tuple(
            _zeropower_via_newtonschulz(update, coefficients, steps, eps) for update in updates
        )

    # Cast directly into the stack. Normalize eagerly to preserve Muon's BF16
    # rounding at the norm and division before the compiled polynomial.
    x = updates[0].new_empty((len(updates), *updates[0].shape), dtype=torch.bfloat16)
    torch.stack(updates, out=x)
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    x.div_(torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True).clamp_min(eps))
    x = batched_ns(x, coefficients, steps)
    return (x.mT if transpose else x).unbind()


class _MuonAndAdamW:
    """Step and checkpoint the two optimizers for one network or ensemble."""

    def __init__(self, model, learning_rate, betas):
        mlps = model.nets if isinstance(model, WorldModelEnsemble) else (model.net,)
        hidden_weights = [
            layer.weight for mlp in mlps for layer in mlp[:-1] if isinstance(layer, nn.Linear)
        ]
        hidden_set = set(hidden_weights)
        by_shape = {}
        for param in hidden_weights:
            by_shape.setdefault(param.shape, []).append(param)
        self._shape_groups = tuple(by_shape.values())
        self._batched_ns = _batched_newton_schulz
        self.muon = torch.optim.Muon(
            hidden_weights,
            lr=learning_rate,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            adjust_lr_fn="match_rms_adamw",
            weight_decay=0,
        )
        self.adamw = torch.optim.AdamW(
            [param for param in model.parameters() if param not in hidden_set],
            lr=learning_rate,
            betas=betas,
            weight_decay=0,
            fused=True if hidden_weights[0].is_cuda else None,
        )

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adamw.param_groups

    def zero_grad(self, *, set_to_none):
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def enable_compile(self, enabled):
        self._batched_ns = (
            torch.compile(_batched_newton_schulz, fullgraph=True, dynamic=False)
            if enabled and self._shape_groups[0][0].is_cuda else _batched_newton_schulz
        )

    def step(self):
        self._muon_step(self.muon.param_groups[0]["lr"])
        self.adamw.step()

    @torch.no_grad()
    def _muon_step(self, learning_rate):
        (group,) = self.muon.param_groups
        for weights in self._shape_groups:
            params, grads, buffers = [], [], []
            # PyTorch owns lazy initialization, including moments restored from checkpoints.
            self.muon._init_group({"params": weights}, params, grads, buffers)
            if not params:
                continue
            directions = _muon_directions(grads, buffers, group, self._batched_ns)
            rate = _adjust_lr(learning_rate, group["adjust_lr_fn"], weights[0].shape)
            if group["weight_decay"]:
                torch._foreach_mul_(params, 1 - learning_rate * group["weight_decay"])
            if isinstance(rate, torch.Tensor):
                # A captured Python alpha would freeze the cosine schedule at capture.
                torch._foreach_addcmul_(params, directions, [-rate] * len(params))
            else:
                torch._foreach_add_(params, directions, alpha=-rate)

    def captured_step(self, learning_rate):
        self._muon_step(learning_rate)
        _captured_adam_step(self.adamw, learning_rate)

    def state_dict(self):
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state):
        self.muon.load_state_dict(state["muon"])
        _load_optimizer(self.adamw, state["adamw"])


def _step_optimizer(optimizer, learning_rate):
    if learning_rate is None:
        optimizer.step()
    elif isinstance(optimizer, _MuonAndAdamW):
        optimizer.captured_step(learning_rate)
    else:
        _captured_adam_step(optimizer, learning_rate)


@contextmanager
def _fixed_parameters(*modules):
    """Freeze weights, not input derivatives, and restore flags even on failure."""
    parameters = [
        (parameter, parameter.requires_grad) for m in modules for parameter in m.parameters()
    ]
    try:
        for parameter, _ in parameters:
            parameter.requires_grad_(False)
        yield
    finally:
        for parameter, flag in parameters:
            parameter.requires_grad_(flag)


def _survival_weights(dones):
    # cumprod's backward inspects zeros on the host. Hard terminals with
    # straight-through gradients need the product rule even at exactly zero.
    survival = [torch.ones_like(dones[0])]
    for done in dones:
        survival.append(survival[-1] * (1 - done))
    return torch.stack(survival[:-1]), survival[-1]


def lambda_returns(rewards, dones, values, gamma: float, lam: float):
    """Detached-target arithmetic; shapes (H,B), (H,B), (H+1,B).

    ``dones`` includes finite task timeouts. Values must never be taken from an
    automatically reset successor. The caller controls gradient detachment.
    """
    if rewards.shape != dones.shape or values.shape != (rewards.shape[0] + 1, *rewards.shape[1:]):
        raise ValueError("TD(lambda) rewards, dones and values have incompatible shapes")
    result = values[-1]
    targets = []
    for step in range(rewards.shape[0] - 1, -1, -1):
        result = rewards[step] + gamma * (1 - dones[step]) * (
            (1 - lam) * values[step + 1] + lam * result
        )
        targets.append(result)
    return torch.stack(targets[::-1])


class SuperMimicAgent:
    """Algorithm core. The runner owns collection, replay, paths and run metadata."""

    def __init__(self, mdp, cfg: SuperMimicConfig, device):
        cfg.validate()
        self.mdp, self.cfg = mdp, cfg
        # Optional task-model hook: imagination-only cost of raw commands outside
        # the controller's responsive range. Task models without it add nothing.
        self._action_bound_cost = getattr(mdp, "action_bound_cost", None)
        self.device = torch.device(device)
        for name in ("state_dim", "delta_dim", "obs_dim", "action_dim", "input_dim", "critic_dim"):
            value = getattr(mdp, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"MDP {name} must be a positive integer")
        if type(mdp.context_dim) is not int or mdp.context_dim < 0:
            raise ValueError("MDP context_dim must be a nonnegative integer")
        self.error_floor = torch.as_tensor(mdp.error_floor, device=self.device, dtype=torch.float32)
        if self.error_floor.shape != (mdp.delta_dim,):
            raise ValueError("MDP error_floor must match delta_dim")
        _finite("error floor", self.error_floor)
        if (self.error_floor <= 0).any():
            raise ValueError("MDP error_floor entries must be strictly positive")
        if cfg.wm_ensemble_size == 1:
            self.wm = WorldModel(mdp, cfg.wm_hidden, cfg.normalizer_max_count, amp=cfg.amp)
        else:
            self.wm = WorldModelEnsemble(
                mdp,
                cfg.wm_hidden,
                cfg.normalizer_max_count,
                amp=cfg.amp,
                members=cfg.wm_ensemble_size,
            )
        self.wm = self.wm.to(self.device)
        self.policy = Policy(mdp.obs_dim, mdp.action_dim, cfg.policy_hidden, amp=cfg.amp).to(
            self.device
        )
        self.critic = Critic(
            mdp.critic_dim, cfg.critic_hidden, cfg.normalizer_max_count, amp=cfg.amp,
            std_floor=getattr(mdp, "critic_std_floor", None),
        ).to(self.device)

        def optimizer(model, betas=(0.9, 0.999)):
            lr = cfg.learning_rate
            if model is not self.wm and cfg.policy_learning_rate is not None:
                lr = cfg.policy_learning_rate
            if cfg.optimizer == "adam" or (cfg.optimizer == "hybrid" and model is not self.wm):
                return torch.optim.Adam(
                    model.parameters(), lr=lr, betas=betas,
                    fused=True if self.device.type == "cuda" else None,
                )
            return _MuonAndAdamW(model, lr, betas)

        self.wm_optimizer = optimizer(self.wm)
        self.policy_optimizer = optimizer(self.policy, betas=(0.9, 0.95))
        self.critic_optimizer = optimizer(self.critic)
        self.world_model_updates = self.policy_updates = 0
        # Device-side validity of every world-model update since construction.
        self._world_model_ok = torch.ones((), dtype=torch.bool, device=self.device)
        self._world_model_fit_call = self._world_model_fit_step
        self._world_model_graph = None
        self._policy_graph = None
        self._compiled_imagine_step = None

    def _compile_step(self, step):
        if self.device.type == "cuda":
            from torch._inductor.runtime.cache_dir_utils import cache_dir

            # The controller replica rounds products before addition. Triton's
            # default FMA can cross the IK saturation tolerance, and Inductor
            # can reuse an old binary when only Triton's environment changes.
            os.environ["TRITON_DEFAULT_FP_FUSION"] = "0"
            cache = Path(cache_dir())
            if cache.name != "clab-no-fma":
                os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(cache / "clab-no-fma")
        return torch.compile(step, fullgraph=True, dynamic=False)

    def enable_world_model_compile(self, enabled: bool = True) -> None:
        """Compile a fixed-shape fitting step and capture complete CUDA updates.

        The first CUDA minibatch warms the compiled kernels and optimizer. The
        second captures the whole window, backward, clipping and optimizer.
        Every minibatch performs exactly one update. Checkpoints store the
        parameters and moments independently of this runtime execution choice.
        """
        if type(enabled) is not bool:
            raise ValueError("World-model compilation must be explicitly enabled or disabled")
        if isinstance(self.wm_optimizer, _MuonAndAdamW):
            self.wm_optimizer.enable_compile(enabled)
        # A single update uses the same step eight times. Compile its forward and
        # backward once per input gradient layout without unrolling the whole window.
        self._world_model_fit_call = (
            self._compile_step(self._world_model_fit_step)
            if enabled
            else self._world_model_fit_step
        )
        self._world_model_graph = (
            WorldModelUpdateGraph(self.device, self.wm_optimizer.param_groups[0]["lr"])
            if enabled and self.device.type == "cuda"
            else None
        )

    def enable_policy_update_compile(self, enabled: bool = True) -> None:
        """Compile one imagined transition and capture the actor and critic CUDA updates."""
        if type(enabled) is not bool:
            raise ValueError("Policy-update compilation must be explicitly enabled or disabled")
        for optimizer in (self.policy_optimizer, self.critic_optimizer):
            if isinstance(optimizer, _MuonAndAdamW):
                optimizer.enable_compile(enabled)
        self._compiled_imagine_step = (
            self._compile_step(self._imagine_step)
            if enabled
            else None
        )
        # Capturing all microbatches into one CUDA graph retains a private pool
        # for the entire loop, defeating the activation memory savings.
        chunked = (
            self.cfg.policy_microbatch_size is not None
            and self.cfg.policy_microbatch_size < self.cfg.policy_batch_size
        )
        self._policy_graph = (
            PolicyUpdateGraph(self.device, self.policy_optimizer.param_groups[0]["lr"])
            if enabled and self.device.type == "cuda" and not chunked
            else None
        )

    @torch.no_grad()
    def observe_actor_observation(self, obs: torch.Tensor) -> None:
        """Match PPO: update from env.step's returned NEXT observation, including resets."""
        if obs.ndim != 2 or obs.shape[-1] != self.mdp.obs_dim or obs.shape[0] == 0:
            raise ValueError(
                f"Policy observation must have shape (nonempty batch, {self.mdp.obs_dim})"
            )
        if obs.dtype != torch.float32:
            raise ValueError("Policy observation must be float32")
        self.policy.obs_norm.update(obs)

    @torch.no_grad()
    def observe_transitions(self, state, next_state, action, context, valid) -> torch.Tensor:
        """Update WM moments from a bounded block of training-world replay rows before learning."""
        features = self.mdp.inputs(state.flatten(0, 1), action.flatten(0, 1), context.flatten(0, 1))
        targets = self.mdp.targets(state.flatten(0, 1), next_state.flatten(0, 1))
        inputs_ok = self.wm.in_norm.update_masked(features.reshape(*valid.shape, -1), valid)
        outputs_ok = self.wm.out_norm.update_masked(targets.reshape(*valid.shape, -1), valid)
        return inputs_ok & outputs_ok

    def _world_model_fit_step(self, state, action, context, target, rows, scale, member):
        features, command, tendon = self.mdp.command_inputs(state, action, context)
        if member is None:
            delta = self.wm.predict_delta(features)
        else:
            delta = self.wm.predict_delta(features, member)
        # The learned coordinates and every subsequent input are independent of
        # the success streak. Its mesh-distance calculation belongs to imagination.
        predicted = self.mdp.integrate_command(state, delta, action, command, tendon)
        error = self.mdp.state_error(predicted, target)
        if error.shape != (self.cfg.wm_batch_size, self.mdp.delta_dim):
            raise ValueError("MDP state_error must have shape (batch, delta_dim)")
        finite = (torch.isfinite(predicted) | ~rows).all() & (torch.isfinite(error) | ~rows).all()
        # Mask before squaring. Tails following a terminal cannot affect the loss.
        error = torch.where(rows, error, 0)
        return predicted, (error / scale).square().mean(-1).sum(), finite

    def _world_model_loss(
        self, windows, member=None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Fixed-shape open-loop loss, detached diagnostics and one finite flag.

        Replay rows are always finite (a diverged world's row holds its PRE state
        and is masked), so the first sampled transition is safe padding before any
        MLP or task arithmetic, never an invalid post-reset tail. LayerNorm and the task operate independently
        per batch row; masked padding therefore contributes no loss or gradient.
        """
        state = windows["s"][:, 0]
        padding_state = windows["s"][0, 0]
        padding_action = windows["a"][0, 0]
        padding_context = windows["context"][0, 0]
        padding_target = windows["s1"][0, 0]
        scale = torch.maximum(self.wm.out_norm.std(), self.error_floor)
        total = torch.zeros((), device=self.device)
        valid_count = torch.zeros((), device=self.device)
        last_error = torch.zeros((), device=self.device)
        last_count = torch.zeros((), device=self.device)
        all_finite = torch.ones((), device=self.device, dtype=torch.bool)
        # Occasional no-grad diagnostics need no separate compiled backward layout.
        fit_step = (
            self._world_model_fit_call if torch.is_grad_enabled() else self._world_model_fit_step
        )
        for step in range(self.cfg.wm_window):
            active = windows["mask"][:, step] > 0
            rows = active[:, None]
            state = torch.where(rows, state, padding_state)
            action = torch.where(rows, windows["a"][:, step], padding_action)
            context = torch.where(rows, windows["context"][:, step], padding_context)
            target = torch.where(rows, windows["s1"][:, step], padding_target)
            predicted, step_error, finite = fit_step(
                state, action, context, target, rows, scale, member
            )
            all_finite = all_finite & finite
            total = total + step_error
            count = active.sum()
            valid_count = valid_count + count
            # Keep active open-loop gradients; never feed padded predictions back.
            state = torch.where(rows, predicted, padding_state)
            if step == self.cfg.wm_window - 1:
                last_error = step_error / count.clamp_min(1)
                last_count = count
        loss = total / self.cfg.wm_batch_size  # reference: sum steps / batch, not / valid steps
        all_finite = all_finite & torch.isfinite(loss) & (valid_count > 0)
        stats = torch.stack(
            (total / valid_count.clamp_min(1), last_error, last_count, valid_count)
        ).detach()
        return loss, stats, all_finite

    def update_world_model(self, buffer, env_range=None) -> dict[str, torch.Tensor]:
        """One WM step; ``env_range`` keeps held-out validation worlds out of fitting.

        An ensemble fits every member on its own minibatch (members share no
        parameters, so one optimizer step equals independent steps) and clips each
        member's gradient separately. Validity (finite predictions, errors, loss
        and gradient norm, some valid target) accumulates on the device, so
        successive updates queue without host synchronization; the caller runs
        check_world_model_updates once per iteration, before any checkpoint.
        """
        kwargs = {} if env_range is None else {"env_range": env_range}
        sample = buffer.sample_windows
        args = (self.cfg.wm_batch_size, self.cfg.wm_window)
        kwargs["keys"] = ("s", "s1", "a", "context")
        graph = self._world_model_graph
        if graph is not None and graph.graph is not None and _samples_into_windows(
            getattr(sample, "__func__", sample)
        ):
            def sample_into(batches):
                for batch in batches:
                    sample(*args, **kwargs, out=batch)

            metrics = graph.run_sampled(self._fit_world_model, sample_into)
        else:
            batches = [sample(*args, **kwargs) for _ in range(self.cfg.wm_ensemble_size)]
            metrics = (
                self._fit_world_model(batches) if graph is None
                else graph.run(self._fit_world_model, batches)
            )
        self.world_model_updates += 1
        names = (
            "wm_loss", "wm_step_loss", "wm_last_error",
            "wm_last_count", "wm_valid_steps", "wm_grad_norm",
        )
        return dict(zip(names, metrics.unbind(), strict=True))

    def _fit_world_model(self, batches, learning_rate=None):
        size = self.cfg.wm_ensemble_size
        results = [
            self._world_model_loss(windows, None if size == 1 else member)
            for member, windows in enumerate(batches)
        ]
        valid = torch.stack([finite for _, _, finite in results]).all()
        self.wm_optimizer.zero_grad(set_to_none=True)
        for loss, _, _ in results:
            loss.backward()
        groups = [self.wm.parameters()] if size == 1 else [net.parameters() for net in self.wm.nets]
        grad = torch.stack(
            [nn.utils.clip_grad_norm_(group, self.cfg.max_grad_norm) for group in groups]
        ).mean()
        self._world_model_ok &= valid & torch.isfinite(grad)
        _step_optimizer(self.wm_optimizer, learning_rate)
        loss = torch.stack([loss.detach() for loss, _, _ in results]).mean()
        stats = torch.stack([stats for _, stats, _ in results]).mean(0)
        return torch.cat((loss[None], stats, grad.detach()[None]))

    def check_world_model_updates(self) -> None:
        """Raise if any world-model update so far was invalid (one host synchronization)."""
        if not bool(self._world_model_ok):
            raise FloatingPointError(
                "SuperMimic non-finite world model prediction, error, loss or gradient, "
                "or no valid targets"
            )

    @torch.no_grad()
    def world_model_step_loss(self, windows) -> torch.Tensor:
        """Detached per-valid-step WM loss on given windows; no optimizer state changes."""
        _, stats, all_finite = self._world_model_loss(windows)
        return torch.where(all_finite, stats[0], float("nan"))

    def _critic_features(self, state, context, obs):
        features = self.mdp.critic_features(state, context, obs)
        if features.shape != (state.shape[0], self.mdp.critic_dim):
            raise ValueError("MDP critic_features must have shape (batch, critic_dim)")
        _finite("critic features", features)
        return features

    # Order of the per-category validity flags returned by _imagine_step.
    _IMAGINATION_CHECKS = (
        "critic features",
        "imagined action",
        "imagined state",
        "imagined reward",
        "imagined termination",
        "imagined observation",
    )

    def _imagine_step(self, state, obs, context, index=None):
        """One imagined transition as a pure tensor function (optionally compiled).

        Validity is returned as device flags rather than checked here, so the
        rollout queues without host synchronization. The caller checks them with
        the loss, targets and gradient norms after the update.
        """
        features = self.mdp.critic_features(state, context, obs)
        action = self.policy(obs)
        command, setpoint, tendon = self.mdp.command_inputs(state, action, context)
        if self.cfg.wm_ensemble_size == 1:
            delta = self.wm.predict_delta(command)
            disagreement = torch.zeros(state.shape[0], device=state.device)
        else:
            # A random member per sample and step (as in MBPO/PETS); the
            # penalty's gradient reaches the action through every member.
            if index is None:
                index = torch.randint(self.cfg.wm_ensemble_size, (state.shape[0],), device=state.device)
            delta, disagreement = self.wm.imagine_delta(command, index)
        next_state, reward, done, next_obs = self.mdp.imagine_endpoint(
            state, action, context, obs, delta, setpoint, tendon
        )
        if self._action_bound_cost is not None:
            reward = reward - self._action_bound_cost(action)
        reward = reward - self.cfg.uncertainty_penalty * disagreement
        flags = torch.stack(
            (
                torch.isfinite(features).all(),
                torch.isfinite(action).all(),
                torch.isfinite(next_state).all() & torch.isfinite(disagreement).all(),
                torch.isfinite(reward).all(),
                torch.isfinite(done).all(),
                torch.isfinite(next_obs).all(),
            )
        )
        in_range = ((done >= 0) & (done <= 1)).all()
        return (
            features,
            next_state,
            reward,
            done.float(),
            next_obs,
            flags,
            in_range,
            disagreement.detach(),
        )

    def _sample_starts(self, buffer):
        return buffer.sample_starts(
            self.cfg.policy_batch_size, self.cfg.reset_start_fraction, keys=("s", "obs", "context")
        )

    def update_policy(self, buffer) -> dict[str, torch.Tensor]:
        start = self._sample_starts(buffer)
        if self._policy_graph is None:
            metrics, flags = self._fit_imagined_critic(self._update_actor(start))
        else:
            # Runner timing is registered on the last actor optimizer. Python hooks
            # fire on warmup, but replay launches no Python optimizer step.
            opt = getattr(self.policy_optimizer, "adamw", self.policy_optimizer)
            hooks = opt._optimizer_step_post_hooks

            def actor_finished():
                for hook in hooks.values():
                    hook(opt, (opt,), {})

            metrics, flags = self._policy_graph.run(
                self._update_actor, self._fit_imagined_critic, start,
                actor_finished if hooks else None,
            )
        self._check_policy_update(flags)
        self.policy_updates += 1
        return metrics

    def _imagine_rollout(self, start, indices=None):
        cfg = self.cfg
        state, obs, context = start["s"], start["obs"], start["context"]
        imagine_step = self._compiled_imagine_step
        if imagine_step is None:
            imagine_step = self._imagine_step
        else:
            # The first sampled rows and subsequent imagined rows share one compiled backward.
            # Gradients on these local leaves end here, outside the replay and the optimizer.
            state = state.detach().requires_grad_()
            obs = obs.detach().requires_grad_()
        rewards, dones, features, disagreements = [], [], [], []
        valid = torch.ones(len(self._IMAGINATION_CHECKS), dtype=torch.bool, device=self.device)
        in_range = torch.ones((), dtype=torch.bool, device=self.device)
        for step in range(cfg.horizon):
            feature, next_state, reward, done, next_obs, flags, ok_range, disagreement = (
                imagine_step(state, obs, context, None if indices is None else indices[step])
            )
            disagreements.append(disagreement)
            if step == 0:  # Static shapes; checking once needs no synchronization.
                if feature.shape != (state.shape[0], self.mdp.critic_dim):
                    raise ValueError("MDP critic_features must have shape (batch, critic_dim)")
                if reward.shape != (state.shape[0],) or done.shape != reward.shape:
                    raise ValueError("MDP reward/done must have shape (batch,)")
                if next_obs.shape != (state.shape[0], self.mdp.obs_dim):
                    raise ValueError("MDP advance_obs must preserve the observation contract")
            valid = valid & flags
            in_range = in_range & ok_range
            features.append(feature)
            rewards.append(reward)
            dones.append(done)
            state, obs = next_state, next_obs
        final = self.mdp.critic_features(state, context, obs)
        final_ok = torch.isfinite(final).all()[None]
        valid = valid & torch.cat((final_ok, valid.new_ones(len(valid) - 1)))
        features.append(final)
        reward_tensor, done_tensor = torch.stack(rewards), torch.stack(dones)
        before, final_survival = _survival_weights(dones)
        return features, reward_tensor, done_tensor, before, final_survival, disagreements, valid, in_range

    def update_critic_only(self, buffer):
        with torch.no_grad():
            start = self._sample_starts(buffer)
            micro = self.cfg.policy_microbatch_size
            if micro is None or micro >= start["s"].shape[0]:
                features, rewards, dones, before, _, _, valid, in_range = self._imagine_rollout(start)
                inputs = torch.stack(features), rewards, dones, before
            else:
                inputs, _, valid, in_range = self._microbatch_update(start, micro, actor=False)
        loss, checks = self._update_critic(*inputs)
        self._check_policy_update(torch.cat((valid, in_range[None], checks)))
        return {"critic_loss": loss}

    def _bootstrap_value(self, features):
        """Bound extrapolated values at both consumers, leaving the fitted head unsaturated."""
        value = self.critic(features)
        limit = getattr(self.mdp, "bootstrap_limit", None)
        if limit is None:
            return value
        # Preserve non-finite values for the existing update checks.
        return torch.where(value.isfinite(), value.clamp(-limit, limit), value)

    def _policy_loss(self, features, reward_tensor, before, final_survival):
        cfg = self.cfg
        discount = cfg.gamma ** torch.arange(cfg.horizon, device=self.device)[:, None]
        objective = (discount * before * reward_tensor).sum(0)
        objective = objective + cfg.gamma**cfg.horizon * final_survival * self._bootstrap_value(features[-1])
        return -objective.mean()

    def _microbatch_update(self, start, micro, *, actor):
        batch = start["s"].shape[0]
        # Draw in step-major order, as in the full rollout. Drawing inside each
        # chunk would assign different models to the same trajectory and step.
        indices = None
        if self.cfg.wm_ensemble_size > 1:
            indices = torch.stack([
                torch.randint(self.cfg.wm_ensemble_size, (batch,), device=self.device)
                for _ in range(self.cfg.horizon)
            ])
        chunks = batch // micro
        parts = []
        valid = torch.ones(len(self._IMAGINATION_CHECKS), dtype=torch.bool, device=self.device)
        in_range = torch.ones((), dtype=torch.bool, device=self.device)
        metrics = {}
        if actor:
            self.policy_optimizer.zero_grad(set_to_none=True)
            loss = reward = survival = numerator = denominator = 0
        for chunk in range(chunks):
            rows = slice(chunk * micro, (chunk + 1) * micro)
            sub = {key: value[rows] for key, value in start.items()}
            features, r, d, before, final, disagreements, ok, bounds = self._imagine_rollout(
                sub, None if indices is None else indices[:, rows]
            )
            if actor:
                sub_loss = self._policy_loss(features, r, before, final) / chunks
                sub_loss.backward()
                loss = loss + sub_loss.detach()
                survival = survival + final.detach().mean() / chunks
                reward = reward + (before.detach() * r.detach()).sum(0).mean() / chunks
                if self.cfg.wm_ensemble_size > 1:
                    numerator = numerator + (torch.stack(disagreements) * before.detach()).sum()
                    denominator = denominator + before.detach().sum()
            x = torch.stack([f.detach() for f in features])
            parts.append((x, r.detach(), d.detach(), before.detach()))
            valid &= ok
            in_range &= bounds
        if actor:
            metrics = dict(policy_loss=loss, imagined_reward=reward, imagined_survival=survival)
            if self.cfg.wm_ensemble_size > 1:
                disagreement = numerator / denominator.clamp_min(1)
                metrics["imagined_disagreement"] = disagreement
                metrics["imagined_uncertainty_penalty"] = self.cfg.uncertainty_penalty * disagreement
        inputs = tuple(torch.cat(column, dim=1) for column in zip(*parts, strict=True))
        return inputs, metrics, valid, in_range

    def _update_actor(self, start, learning_rate=None):
        cfg = self.cfg
        micro = cfg.policy_microbatch_size
        if micro is not None and micro < start["s"].shape[0]:
            with _fixed_parameters(self.wm, self.critic):
                inputs, metrics, valid, in_range = self._microbatch_update(start, micro, actor=True)
                grad = self._step_actor(learning_rate)
            metrics["policy_grad_norm"] = grad.detach()
            checks = torch.stack((in_range, torch.isfinite(metrics["policy_loss"]), torch.isfinite(grad)))
            return inputs, metrics, torch.cat((valid, checks))
        with _fixed_parameters(self.wm, self.critic):
            features, reward_tensor, done_tensor, before, final_survival, disagreements, valid, in_range = (
                self._imagine_rollout(start)
            )
            policy_loss = self._policy_loss(features, reward_tensor, before, final_survival)
            self.policy_optimizer.zero_grad(set_to_none=True)
            policy_loss.backward()
            grad = self._step_actor(learning_rate)
        reward_tensor = reward_tensor.detach()
        done_tensor = done_tensor.detach()
        before = before.detach()
        metrics = {
            "policy_loss": policy_loss.detach(),
            "imagined_reward": (before * reward_tensor).sum(0).mean(),
            "imagined_survival": final_survival.detach().mean(),
            "policy_grad_norm": grad.detach(),
        }
        if cfg.wm_ensemble_size > 1:
            # Survival-weighted mean over reachable imagined steps (as the reward).
            disagreement = (torch.stack(disagreements) * before).sum() / before.sum().clamp_min(1)
            metrics["imagined_disagreement"] = disagreement
            metrics["imagined_uncertainty_penalty"] = cfg.uncertainty_penalty * disagreement
        actor_checks = torch.stack((in_range, torch.isfinite(policy_loss), torch.isfinite(grad)))
        flags = torch.cat((valid, actor_checks))
        x = torch.stack([feature.detach() for feature in features])
        return (x, reward_tensor, done_tensor, before), metrics, flags

    def _step_actor(self, learning_rate):
        grad = nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.max_grad_norm)
        nn.utils.clip_grad_value_(self.policy.parameters(), self.cfg.policy_grad_value_clip)
        _step_optimizer(self.policy_optimizer, learning_rate)
        return grad

    def _fit_imagined_critic(self, rollout, learning_rate=None):
        inputs, metrics, flags = rollout
        loss, critic_flags = self._update_critic(*inputs, learning_rate=learning_rate)
        return {**metrics, "critic_loss": loss}, torch.cat((flags, critic_flags))

    def _update_critic(self, x, reward_tensor, done_tensor, before, learning_rate=None):
        cfg = self.cfg
        with torch.no_grad():
            xf = x[:-1].flatten(0, 1)
            weights = before.reshape(-1)
            # The sliced update counted the whole rollout when it crossed max_count.
            # Give update_masked one block to preserve that cutoff.
            norm_ok = self.critic.norm.update_masked(xf[None], (weights > 0)[None])
            targets = lambda_returns(
                reward_tensor, done_tensor, self._bootstrap_value(x), cfg.gamma, cfg.lambda_return
            ).flatten()
        loss_sum = torch.zeros((), device=self.device)
        grads_finite = torch.ones((), dtype=torch.bool, device=self.device)
        for _ in range(cfg.critic_epochs):
            permutation = torch.randperm(xf.shape[0], device=self.device)
            for indices in permutation.tensor_split(cfg.critic_minibatches):
                wi = weights[indices]
                value, target = self.critic(xf[indices]), targets[indices]
                if cfg.critic_huber_delta > 0:
                    # Keep the MSE scale inside the quadratic region.
                    error = 2.0 * F.huber_loss(
                        value, target, reduction="none", delta=cfg.critic_huber_delta
                    )
                else:
                    error = (value - target).square()
                loss = (error * wi).sum() / wi.sum().clamp_min(1.0)
                self.critic_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.max_grad_norm)
                grads_finite = grads_finite & torch.isfinite(norm)
                _step_optimizer(self.critic_optimizer, learning_rate)
                loss_sum += loss.detach()
        return loss_sum / (cfg.critic_epochs * cfg.critic_minibatches), torch.stack(
            (norm_ok, torch.isfinite(targets).all(), grads_finite)
        )

    def _check_policy_update(self, flags):
        # Transfer the small vector once, including all critic minibatches.
        checks = flags.tolist()
        valid = checks[:len(self._IMAGINATION_CHECKS)]
        in_range, *actor_checks, norm_ok, targets_ok, critic_ok = checks[len(valid):]
        if not all(valid):
            failed = [
                name for name, ok in zip(self._IMAGINATION_CHECKS, valid, strict=True) if not ok
            ]
            raise FloatingPointError("SuperMimic non-finite " + ", ".join(failed))
        if not in_range:
            raise ValueError("MDP imagined termination must be in [0, 1]")
        policy_ok, actor_ok = actor_checks or (True, True)
        if not policy_ok:
            raise FloatingPointError("SuperMimic non-finite policy loss")
        if actor_ok:
            if not norm_ok:
                raise FloatingPointError("Normalizer moments overflowed; previous statistics preserved")
            if not targets_ok:
                raise FloatingPointError("SuperMimic non-finite critic targets")
        if not actor_ok or not critic_ok:
            raise RuntimeError(
                "The total norm of order 2.0 for gradients from `parameters` is non-finite, "
                "so it cannot be clipped. To disable this error and scale the gradients by "
                "the non-finite norm anyway, set `error_if_nonfinite=False`"
            )

    def set_learning_rate(self, learning_rate: float) -> None:
        if (
            isinstance(learning_rate, bool)
            or not math.isfinite(learning_rate)
            or learning_rate <= 0
        ):
            raise ValueError("learning_rate must be positive and finite")
        policy_lr = learning_rate
        if self.cfg.policy_learning_rate is not None:
            policy_lr *= self.cfg.policy_learning_rate / self.cfg.learning_rate
        for group in self.wm_optimizer.param_groups:
            group["lr"] = learning_rate
        for optimizer in (self.policy_optimizer, self.critic_optimizer):
            for group in optimizer.param_groups:
                group["lr"] = policy_lr
        if self._world_model_graph is not None:
            self._world_model_graph.learning_rate.fill_(learning_rate)
        if self._policy_graph is not None:
            self._policy_graph.learning_rate.fill_(policy_lr)

    def state_dict(self) -> dict:
        """Optimizer/model state only; this does not snapshot simulator or replay."""
        return {
            "world_model": self.wm.state_dict(),
            "policy": self.policy.state_dict(),
            "critic": self.critic.state_dict(),
            "world_model_optimizer": self.wm_optimizer.state_dict(),
            "policy_optimizer": self.policy_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "world_model_updates": self.world_model_updates,
            "policy_updates": self.policy_updates,
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore model and optimizer states; the caller validates the task and config."""
        expected = set(self.state_dict())
        if set(state) != expected:
            raise ValueError(f"Agent checkpoint keys differ: {set(state) ^ expected}")
        for name in ("world_model_updates", "policy_updates"):
            if type(state[name]) is not int or state[name] < 0:
                raise ValueError(f"Checkpoint {name} must be a nonnegative integer")
        self.wm.load_state_dict(state["world_model"], strict=True)
        self.policy.load_state_dict(state["policy"], strict=True)
        self.policy.validate_normalization()
        self.critic.load_state_dict(state["critic"], strict=True)
        for name, module in (
            ("world_model", self.wm),
            ("policy", self.policy),
            ("critic", self.critic),
        ):
            for key, value in module.state_dict().items():
                _finite(f"checkpoint {name}.{key}", value)
        _load_optimizer(self.wm_optimizer, state["world_model_optimizer"])
        _load_optimizer(self.policy_optimizer, state["policy_optimizer"])
        _load_optimizer(self.critic_optimizer, state["critic_optimizer"])
        self._world_model_ok.fill_(True)
        if self._world_model_graph is not None:
            # Optimizer restore replaces its moment buffers. The next capture
            # must reference those new allocations and the restored learning rate.
            self._world_model_graph = WorldModelUpdateGraph(
                self.device, self.wm_optimizer.param_groups[0]["lr"]
            )
        if self._policy_graph is not None:
            self._policy_graph = PolicyUpdateGraph(
                self.device, self.policy_optimizer.param_groups[0]["lr"]
            )
        self.world_model_updates = state["world_model_updates"]
        self.policy_updates = state["policy_updates"]
