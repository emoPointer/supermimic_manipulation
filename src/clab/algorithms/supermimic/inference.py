"""Load the deterministic KUKA actor and its running observation normalizer.

Use `load_policy(env, checkpoint, task_name="box_in_bin")(env.obs_buf)` with
a clean evaluation environment. Actions are relative TCP commands in base axes
and a binary gripper command. The evaluator owns resets and success accounting.
"""

from pathlib import Path

import torch

from .config import SuperMimicConfig
from .networks import ACTOR_INPUT_NORMALIZATION, Policy


class SuperMimicPolicy:
    """Frozen deterministic actor with the task's unchanged observation budget."""

    def __init__(self, actor, num_envs, obs_dim, action_dim):
        self.actor = actor.eval().requires_grad_(False)
        self.num_envs = num_envs
        self.obs_dim, self.action_dim = obs_dim, action_dim

    @torch.inference_mode()
    def __call__(self, observations):
        obs = observations.get("actor")
        if not isinstance(obs, torch.Tensor) or obs.shape != (self.num_envs, self.obs_dim):
            raise ValueError(
                f"SuperMimic actor input must have shape ({self.num_envs}, {self.obs_dim})"
            )
        if obs.dtype != torch.float32 or not bool(torch.isfinite(obs).all()):
            raise ValueError("SuperMimic actor input must be finite float32")
        action = self.actor(obs)
        if action.shape != (self.num_envs, self.action_dim) or not bool(
            torch.isfinite(action).all()
        ):
            raise RuntimeError("SuperMimic actor produced actions outside the task tensor contract")
        return action


def load_policy(env, checkpoint: Path, *, task_name: str):
    """Restore the deterministic actor and its saved observation normalizer for evaluation."""
    obs_dim, = env.observation_manager.group_obs_dim["actor"]
    action_dim = env.action_manager.total_action_dim
    state = torch.load(checkpoint, map_location=env.device, weights_only=True)
    if not isinstance(state, dict) or state.get("algorithm") != "supermimic":
        raise ValueError("Expected an explicit SuperMimic checkpoint")
    if state.get("task") != task_name:
        raise ValueError("Checkpoint/current SuperMimic task mismatch")
    if state.get("actor_input_normalization") != ACTOR_INPUT_NORMALIZATION:
        raise ValueError("This actor requires the saved observation normalization")
    if not isinstance(state.get("config"), dict):
        raise ValueError("SuperMimic checkpoint requires its algorithm configuration")
    config = SuperMimicConfig(**state["config"])
    agent = state.get("agent")
    if not isinstance(agent, dict) or not isinstance(agent.get("policy"), dict):
        raise ValueError("SuperMimic checkpoint lacks its actor state")
    actor = Policy(obs_dim, action_dim, config.policy_hidden, amp=config.amp).to(env.device)
    actor.load_state_dict(agent["policy"], strict=True)
    if any(not bool(torch.isfinite(value).all()) for value in actor.state_dict().values()):
        raise ValueError("SuperMimic checkpoint has non-finite actor values")
    actor.validate_normalization()
    return SuperMimicPolicy(actor, env.num_envs, obs_dim, action_dim)
