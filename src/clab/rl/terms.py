"""Signals for KUKA policy steps, measured in iiwa_link_0 (metres, radians, wxyz).

`actor_observation(env, "box_in_bin")` returns the clean measured frame before
corruption and history. Native contacts determine grasp and success. The world
model owns its geometric contact proxies and additional imagined rewards.
"""

import torch
from mjlab.envs.mdp.terminations import time_out
from mjlab.managers.recorder_manager import RecorderTerm

from clab.control.actions import arm_term
from clab.rl.adapter import NativeSuccessHold, capture_state
from clab.rl.kinematics import guard_margins, spring_load
from clab.rl.tasks import TASK_BINDINGS


def _measurements(env, task_name):
    if not hasattr(env, "_kuka_measurements"):
        env._kuka_measurements = TASK_BINDINGS[task_name].measurements(env)
    return env._kuka_measurements


def actor_observation(env, task_name):
    return _measurements(env, task_name).observation(env)


def critic_observation(env, task_name):
    # mjlab infers the dimension before assigning the observation and termination managers.
    if not hasattr(env, "termination_manager"):
        task = TASK_BINDINGS[task_name]
        context_dim = sum(w for _, w in task.context_fields)
        context_dim += int(1 in env.cfg.actions["arm"].latency_steps)
        width = task.mdp.critic_width(context_dim)
        return torch.zeros(env.num_envs, width, device=env.device)
    state, context = capture_state(env)
    history = env.observation_manager._group_obs_term_history_buffer["actor"]["frame"].buffer
    return env._kuka_mdp_capture.mdp.critic_features(state, context, history.flatten(1))


class TrainingSuccess(NativeSuccessHold):
    def __call__(self, env, predicate):
        # ManagerBasedRlEnv normally forwards poses only after its reset block.
        # Evaluate the native predicate at the just-integrated pose, like the expert.
        env.sim.forward()
        super().__call__(env, predicate)
        self.counter.masked_fill_(arm_term(env).stopped, 0)
        return self.counter >= self.required_steps


def success_reward(env):
    return env.termination_manager.get_term("success").float()


def object_fell(env, entity_name: str | tuple[str, ...], min_z: float = -0.25) -> torch.Tensor:
    if isinstance(entity_name, tuple):
        return torch.stack([object_fell(env, name, min_z) for name in entity_name]).any(0)
    return env.scene[entity_name].data.root_link_pos_w[:, 2] < min_z


def expired(env):
    return time_out(env) & ~env.termination_manager.get_term("success") & ~arm_term(env).stopped


def hard_stop(env):
    arm = arm_term(env)
    return arm.stopped & ~arm.nonfinite


def nonfinite(env):
    return arm_term(env).nonfinite


def action_l2(env):
    return env.action_manager.action.square().sum(-1)


def action_rate(env):
    return (env.action_manager.action - env.action_manager.prev_action).square().sum(-1)


def joint_vel(env):
    return arm_term(env).joint_state()[1].square().sum(-1)


def reaching(env, task_name):
    return _measurements(env, task_name).manipulation(env)[0]


def transport(env, task_name):
    return _measurements(env, task_name).manipulation(env)[1]


def workspace_cost(env):
    margins = guard_margins(arm_term(env).joint_state()[0]).workspace
    return torch.relu(1 - margins / 0.03).square().sum(-1)


def spring_cost(env):
    arm = arm_term(env)
    load = spring_load(arm.joint_state()[0], arm.controller.q_des, arm.controller.qdot_des)
    return (torch.relu(load - 0.6) / 0.4).square().sum(-1).float()


class EpisodeOutcomes(RecorderTerm):
    """Count completed episodes and preserve each finishing world's physical stop causes."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        reset = env.event_manager.get_term_cfg("reset_from_bank").func
        self.kinds = torch.arange(reset.num_categories, device=env.device)
        arm = arm_term(env)
        self.stop_causes = {
            "guard": arm.would_stop_guard,
            "contact": arm.would_stop_contact,
            "infeasible": arm.would_stop_infeasible,
        }
        env.extras["stop_causes"] = {
            cause: torch.zeros_like(flags) for cause, flags in self.stop_causes.items()
        }

    def record_pre_reset(self, env_ids):
        env = self._env
        categories = env.extras["reset_category"][env_ids]
        membership = categories[:, None] == self.kinds
        success = env.termination_manager.get_term("success")[env_ids]
        arm = arm_term(env)
        warnings = arm.would_stop[env_ids]
        returns = sum(env.reward_manager._episode_sums.values())[env_ids]
        counts = {
            "episodes": membership.sum(0),
            "successes": (success[:, None] & membership).sum(0),
            "would_stops": (warnings[:, None] & membership).sum(0),
            "return_sum": torch.where(membership, returns[:, None], 0).sum(0),
        }
        log = env.extras["log"]
        log["Train/would_stop_rate"] = warnings.float().mean()
        for cause, flags in self.stop_causes.items():
            env.extras["stop_causes"][cause].copy_(flags)
            finished = flags[env_ids]
            counts[cause + "_stops"] = (finished[:, None] & membership).sum(0)
            log[f"Train/would_stop_{cause}_rate"] = finished.float().mean()
        fields = ("episodes", "successes", "would_stops", "guard_stops", "contact_stops", "infeasible_stops", "return_sum")
        log["episode_totals"] = torch.stack([counts[field] for field in fields], -1)
        for name, by_kind in counts.items():
            for kind, value in enumerate(by_kind.unbind()):
                log[f"Episode_Metrics/type_{kind}_{name}"] = value
