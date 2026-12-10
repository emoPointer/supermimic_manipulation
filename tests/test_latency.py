"""Check 50 ms KUKA control latency against eval100-v2 and the live CPU plant.

Run `uv run pytest -q -s tests/test_latency.py` on CPU. The temporary bank
contains a box held in air by the native expert. Positions are in iiwa_link_0
(metres), controller rotations use base axes, and tendon targets are radians.
"""

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.control.actions import arm_term
from clab.control.arm import rotation_from_vector
from clab.env.make import make_env, reset_episodes
from clab.env.task import robot_touches
from clab.eval.dynamics import EvalDynamicsCfg, sample
from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.kinematics import SetpointState, propagate_setpoint
from clab.rl.resets import snapshot
from clab.tasks import load_task


@pytest.fixture(scope="module")
def grasp_bank(tmp_path_factory):
    task = load_task("box_in_bin")
    env = make_env(task, num_envs=1, device="cpu")
    try:
        reset_episodes(env, [0])
        expert = task.expert(env)
        expert.reset()
        for _ in range(round(task.horizon_s / env.step_dt)):
            env.step(expert.act())
            if expert.phase_name(0) == "place_carry":
                break
        assert expert.phase_name(0) == "place_carry" and robot_touches(env, "box").all()
        rows = snapshot(env, torch.tensor([0]))
        bank = dict(task=task.name, categories=["grasped_in_air"], states={"grasped_in_air": rows},
                    meta=dict(controller="imp", physics_dt=env.physics_dt, policy_dt=env.step_dt))
        path = tmp_path_factory.mktemp("latency") / "bank.pt"
        torch.save(bank, path)
        return path
    finally:
        env.close()


def test_latency_off_matches_native_command_and_dimensions():
    from clab.control.actions import ImpCartesianAction

    cfg = make_train_env_cfg("box_in_bin", 2, play=True, episode_seeds=[0, 1])
    assert cfg.actions["arm"].latency_steps == (0,)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        adapter, arm = KukaAdapter(env), arm_term(env)
        mdp = adapter.mdp
        assert (mdp.state_dim, mdp.context_dim, mdp.input_dim, mdp.critic_dim) == (91, 160, 262, 506)
        assert (mdp.obs_dim, mdp.delta_dim) == (255, 63)
        assert "latency" not in mdp.context.slices and "latency_steps" not in mdp.contract()
        for action in (torch.linspace(-2, 2, 14).reshape(2, 7), torch.ones(2, 7)):
            # Apply identical raw commands at the same measured TCP using the upstream term.
            arm.process_actions(action)
            fields = (arm.controller.target_position, arm.controller.target_rotation, arm._gripper_goal)
            actual = tuple(x.clone() for x in fields)
            ImpCartesianAction.process_actions(arm, action)
            torch.testing.assert_close(actual, fields, atol=0, rtol=0)
            env.step(action)
    finally:
        env.close()


@pytest.mark.parametrize(("latency_steps", "play"), [((1,), True), ((0, 1), False)])
def test_latency_real_and_imagined_commands(grasp_bank, latency_steps, play):
    seeds = [17, 43, 29, 57]
    categories = [0, 1, 1, 0]
    cfg = make_train_env_cfg("box_in_bin", 4, grasp_bank, play=play, forced_category=categories,
                             episode_seeds=seeds, latency_steps=latency_steps)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        arm, adapter = arm_term(env), KukaAdapter(env)
        mdp = adapter.mdp
        flags = torch.tensor([sample(EvalDynamicsCfg(latency_steps=latency_steps), seed, ())["latency_steps"]
                              for seed in seeds], dtype=torch.bool)
        if latency_steps == (0, 1):
            assert flags.any() and not flags.all()
        torch.testing.assert_close(arm.latency, flags)
        held = torch.tensor(categories, dtype=torch.bool) & flags
        assert held.any()
        state, context = adapter.read(obs)
        obs_error = adapter.validate_observation(state, context, obs["actor"])
        torch.testing.assert_close(mdp.context.get(context, "latency")[:, 0], flags.float())
        assert (mdp.state_dim, mdp.context_dim, mdp.input_dim, mdp.critic_dim) == (91, 161, 263, 507)
        pending = torch.zeros(4, 7)
        pending[:, 6] = -torch.tensor(categories)
        generator = torch.Generator().manual_seed(629)
        setpoint_error = full_precision_error = 0.0
        for step in range(4):
            action = 2 * torch.randn(4, 7, generator=generator)
            action[:, 6] = 1. if step % 2 == 0 else -1.
            applied = torch.where(flags[:, None], pending, action)
            features, predicted, tendon = mdp.command_inputs(state, action, context)
            delta = applied[:, :6].clamp(-1, 1)
            scale = action.new_tensor([0.02] * 3 + [0.1] * 3)
            torch.testing.assert_close(mdp.input.get(features, "relative_delta"), delta * scale, rtol=0, atol=0)
            torch.testing.assert_close(mdp.input.get(features, "commands_open"), (applied[:, 6:] >= 0).float())

            p, rotation = arm.controller.tcp_pose(arm.joint_state()[0])
            turn = rotation_from_vector(0.1 * delta[:, 3:].to(p.dtype))
            expected_pos = p + 0.02 * delta[:, :3].to(p.dtype)
            expected_rot = turn @ rotation
            ctrl = arm.controller
            replica = propagate_setpoint(
                SetpointState(ctrl.setpoint_position, ctrl.setpoint_rotation, ctrl.setpoint_velocity),
                expected_pos, expected_rot, arm.cfg,
            )
            box_z = env.scene["box"].data.root_link_pos_w[:, 2].clone()
            obs, _, terminated, truncated, _ = env.step(action)
            assert not (terminated | truncated).any()
            torch.testing.assert_close(arm.controller.target_position, expected_pos, rtol=0, atol=0)
            torch.testing.assert_close(arm.controller.target_rotation, expected_rot, rtol=0, atol=0)
            torch.testing.assert_close(arm._gripper_goal, 0.8 * (applied[:, 6:] < 0).float())
            if step == 0:
                assert robot_touches(env, "box")[held].all()
                assert (env.scene["box"].data.root_link_pos_w[held, 2] - box_z[held]).abs().max() < 0.005
            for actual, expected in ((predicted.position, arm.controller.setpoint_position),
                                     (predicted.rotation, arm.controller.setpoint_rotation),
                                     (predicted.velocity, arm.controller.setpoint_velocity),
                                     (tendon, arm._gripper_target)):
                setpoint_error = max(setpoint_error, (actual - expected).abs().max().item())
            for actual, expected in ((replica.position, ctrl.setpoint_position),
                                     (replica.rotation, ctrl.setpoint_rotation),
                                     (replica.velocity, ctrl.setpoint_velocity)):
                full_precision_error = max(full_precision_error, (actual - expected).abs().max().item())
            post = adapter.post_step()
            integrated = mdp.integrate(state, mdp.targets(state, post), action, context)
            torch.testing.assert_close(integrated, post, rtol=0, atol=1e-5)
            torch.testing.assert_close(mdp.state.get(post, "previous_action"), action, rtol=0, atol=0)
            state, next_context = adapter.read(obs)
            torch.testing.assert_close(next_context, context, rtol=0, atol=0)
            obs_error = max(obs_error, adapter.validate_observation(state, context, obs["actor"]))
            pending = action
        assert setpoint_error <= 1e-5
        assert full_precision_error <= (1e-9 if play else 1e-5)
        print(f"latency={latency_steps} actor_error={obs_error:.9g} packed_setpoint_error={setpoint_error:.9g} "
              f"controller_setpoint_error={full_precision_error:.9g}")
    finally:
        env.close()


def test_gradient_reaches_the_issued_action_one_step_later():
    cfg = make_train_env_cfg("box_in_bin", 2, play=True, latency_steps=(1,), episode_seeds=[0, 1])
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        obs, _ = env.reset()
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        state, context = adapter.read()
        first = torch.full((2, 7), 0.01, requires_grad=True)
        delta = torch.zeros(2, mdp.delta_dim)
        history = obs["actor"]
        for index, issued in enumerate((first, -torch.ones_like(first))):
            _, new, tendon = mdp.command_inputs(state, issued, context)
            state, _, _, history = mdp.imagine_endpoint(state, issued, context, history, delta, new, tendon)
            position = mdp.state.get(state, "setpoint_position")
            grad, = torch.autograd.grad(position.sum(), first, retain_graph=True)
            assert torch.isfinite(grad).all()
            if index == 0:
                assert torch.count_nonzero(grad) == 0
            else:
                assert (grad[:, :3].abs() > 0).all()
        print(f"two-step TCP setpoint gradient max={grad.abs().max().item():.9g}")
    finally:
        env.close()


def test_masked_latency_reset_preserves_survivors_and_grasp(grasp_bank, monkeypatch):
    cfg = make_train_env_cfg("box_in_bin", 4, grasp_bank, forced_category=[0, 1, 0, 1],
                             episode_seeds=[3, 11, 9, 0], latency_steps=(0, 1))
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        arm = arm_term(env)
        reset = env.event_manager.get_term_cfg("reset_from_bank").func
        mask = torch.tensor([False, True, False, True])
        issued = torch.ones(4, 7)
        arm.process_actions(issued)
        assert arm.latency.tolist() == [True, False, True, False]

        def host_read(*args, **kwargs):
            pytest.fail("The captured reset or command read a tensor on the host")

        with torch.random.fork_rng(devices=[]), monkeypatch.context() as graph_body:
            torch.random.default_generator.manual_seed(1)
            for name in ("item", "__bool__", "tolist", "cpu", "numpy"):
                graph_body.setattr(torch.Tensor, name, host_read)
            arm.reset_masked(mask, reset.goal, reset.target, reset.category, reset.source_row)
            pending = arm.pending_action.clone()
            arm.process_actions(issued)  # The new issue asks every world to open.

        assert arm.latency.tolist() == [True, True, True, False]
        torch.testing.assert_close(pending[~mask], issued[~mask], rtol=0, atol=0)
        torch.testing.assert_close(pending[mask, :6], torch.zeros(2, 6), rtol=0, atol=0)
        torch.testing.assert_close(pending[mask, 6], -torch.ones(2), rtol=0, atol=0)
        torch.testing.assert_close(arm._gripper_goal[:, 0], torch.tensor([0., 0.8, 0., 0.]))
    finally:
        env.close()
