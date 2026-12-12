"""CPU checks for tee_place replay, imagination, expert holds and policy export.

Run uv run pytest -qs tests/test_tee_place_rl.py. Poses use iiwa_link_0,
metres, radians and wxyz. The expert and native predicates come from CLab.
"""

import math
from contextlib import closing
from dataclasses import replace

import mujoco
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_from_matrix

from clab.algorithms.supermimic.agent import SuperMimicAgent
from clab.algorithms.supermimic.config import SuperMimicConfig
from clab.algorithms.supermimic.inference import load_policy
from clab.algorithms.supermimic.runner import RunConfig, SuperMimicRunner, finite_tensors
from clab.cell import names
from clab.cell.robot import robot_spec
from clab.control.arm import rotation_from_vector
from clab.env.make import reset_episodes
from clab.env.task import robot_touches, rotation_z, write_state, yaw_quaternion
from clab.expert import top_down
from clab.rl import collect
from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.export import DeployedKukaPolicy, export_policy
from clab.rl.kinematics import GripperKinematics, IiwaKinematics
from clab.rl.kuka_mdp import Fields, matrix_to_six
from clab.rl.reset_categories import categories_for
from clab.rl.reset_validation import DRIFT_LIMIT
from clab.rl.tasks.tee_place.binding import (
    CONTACT_CAPACITY,
    RESET_CATEGORIES,
    TASK_BINDING,
    reset_region_ok,
)
from clab.rl.tasks.tee_place.geometry import tee_goal, tee_grasp_pose
from clab.rl.tasks.tee_place.mdp import TeePlaceMDP
from clab.tasks.tee_place import task


@torch.no_grad()
def test_expert_and_actor_history():
    cfg = make_train_env_cfg("tee_place", 2, play=True)
    assert (cfg.sim.nconmax, cfg.sim.njmax) == (task.TASK.nconmax, task.TASK.njmax)
    assert "object_fell" not in cfg.terminations
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        reset_episodes(env, [47, 53])
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        assert (mdp.frame_dim, mdp.obs_dim, mdp.max_steps) == (51, 255, 500)
        assert TASK_BINDING.capture.task_geoms == ("tee/tee_collision_0", "tee/tee_collision_1")
        ctx = task.expert(env).ctx
        ids = torch.arange(2)
        history = env.obs_buf["actor"].clone()
        errors = []
        for i in range(6):
            tee = torch.tensor([[0.42, 0.1, 0.04], [0.54, -0.1, 0.06]])
            tilt = rotation_from_vector(torch.tensor([[0.22, -0.1, 0], [0.0, 0.0, 0.0]]))
            rotation = rotation_z(torch.tensor([2.9, -3.0]) + i * 0.8) @ tilt
            write_state(env, "tee", ids, tee, quat_from_matrix(rotation))
            target = torch.tensor([[0.65, -0.1, 0.0], [0.45, 0.08, 0.0]])
            write_state(env, "target", ids, target, yaw_quaternion(torch.tensor([-3.0, 2.8]) - i))
            env.sim.forward()
            action = (ids[:, None] + torch.arange(7) + i).float().sin()
            obs, _, terminated, truncated, _ = env.step(action)
            assert not (terminated | truncated).any()
            s, c = adapter.read()
            pose = mdp._pose(s, c)
            task.plan_turn(ctx, ids)
            p, yaw = task.grasp(ctx)
            gp, gr = tee_grasp_pose(*pose)
            goal, _ = tee_goal(pose[2])
            history = mdp.advance_obs(history, s, action, c)
            errors.append(
                torch.stack(
                    [
                        (p - gp).norm(dim=-1).max(),
                        (top_down(yaw) - gr).abs().max(),
                        (task.goal(ctx) - goal).norm(dim=-1).max(),
                        (history - obs["actor"]).abs().max(),
                    ]
                )
            )
            adapter.validate_observation(s, c, obs["actor"])
        maxima = torch.stack(errors).amax(0)
        print("grasp, wrist, goal, actor maxima", maxima.tolist())
        assert maxima.max() <= 1e-5


@pytest.fixture(scope="module")
def mdp():
    return TeePlaceMDP(
        GripperKinematics(robot_spec().compile(), prefix=""),
        Fields((("fixture_position", 3), ("fixture_rotation", 6))),
    )


def pinch(mdp, n):
    """At home the opposed jaws span base y. Turn the stem to match."""
    s = torch.zeros(n, mdp.state_dim, dtype=torch.float64)
    g = mdp.state.get
    q = g(s, "arm_q")
    q.copy_(s.new_tensor(names.HOME_POSE_DEG).deg2rad())
    g(s, "q_des").copy_(q)
    tcp, wrist = IiwaKinematics.tcp_pose(q)
    g(s, "setpoint_position").copy_(tcp)
    g(s, "setpoint_rotation").copy_(matrix_to_six(wrist))
    g(s, "gripper_q").copy_(0.45 * s.new_tensor((1, 0, 1, -1) * 2))
    g(s, "object_rotation").copy_(matrix_to_six(rotation_z(s.new_full((n,), math.pi / 2))))
    g(s, "object_position").copy_(tcp - s.new_tensor((-task.GRASP_Y, 0, task.GRASP_HEIGHT)))
    return s


def context(mdp, s, height, xy=0.0, yaw=0.0):
    relative = s.new_zeros(len(s), 3)
    relative[:, 0], relative[:, 2] = xy, height
    target = mdp.state.get(s, "object_position") - relative
    angle = s.new_full((len(s),), math.pi / 2) - yaw
    return torch.cat((target, matrix_to_six(rotation_z(angle))), -1)


def test_turn_and_height_gradients(mdp):
    angles = (
        torch.tensor([-180, -179.99, -90, -15, 0, 15, 90, 179.99, 180], dtype=torch.float64)
        .deg2rad()
        .requires_grad_()
    )
    s = pinch(mdp, len(angles))
    a = s.new_zeros(len(s), 7)
    a[:, 6] = -1
    for height in (0.053, 0.003):
        c = context(mdp, s, height, yaw=angles)
        post = s.clone().requires_grad_()
        reward = mdp._task_reward(s, a, post, c)
        grad, turn = torch.autograd.grad(reward.sum(), (post, angles))
        assert grad.isfinite().all() and turn.isfinite().all()
        assert (turn[1:4] > 0).all() and (turn[5:-1] < 0).all()
        assert (reward[:5].diff() > 0).all() and (reward[4:].diff() < 0).all()
    for xy, yaw, sign in ((0, 0, -1), (0.07, 0, 1), (0, 0.8, 1)):
        z = s.new_tensor([0.0, 0.003, 0.008, 0.014, 0.016, 0.020, 0.03, 0.04, 0.053])
        c = context(mdp, s, z, xy, yaw)
        post = s.clone().requires_grad_()
        reward = mdp._task_reward(s, a, post, c)
        (grad,) = torch.autograd.grad(reward.sum(), post)
        dz = mdp.state.get(grad, "object_position")[:, 2]
        assert (sign * reward.diff() > 0).all()
        assert (sign * dz[1:] > 0).all()


def test_placement_rewards_and_commands(mdp):
    s = pinch(mdp, 4)
    g = mdp.state.get
    c = context(mdp, s, s.new_tensor([0.053, 0.003, 0.003, 0.003]))
    g(s, "gripper_q")[3].zero_()
    assert mdp._grasp(s, mdp._pose(s, c))[0].tolist() == [1, 1, 1, 0]
    a = s.new_zeros(4, 7)
    a[:, 6] = s.new_tensor([-1.5, -1.5, 1, 1])
    g(s, "previous_action").copy_(a)
    reward, done = mdp.reward(s, a, s, c)
    values = reward / (1 - SuperMimicConfig().gamma)
    print("placement", reward.tolist(), values.tolist())
    assert not done.any() and (reward.diff() > 0).all()
    assert 0 < values[0] < values[-1] < 10 and reward[-1] - reward[0] >= 0.008
    a[:, 6] = s.new_tensor([1, -1, 1.5, 1.5])
    cost = mdp._task_reward(s, a.requires_grad_(), s, c)
    (slope,) = torch.autograd.grad(cost.sum(), a)
    torch.testing.assert_close(slope[:, 6], s.new_tensor([-0.0125, 0.005, 0, 0]))
    # Far from the stem an empty closed hand should reopen, even past saturation.
    g(s, "object_position")[:, 0] += 0.12
    a = -torch.ones_like(a, requires_grad=True)
    (slope,) = torch.autograd.grad(mdp._task_reward(s, a, s, c).sum(), a)
    torch.testing.assert_close(slope[:, 6], s.new_full((4,), 0.005))


def test_rare_release_streak_critic(mdp):
    """A nearly absent streak must still have a one-tick scale in the critic."""
    cfg = SuperMimicConfig(
        wm_hidden=(8,), policy_hidden=(8,), critic_hidden=(8,), amp="none", optimizer="adam"
    )
    agent = SuperMimicAgent(mdp, cfg, "cpu")
    norm = agent.critic.norm
    # Match the late run's rare positives without altering the empirical moments.
    s = pinch(mdp, 3).float()
    counts = torch.tensor([0.0, 4.0, 9.0], requires_grad=True)
    mdp.state.get(s, "success_count")[:, 0] = counts
    c = context(mdp, s, 0.0)
    features = mdp.critic_features(s, c, mdp.observe(s, c).repeat(1, 5))
    column = mdp.state_dim - 2  # Last state column after omitting the clock.
    torch.testing.assert_close(features[:, column], counts)
    norm.mean[column] = 0.0022
    norm.var.fill_(0.0114)
    raw = (features - norm.mean) / (norm.var + norm.eps**2).sqrt()
    assert raw[-1, column] > 80
    expected = raw.detach().clone()
    expected[:, column] = counts.detach() - norm.mean[column]
    scaled = norm(features)
    torch.testing.assert_close(scaled, expected, rtol=0, atol=0)
    (grad,) = torch.autograd.grad(scaled[:, column].sum(), counts)
    torch.testing.assert_close(grad, torch.ones_like(counts))
    assert set(norm.state_dict()) == {"mean", "var", "count"}

    # A large estimate can also occur without a streak. Only bootstrap consumers
    # should see the limit, so the unsaturated critic can still fit its target.
    with torch.no_grad():
        agent.critic.net[-1].bias.fill_(-354.0)
    torch.testing.assert_close(agent.critic(features), counts.new_full((3,), -354))
    torch.testing.assert_close(agent._bootstrap_value(features), counts.new_full((3,), -12))


def test_candidate_streak_and_limits(mdp):
    s = pinch(mdp, 7).float()
    g = mdp.state.get
    g(s, "object_position")[:-1, 0] += 0.15
    c = context(mdp, s, 0.0)
    c[1, 0] += task.POSITION_TOL + 0.0001
    c[2, 3:] = matrix_to_six(rotation_z(torch.tensor([math.pi / 2 + task.YAW_TOL + 0.001])))
    tilt = rotation_from_vector(torch.tensor([[0.09, 0.0, 0.0]]))
    g(s, "object_rotation")[3] = matrix_to_six(rotation_z(torch.tensor([math.pi / 2])) @ tilt)
    g(s, "object_velocity")[4, 0] = 0.031
    g(s, "object_velocity")[5, 4] = 0.51
    assert mdp._candidate(s, c).tolist() == [1] + [0] * 6
    a = s.new_zeros(len(s), 7)
    obs = mdp.observe(s, c).repeat(1, 5)
    delta = s.new_zeros(len(s), mdp.delta_dim)
    for i in range(1, 12):
        _, command, tendon = mdp.command_inputs(s, a, c)
        s, reward, done, obs = mdp.imagine_endpoint(s, a, c, obs, delta, command, tendon)
        assert g(s, "success_count").flatten().tolist() == [i] + [0] * 6
        assert done.tolist() == [int(i >= 10)] + [0] * 6
        if i == 1:
            ordinary = reward.clone()
        expected = ordinary.clone()
        if i == 10:
            expected[0] += 10
        torch.testing.assert_close(reward, expected)


def test_capacity_training_and_export(tmp_path):
    cfg = make_train_env_cfg("tee_place", 4, seed=17)
    assert (cfg.sim.nconmax, cfg.sim.njmax) == CONTACT_CAPACITY
    assert cfg.terminations["object_fell"].params == {"entity_name": "tee"}
    assert cfg.terminations["object_fell"].time_out
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        data = mujoco.MjData(env.sim.mj_model)
        mujoco.mj_forward(env.sim.mj_model, data)
        assert data.ncon < cfg.sim.nconmax and data.nefc < cfg.sim.njmax
        env.sim.reset()
        env.sim.step()
        assert not env.sim.data.overflow.any()
        config = SuperMimicConfig(
            wm_hidden=(32,),
            policy_hidden=(16,),
            critic_hidden=(16,),
            amp="none",
            wm_window=1,
            horizon=2,
            wm_batch_size=4,
            policy_batch_size=4,
            critic_epochs=1,
            critic_minibatches=1,
        )
        run = RunConfig(
            compile_world_model=False,
            compile_policy_update=False,
            validation_fraction=0,
            buffer_steps=2,
            warmup_steps=1,
            diagnostic_interval=1,
        )
        with closing(
            SuperMimicRunner(
                env=env,
                adapter=KukaAdapter(env),
                config=config,
                run_config=run,
                output=tmp_path,
                task="tee_place",
                logger="none",
            )
        ) as runner:
            runner.collect(1)
            runner.agent.update_world_model(runner.buffer)
            runner.agent.update_policy(runner.buffer)
            assert runner.agent.world_model_updates == runner.agent.policy_updates == 1
            checkpoint = runner.save()
            loaded = SuperMimicAgent(runner.mdp, config, "cpu")
            loaded.load_state_dict(torch.load(checkpoint, weights_only=True)["agent"])
            assert finite_tensors(loaded.state_dict())
            for module in ("wm", "policy", "critic"):
                torch.testing.assert_close(
                    getattr(loaded, module).state_dict(),
                    getattr(runner.agent, module).state_dict(),
                    atol=0,
                    rtol=0,
                )
            obs = runner.observations
            expected = load_policy(env, checkpoint, task_name="tee_place")(obs)
            torch.testing.assert_close(loaded.policy(obs["actor"]), expected)
            bundle = tmp_path / "actor.pt"
            export_policy(checkpoint, bundle)
            actor = DeployedKukaPolicy(bundle)
            for frame in obs["actor"][0].reshape(5, 51):
                raw, _ = actor.act(frame, [0.4, 0, 0.2], [1, 0, 0, 0])
            torch.testing.assert_close(raw, expected[0])


@torch.no_grad()
def test_expert_collection_and_release(tmp_path, monkeypatch):
    """Observe the collector's own expert run, ending each trace at its first ten-step win."""
    categories = categories_for("tee_place")
    assert list(categories) == [
        "approach",
        "pre_grasp",
        "grasped_on_table",
        "grasped_in_air",
        "over_target",
        "lowered",
    ]
    batch = collect._episode_batch

    def measured_batch(env, native, categories, seeds):
        adapter = KukaAdapter(env)
        trace = []

        def recorded_success(env):
            # KukaAdapter's bare-env recorder has already evaluated native success once.
            won = adapter.native_candidate.clone()
            trace.append((*adapter.read(), won, robot_touches(env, "tee")))
            return won

        result = batch(env, replace(native, success=recorded_success), categories, seeds)
        states, contexts, wins, contacts = (torch.stack(x) for x in zip(*trace, strict=True))
        streak = wins.unfold(0, 10, 1).all(-1)
        assert streak.any(0).all()
        end = streak.int().argmax(0) + 10
        step = torch.arange(len(trace))[:, None]
        active = step < end
        last = active & (step >= end - 10)
        candidates = adapter.mdp._candidate(states.flatten(0, 1), contexts.flatten(0, 1))
        candidates = candidates.view_as(wins).bool()
        print(
            "expert end",
            end.tolist(),
            "recall",
            candidates[last].sum().item(),
            "contact frames",
            contacts[active].sum().item(),
        )
        assert candidates[last].sum() == 40
        assert candidates[active & wins].all()
        assert contacts[active].any() and not candidates[active & contacts].any()
        return result

    monkeypatch.setattr(collect, "_episode_batch", measured_batch)
    bank = collect.collect("tee_place", categories, range(4), 4, "cpu")
    assert bank["meta"]["validation_hold"] == "zero_relative"
    for name, row in bank["meta"]["acceptance"].items():
        assert row["tested"] == row["passed"] == 4, (name, row)
        assert bank["states"][name]["seed"].tolist() == [0, 1, 2, 3]
    path = tmp_path / "bank.pt"
    torch.save(bank, path)
    cfg = make_train_env_cfg("tee_place", 4, path, play=True, forced_category=6)
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        reset_episodes(env, list(range(4)))
        assert reset_region_ok(env, RESET_CATEGORIES["lowered"], DRIFT_LIMIT).all()
        assert not reset_region_ok(env, RESET_CATEGORIES["over_target"], DRIFT_LIMIT).any()
        a = torch.zeros(4, 7)
        a[:, 6] = -1
        for _ in range(10):
            _, _, terminated, truncated, _ = env.step(a)
            assert not (terminated | truncated).any()
        a[:, 6] = 1
        finished = torch.zeros(4, dtype=torch.long)
        for i in range(1, 26):
            env.step(a)
            won = env.termination_manager.get_term("success")
            finished[(finished == 0) & won] = i
            if finished.all():
                break
        print("lowered open to success", finished.tolist())
        assert finished.all()
