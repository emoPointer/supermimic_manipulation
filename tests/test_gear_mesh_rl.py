"""Exercise GearMesh replay, expert holds, imagined rewards and CPU actor export.

Run `uv run pytest -qs tests/test_gear_mesh_rl.py`. Positions use iiwa_link_0,
metres, radians and wxyz quaternions. Only pytest's temporary directory receives
checkpoints. The native task determines real success.
"""

from contextlib import closing
from dataclasses import asdict, replace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_from_matrix
from test_opt_learner import _assert_optimizer_state
from test_reward_gradients import check_placement_rewards, command_slopes

from clab.algorithms.supermimic import SuperMimicAgent, SuperMimicConfig
from clab.algorithms.supermimic.buffer import ReplayBuffer
from clab.algorithms.supermimic.networks import ACTOR_INPUT_NORMALIZATION
from clab.cell.names import HOME_POSE_DEG
from clab.cell.robot import robot_spec
from clab.cli import main
from clab.env.make import make_env
from clab.env.task import robot_touches, rotation_z
from clab.expert import object_goal_tcp, top_down
from clab.rl.adapter import KukaAdapter
from clab.rl.collect import _episode_batch
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.export import DeployedKukaPolicy
from clab.rl.kinematics import GripperKinematics, IiwaKinematics
from clab.rl.kuka_mdp import Fields, matrix_to_six
from clab.rl.reset_categories import categories_for
from clab.rl.reset_validation import validate_detailed
from clab.rl.tasks.gear_mesh import geometry as geo
from clab.rl.tasks.gear_mesh.binding import CONTACT_CAPACITY, TASK_BINDING
from clab.rl.tasks.gear_mesh.mdp import GearMeshMDP
from clab.tasks.gear_mesh import task


@torch.no_grad()
def test_expert_targets_and_history():
    cfg = make_train_env_cfg("gear_mesh", 4, play=True)
    assert (cfg.sim.nconmax, cfg.sim.njmax) == (512, 2048)
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        obs, _ = env.reset()
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        ctx = task.expert(env).ctx
        task._reset_bias(ctx, torch.arange(4))
        history = obs["actor"]
        assert (mdp.frame_dim, mdp.obs_dim) == (54, 270)
        assert mdp.error_floor[mdp.delta.slices["gear_q"]].item() == pytest.approx(1e-3)
        fixed_error = actor_error = 0.0
        for i in range(6):
            action = (torch.arange(28).reshape(4, 7) + i).sin() * 0.2
            obs, _, term, trunc, _ = env.step(action)
            assert not (term | trunc).any()
            state, context = adapter.read()
            gear, gear_R, base, base_R, q = mdp._pose(state, context)
            ctx.update()
            _, measured = ctx.pose("gear_base", "fixed_gear")
            fixed = geo.fixed_rotation(base_R, q)
            fixed_error = max(fixed_error, (fixed - measured).abs().max().item())
            position, yaw = task.grasp(ctx)
            torch.testing.assert_close(geo.grasp_pose(gear, base_R), (position, top_down(yaw)))
            offset, _, phase = geo.assembly_errors(gear, gear_R, base, base_R, q)
            target_R = rotation_z(task.planar_yaw(gear_R) - phase)
            goal = object_goal_tcp(ctx, "gear", gear - offset, target_R)
            torch.testing.assert_close(goal, task._goal(ctx, 0.0), atol=2e-6, rtol=0)
            history = mdp.advance_obs(history, state, action, context)
            actor_error = max(actor_error, (history - obs["actor"]).abs().max().item())
            assert torch.equal(obs["critic"], mdp.critic_features(state, context, obs["actor"]))
        print("fixed rotation, history max errors", fixed_error, actor_error)
        assert fixed_error < 1e-6 and actor_error <= 1e-5


@pytest.fixture(scope="module")
def mdp():
    gripper = GripperKinematics(robot_spec().compile(), prefix="")
    return GearMeshMDP(gripper, Fields(TASK_BINDING.context_fields))


def _held(mdp, n=1):
    s, c = torch.zeros(n, mdp.state_dim), torch.zeros(n, mdp.context_dim)
    g, h = mdp.state.get, mdp.context.get
    q = g(s, "arm_q")
    q.copy_(s.new_tensor(HOME_POSE_DEG).deg2rad())
    g(s, "q_des").copy_(q)
    tcp, wrist = IiwaKinematics.tcp_pose(q)
    g(s, "setpoint_position").copy_(tcp)
    g(s, "setpoint_rotation").copy_(matrix_to_six(wrist))
    g(s, "gripper_q").copy_(0.54 * s.new_tensor((1, 0, 1, -1) * 2))
    gear = g(s, "object_position")
    gear.copy_(tcp - s.new_tensor((0, 0, task.GRASP_Z)))
    g(s, "object_rotation").copy_(matrix_to_six(torch.eye(3)))
    g(s, "gear_q").fill_(geo.PITCH / 2)
    h(c, "fixture_position").copy_(gear - s.new_tensor((task.CENTRE_DISTANCE / 2, 0, task.SEAT_Z)))
    h(c, "fixture_rotation").copy_(matrix_to_six(torch.eye(3)))
    assert mdp._grasp(s, mdp._pose(s, c))[0].eq(1).all()
    return s, c


def test_reward_order_and_gripper_gradients(mdp):
    s, c = _held(mdp)
    hover = c.clone()
    mdp.context.get(hover, "fixture_position")[:, 2] -= task.HOVER
    opened = s.clone()
    mdp.state.get(opened, "gripper_q").zero_()
    check_placement_rewards(mdp, s, s, opened, hover, c, c)
    high, early = command_slopes(mdp, s, s, hover, (-0.5, 0.5))
    low, placed = command_slopes(mdp, s, s, c, (-0.5, 0.5))
    released, _ = command_slopes(mdp, opened, opened, c, (0.5,))
    assert high[0] < low[0] < low[1] < released[0] and released[0] - high[0] >= 0.008
    torch.testing.assert_close(early, torch.full_like(early, -0.0125))
    torch.testing.assert_close(placed, torch.full_like(placed, 0.005))
    empty = s.clone()
    mdp.state.get(empty, "gripper_q").copy_(0.8 * s.new_tensor((1, 0, 1, -1) * 2))
    assert not mdp._grasp(empty, mdp._pose(empty, hover))[0].any()
    mdp.state.get(empty, "object_position")[:, 0] += 0.10
    _, approach = command_slopes(mdp, empty, empty, hover, (-0.5,))
    torch.testing.assert_close(approach, torch.full_like(approach, 0.005))


@pytest.mark.parametrize("xy,yaw", [(0, 0), (0.04, 0), (0, 0.13)])
def test_vertical_guidance(mdp, xy, yaw):
    heights = torch.linspace(0, task.HOVER, 46)
    s, c = _held(mdp, len(heights))
    base = mdp.context.get(c, "fixture_position")
    base[:, 2] -= heights
    base[:, 0] += xy
    mdp.state.get(s, "gear_q").add_(yaw)
    a = s.new_zeros(len(s), 7)
    a[:, 6] = -1
    reward = mdp._task_reward(s, a, s.requires_grad_(), c)
    (grad,) = torch.autograd.grad(reward.sum(), s)
    dz = mdp.state.get(grad, "object_position")[:, 2]
    if not (xy or yaw):
        assert (reward.diff() < 0).all() and (dz[1:] < 0).all(), dz
    else:
        # The continuous goal is slightly below HOVER for any finite misalignment.
        assert (dz[:40] > 0).all(), dz


def test_tooth_period_and_alignment_gradient(mdp):
    s, c = _held(mdp, 36)
    angles = torch.arange(task.TEETH).repeat_interleave(2) * geo.PITCH
    angles += torch.tensor([-0.04, 0.04]).repeat(task.TEETH)
    mdp.state.get(s, "object_rotation").copy_(matrix_to_six(rotation_z(angles)))
    mdp.context.get(c, "fixture_position")[:, 2] -= task.ENTRY
    a = torch.zeros(36, 7)
    a[:, 6] = -1
    reward = mdp._task_reward(s, a, s.requires_grad_(), c)
    (grad,) = torch.autograd.grad(reward.sum(), s)
    dq = mdp.state.get(grad, "gear_q").reshape(-1, 2)
    assert (dq[:, 0] > 0).all() and (dq[:, 1] < 0).all()
    torch.testing.assert_close(reward, reward[0].expand_as(reward), rtol=0, atol=1e-6)


def test_candidate_and_streak(mdp):
    s, c = _held(mdp, 8)
    g = mdp.state.get
    g(s, "gripper_q")[1:].zero_()
    g(s, "object_position")[2, 2] += 0.0061
    g(s, "object_position")[3, 0] += 0.0041
    g(s, "gear_q")[4] += 0.081
    g(s, "object_velocity")[5, 0] = 0.031
    g(s, "object_velocity")[6, 3] = 0.51
    g(s, "object_position")[7] += s.new_tensor((0.0039, 0, 0.0059))
    g(s, "gear_q")[7] += 0.079
    assert mdp._candidate(s, c).tolist() == [0, 1, 0, 0, 0, 0, 0, 1]
    s, c = s[1:2], c[1:2]
    a = torch.zeros(1, 7)
    a[:, 6] = 1
    g(s, "previous_action").copy_(a)
    rewards = []
    for i in range(11):
        post = mdp.integrate(s, torch.zeros(1, mdp.delta_dim), a, c)
        reward, done = mdp.reward(s, a, post, c)
        assert done.item() == (i >= 9) and g(post, "success_count").item() == i + 1
        rewards.append(reward.item())
        s = post
    assert rewards[9] - rewards[8] == pytest.approx(10)
    assert rewards[10] == pytest.approx(rewards[8])


def test_training_step_restore_and_export(tmp_path):
    cfg = make_train_env_cfg("gear_mesh", 4)
    assert (cfg.sim.nconmax, cfg.sim.njmax) == CONTACT_CAPACITY
    fallen = cfg.terminations["object_fell"]
    assert fallen.time_out and fallen.params["entity_name"] == "gear"
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        assert env.sim.mj_data.ncon == 0
        env.sim.reset()
        env.sim.step()
        assert not env.sim.wp_data.overflow.numpy().any()
        obs, _ = env.reset()
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        s, c = adapter.read()
        assert torch.equal(mdp.critic_features(s, c, obs["actor"]), obs["critic"])
        assert mdp.context.get(c, "fixed_inertia")[:, 0].std() > 0
        assert adapter.validate_observation(s, c, obs["actor"]) <= 1e-5
        action = torch.linspace(-1, 1, 28).reshape(4, 7)
        next_obs, reward, term, trunc, _ = env.step(action)
        post = adapter.post_step()
        assert not (term | trunc | adapter.step_overflow.bool()).any()
        delta = mdp.targets(s, post)
        rebuilt = mdp.integrate(s, delta, action, c)
        for key in ("gear_q", "gear_dq"):
            torch.testing.assert_close(mdp.state.get(rebuilt, key), mdp.state.get(post, key))

    cfg = SuperMimicConfig(
        wm_hidden=(32,),
        policy_hidden=(16,),
        critic_hidden=(16,),
        wm_window=1,
        horizon=2,
        wm_batch_size=4,
        policy_batch_size=4,
        critic_epochs=1,
        critic_minibatches=1,
        amp="none",
        tf32=False,
    )
    agent = SuperMimicAgent(mdp, cfg, "cpu")
    buffer = ReplayBuffer(1, 4, mdp.state_dim, 7, mdp.context_dim, mdp.obs_dim, "cpu")
    buffer.add(
        dict(
            s=s,
            a=action,
            s1=post,
            obs=obs["actor"],
            context=c,
            reward=reward,
            terminated=term,
            truncated=trunc,
        )
    )
    agent.observe_actor_observation(next_obs["actor"])
    agent.observe_transitions(s[None], post[None], action[None], c[None], ~term[None])
    wm = agent.update_world_model(buffer)
    agent.check_world_model_updates()
    policy = agent.update_policy(buffer)
    assert all(torch.isfinite(v) for v in (*wm.values(), *policy.values()))
    checkpoint, bundle = tmp_path / "model.pt", tmp_path / "actor.pt"
    torch.save(
        dict(
            algorithm="supermimic",
            task="gear_mesh",
            config=asdict(cfg),
            agent=agent.state_dict(),
            actor_input_normalization=ACTOR_INPUT_NORMALIZATION,
        ),
        checkpoint,
    )
    restored = SuperMimicAgent(mdp, cfg, "cpu")
    restored.load_state_dict(torch.load(checkpoint, weights_only=True)["agent"])
    assert restored.world_model_updates == restored.policy_updates == 1
    loaded, expected = restored.state_dict(), agent.state_dict()
    for key in ("world_model", "policy", "critic"):
        torch.testing.assert_close(loaded[key], expected[key], rtol=0, atol=0)
        _assert_optimizer_state(loaded[key + "_optimizer"], expected[key + "_optimizer"])
    main(["export", "policy", "--checkpoint", str(checkpoint), "--output", str(bundle)])
    deployed = DeployedKukaPolicy(bundle)
    assert deployed.config["frame_dim"] == 54 and deployed.config.get("extra_dim", 0) == 0
    position, rotation = IiwaKinematics.tcp_pose(mdp.state.get(s, "arm_q"))
    for history in (obs["actor"], next_obs["actor"]):
        raw, _ = deployed.act(history[0, -54:], position[0], quat_from_matrix(rotation)[0])
        torch.testing.assert_close(raw, restored.policy(history[:1])[0], atol=1e-6, rtol=0)


@torch.no_grad()
def test_expert_candidates_holds_and_release(tmp_path):
    """Use the collector's varied trajectories and keep every frame, including open and retreat."""
    categories = categories_for("gear_mesh")
    assert list(categories) == [
        "approach",
        "pre_grasp",
        "grasped_on_table",
        "grasped_in_air",
        "entry",
        "seated",
    ]
    seeds = list(range(4))
    with closing(make_env(task.TASK, num_envs=4, device="cpu")) as env:
        env.cfg.auto_reset = False
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        frames = []

        def observe(env):
            # The adapter's native recorder has already called task.success once this step.
            native = adapter.native_candidate.clone()
            state, context = adapter.read()
            frames.append((native, robot_touches(env, "gear"), state, context))
            return native

        rows, outcomes, retry, _ = _episode_batch(
            env, replace(task.TASK, success=observe), categories, seeds
        )
        assert not retry and outcomes["success"] == 4, outcomes
        native, contact, state, context = (torch.cat(xs) for xs in zip(*frames, strict=True))
        candidate = mdp._candidate(state, context).bool()
        print(
            "frames, native, recalled, contact, contact FP, all FP",
            len(state),
            native.sum().item(),
            candidate[native].sum().item(),
            contact.sum().item(),
            candidate[contact].sum().item(),
            candidate[~native].sum().item(),
        )
        assert native.sum() >= 40 and contact.any()
        assert candidate[native].all() and not candidate[contact].any()
        assert set(rows) == set(categories)
        for name, fields in rows.items():
            assert sorted(fields["seed"].tolist()) == seeds
            report = validate_detailed(env, fields, name)
            assert report["accepted"].all(), (name, report)
        print("accepted 24/24 expert snapshots")
        meta = dict(controller="imp", physics_dt=env.physics_dt, policy_dt=env.step_dt)
    bank = tmp_path / "bank.pt"
    torch.save(dict(task="gear_mesh", categories=list(categories), states=rows, meta=meta), bank)
    cfg = make_train_env_cfg(
        "gear_mesh", 4, bank, play=True, forced_category=6, episode_seeds=seeds
    )
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        env.reset()
        assert torch.equal(env.sim.data.qpos[:], rows["seated"]["qpos"])
        action = torch.zeros(4, 7)
        action[:, 6] = 1
        steps = torch.zeros(4, dtype=torch.long)
        for step in range(1, 31):
            _, _, term, trunc, _ = env.step(action)
            success = env.termination_manager.get_term("success")
            assert not ((term & ~success) | trunc).any()
            steps[(steps == 0) & success] = step
            if steps.all():
                break
        print("seated seeds and native ten-step success", rows["seated"]["seed"], steps)
        assert (steps >= 10).all()
