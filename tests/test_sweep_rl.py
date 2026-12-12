"""Exercise sweep replay, imagination, expert holds and deployment on CPU.

Run uv run pytest -qs tests/test_sweep_rl.py. Checkpoints and the bank stay
in pytest's temporary directory. Poses are in iiwa_link_0, metres and wxyz.
"""

from contextlib import closing
from dataclasses import replace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_from_matrix
from test_reward_gradients import command_slopes

from clab.algorithms.supermimic import SuperMimicConfig
from clab.algorithms.supermimic.runner import RunConfig, SuperMimicRunner
from clab.cell.names import HOME_POSE_DEG
from clab.cell.robot import robot_spec
from clab.cell.workspace import TABLE_Z
from clab.cli import main
from clab.env.make import make_env
from clab.env.task import robot_touches, rotation_z
from clab.expert import top_down
from clab.rl.adapter import KukaAdapter
from clab.rl.collect import _episode_batch
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.export import DeployedKukaPolicy
from clab.rl.kinematics import GripperKinematics, IiwaKinematics
from clab.rl.kuka_mdp import Fields, matrix_to_six
from clab.rl.reset_categories import categories_for
from clab.rl.reset_validation import validate_detailed
from clab.rl.tasks.sweep import geometry as geo
from clab.rl.tasks.sweep.binding import CONTACT_CAPACITY, TASK_BINDING
from clab.rl.tasks.sweep.mdp import SweepMDP
from clab.tasks.sweep import task


@pytest.fixture(scope="module")
def mdp():
    gripper = GripperKinematics(robot_spec().compile(), prefix="")
    return SweepMDP(gripper, Fields(TASK_BINDING.context_fields))


def _held(mdp, n=1):
    s, c = torch.zeros(n, mdp.state_dim), torch.zeros(n, mdp.context_dim)
    g = mdp.state.get
    q = g(s, "arm_q")
    q.copy_(s.new_tensor(HOME_POSE_DEG).deg2rad())
    g(s, "q_des").copy_(q)
    tcp, wrist = IiwaKinematics.tcp_pose(q)
    g(s, "setpoint_position").copy_(tcp)
    g(s, "setpoint_rotation").copy_(matrix_to_six(wrist))
    g(s, "gripper_q").copy_(0.58 * s.new_tensor((1, 0, 1, -1) * 2))
    g(s, "object_position").copy_(
        tcp - s.new_tensor((0, 0, task.HANDLE_TOP - task.GRASP_BELOW_TOP))
    )
    g(s, "object_rotation").copy_(matrix_to_six(rotation_z(torch.full((n,), torch.pi / 2))))
    square = mdp.context.get(c, "fixture_position")
    square.copy_(s.new_tensor((0.55, 0, TABLE_Z)))
    identity = matrix_to_six(torch.eye(3))
    mdp.context.get(c, "fixture_rotation").copy_(identity)
    for i, name in enumerate(task.CUBES):
        g(s, name + "_rotation").copy_(identity)
        g(s, name + "_position").copy_(square + s.new_tensor((0, (i - 1) * 0.035, task.CUBE_HALF)))
    assert mdp._grasp(s, mdp._actor_poses(s, c))[0].eq(1).all()
    return s, c


def test_free_body_deltas(mdp):
    s, c = _held(mdp, 8)
    delta = 0.2 * torch.randn(s.shape[0], mdp.delta_dim, generator=torch.Generator().manual_seed(1))
    post = mdp.integrate(s, delta, torch.zeros(len(s), 7), c)
    torch.testing.assert_close(mdp.targets(s, post), delta, atol=1e-6, rtol=0)
    for name in ("object", *task.CUBES):
        assert mdp.state.widths[name + "_rotation"] == 6
        assert mdp.delta.widths[name + "_rotation"] == 3
        for suffix in ("_rotation", "_position"):
            assert mdp.error_floor[mdp.delta.slices[name + suffix]].eq(1e-3).all()


@torch.no_grad()
def test_actor_history_and_critic():
    cfg = make_train_env_cfg("sweep", 4, play=True)
    assert (cfg.sim.nconmax, cfg.sim.njmax) == (384, 1536)
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        obs, _ = env.reset()
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        assert (mdp.frame_dim, mdp.obs_dim) == (105, 525)
        history = obs["actor"]
        peak = 0
        ctx = task.expert(env).ctx
        for i in range(6):
            action = (torch.arange(28).reshape(4, 7) + i).sin() * 0.2
            obs, _, term, trunc, _ = env.step(action)
            assert not (term | trunc).any()
            state, context = adapter.read()
            ctx.update()
            position, yaw = task.grasp(ctx)
            predicted = geo.grasp_pose(*mdp._actor_poses(state, context)[:2])
            torch.testing.assert_close(predicted, (position, top_down(yaw)))
            history = mdp.advance_obs(history, state, action, context)
            peak = max(peak, (history - obs["actor"]).abs().max().item())
            assert torch.equal(obs["critic"], mdp.critic_features(state, context, obs["actor"]))
        print("actor history max error", peak, "critic exact")
        assert peak <= 1e-5


def test_grip_and_sweep_gradients(mdp):
    s, c = _held(mdp, 4)
    g = mdp.state.get
    for i, name in enumerate(task.CUBES):
        g(s, name + "_position")[: i + 1, 0] += 0.12 + 0.03 * i
    a = torch.zeros(4, 7)
    a[:, 6] = -1
    g(s, "previous_action").copy_(a)
    post = s.clone().requires_grad_()
    reward, done = mdp.reward(s, a, post, c)
    values = reward.detach() / (1 - SuperMimicConfig().gamma)
    print("0..3 swept rewards", reward.tolist(), "V", values.tolist())
    assert not done.any() and 0 < values[0] < values[1] < values[2] < values[3] < 10
    (grad,) = torch.autograd.grad(reward.sum(), post)
    assert grad.isfinite().all()
    for i, name in enumerate(task.CUBES):
        assert (g(grad, name + "_position")[: i + 1, 0] < 0).all()
    assert g(grad, "object_position")[0, 0] > 0
    for i in (0, 3):
        r, slope = command_slopes(mdp, s[i : i + 1], s[i : i + 1], c[i : i + 1], (-0.5, 0.5))
        assert (r[0] - r[1]).item() == pytest.approx(0.025)
        torch.testing.assert_close(slope, torch.full_like(slope, -0.0125))
    empty = s[:1].clone()
    g(empty, "gripper_q").copy_(0.8 * s.new_tensor((1, 0, 1, -1) * 2))
    assert not mdp._grasp(empty, mdp._actor_poses(empty, c[:1]))[0].any()
    g(empty, "object_position")[:, 0] += 0.1
    _, slope = command_slopes(mdp, empty, empty, c[:1], (-0.5,))
    assert slope.item() == pytest.approx(0.005)
    opened = empty.clone()
    g(opened, "gripper_q").zero_()
    post = torch.cat((empty, opened)).requires_grad_()
    reach = mdp._task_reward(post, -a[:2], post, c[:2])
    (grad,) = torch.autograd.grad(reach.sum(), post)
    dx = g(grad, "object_position")[:, 0]
    assert dx[0] < 0 and dx[0].item() == pytest.approx(dx[1].item() / 4)


def test_candidate_limits_and_streak(mdp):
    s, c = _held(mdp, 7)
    g = mdp.state.get
    g(s, "cube_0_position")[1, 0] += 0.051
    g(s, "cube_1_position")[2, 2] += 0.011
    g(s, "cube_2_velocity")[3, 0] = 0.031
    g(s, "cube_0_velocity")[4, 3] = 0.51
    g(s, "object_position")[5] = g(s, "cube_1_position")[5]
    g(s, "cube_0_position")[6, 0] += 0.049
    g(s, "cube_0_rotation")[6] = matrix_to_six(rotation_z(torch.tensor([torch.pi / 4])))[0]
    assert mdp._candidate(s, c).tolist() == [1, 0, 0, 0, 0, 0, 0]
    s, c = s[:1], c[:1]
    a = torch.zeros(1, 7)
    a[:, 6] = -1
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


def test_runner_restore_and_export(tmp_path):
    cfg = make_train_env_cfg("sweep", 4)
    assert (cfg.sim.nconmax, cfg.sim.njmax) == CONTACT_CAPACITY
    falls = [
        term.params["entity_name"]
        for name, term in cfg.terminations.items()
        if name.endswith("_fell") and term.time_out
    ]
    assert falls == ["broom", *task.CUBES]
    config = SuperMimicConfig(
        amp="none",
        wm_hidden=(16,),
        policy_hidden=(16,),
        critic_hidden=(8,),
        wm_batch_size=4,
        policy_batch_size=4,
        wm_window=2,
        horizon=2,
        critic_epochs=1,
        critic_minibatches=1,
    )
    run = RunConfig(
        buffer_steps=8,
        warmup_steps=2,
        iterations=1,
        world_model_only_iterations=0,
        world_model_schedule="batches",
        world_model_batches=1,
        updates_per_sim_step=1,
        validation_fraction=0,
        compile_world_model=False,
        compile_policy_update=False,
    )
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        assert env.sim.mj_data.ncon == 0
        env.sim.reset()
        env.sim.step()
        assert not env.sim.wp_data.overflow.numpy().any()
        adapter = KukaAdapter(env)

        def build():
            return SuperMimicRunner(
                env=env,
                adapter=adapter,
                output=tmp_path,
                task="sweep",
                config=config,
                run_config=run,
                logger="none",
            )

        with closing(build()) as source:
            s, c = adapter.read()
            mdp = adapter.mdp
            for name in task.CUBES:
                for field in ("mass", "inertia", "ipos"):
                    assert mdp.context.get(c, f"{name}_{field}").std(0).gt(0).all()
            assert adapter.validate_observation(s, c, source.observations["actor"]) <= 1e-5
            checkpoint, completed = source.run()
            assert completed and source.iteration == 1
            original = source.agent.state_dict()
        with closing(build()) as restored:
            restored.load(checkpoint)
            assert restored.iteration == 1
            loaded = restored.agent.state_dict()
            assert loaded["world_model_updates"] == loaded["policy_updates"] == 1
            for key in ("world_model", "policy", "critic"):
                torch.testing.assert_close(loaded[key], original[key], rtol=0, atol=0)
            bundle = tmp_path / "actor.pt"
            main(["export", "policy", "--checkpoint", str(checkpoint), "--output", str(bundle)])
            policy = DeployedKukaPolicy(bundle)
            assert policy.config["frame_dim"] == 105 and policy.config.get("extra_dim", 0) == 0
            obs = restored.observations
            for _ in range(2):
                s, c = adapter.read()
                tcp, wrist = IiwaKinematics.tcp_pose(mdp.state.get(s, "arm_q"))
                raw, _ = policy.act(obs["actor"][0, -105:], tcp[0], quat_from_matrix(wrist)[0])
                torch.testing.assert_close(
                    raw, restored.agent.policy(obs["actor"][:1])[0], atol=1e-6, rtol=0
                )
                obs = env.step(torch.zeros(4, 7))[0]


@torch.no_grad()
def test_expert_candidates_holds_and_success(tmp_path):
    categories = categories_for("sweep")
    assert list(categories) == [
        "approach",
        "pre_grasp",
        "grasped_broom",
        "after_stroke_0",
        "after_stroke_1",
        "before_last_stroke",
        "all_swept",
    ]
    seeds = list(range(4))
    with closing(make_env(task.TASK, num_envs=4, device="cpu")) as env:
        env.cfg.auto_reset = False
        adapter = KukaAdapter(env)
        frames = []

        def observe(env):
            native = adapter.native_candidate.clone()
            contact = torch.stack(
                [
                    robot_touches(env, name)
                    | env.scene[f"broom_{name}"].data.found.flatten(1).any(1)
                    for name in task.CUBES
                ]
            ).any(0)
            frames.append((native, contact, *adapter.read()))
            return native

        rows, outcomes, retry, phases = _episode_batch(
            env, replace(task.TASK, success=observe), categories, seeds
        )
        assert not retry and outcomes["success"] == 4, outcomes
        native, contact, state, context = (torch.cat(xs) for xs in zip(*frames, strict=True))
        candidate = adapter.mdp._candidate(state, context).bool()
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
        # The second stroke finishes two layouts. The other two need a third.
        # The collector stores the phase entered at the end of lower_k or free_k.
        for name, phase in (("before_last_stroke", "sweep"), ("all_swept", "lift")):
            fields = rows[name]
            indices = fields["phase"][fields["seed"].argsort()]
            assert [phases[i] for i in indices] == [f"{phase}_{k}" for k in (2, 2, 1, 1)]
        for name, fields in rows.items():
            assert sorted(fields["seed"].tolist()) == seeds
            report = validate_detailed(env, fields, name)
            assert report["accepted"].all(), (name, report)
        meta = dict(controller="imp", physics_dt=env.physics_dt, policy_dt=env.step_dt)
    bank = tmp_path / "bank.pt"
    torch.save(dict(task="sweep", categories=list(categories), states=rows, meta=meta), bank)
    cfg = make_train_env_cfg("sweep", 4, bank, play=True, forced_category=7, episode_seeds=seeds)
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        env.reset()
        assert torch.equal(env.sim.data.qpos[:], rows["all_swept"]["qpos"])
        action = torch.zeros(4, 7)
        action[:, 6] = -1
        steps = torch.zeros(4, dtype=torch.long)
        for step in range(1, 21):
            _, reward, term, trunc, _ = env.step(action)
            success = env.termination_manager.get_term("success")
            assert not ((term & ~success) | trunc).any()
            assert (reward[success] > 9).all()
            steps[(steps == 0) & success] = step
            if steps.all():
                break
        print("accepted 28/28, all_swept seeds and steps", rows["all_swept"]["seed"], steps)
        assert (steps >= 10).all()
