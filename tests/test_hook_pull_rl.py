"""CPU checks for hook_pull replay, imagination, expert holds and policy export.

Run uv run pytest -qs tests/test_hook_pull_rl.py. Poses use iiwa_link_0,
metres, radians and wxyz. The expert and native predicates come from CLab.
"""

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
from clab.rl.reset_categories import Category, categories_for
from clab.rl.tasks.hook_pull import geometry as geo
from clab.rl.tasks.hook_pull.binding import CONTACT_CAPACITY
from clab.rl.tasks.hook_pull.mdp import HookPullMDP
from clab.tasks.hook_pull import task


def test_capacity_training_and_export(tmp_path):
    cfg = make_train_env_cfg("hook_pull", 4, seed=17)
    assert (cfg.sim.nconmax, cfg.sim.njmax) == CONTACT_CAPACITY
    assert cfg.terminations["object_fell"].params == {"entity_name": ("hook", "cube")}
    assert cfg.terminations["object_fell"].time_out
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        data = mujoco.MjData(env.sim.mj_model)
        mujoco.mj_forward(env.sim.mj_model, data)
        assert data.ncon < cfg.sim.nconmax and data.nefc < cfg.sim.njmax
        env.sim.reset()
        env.sim.step()
        assert not env.sim.data.overflow.any()
        env.reset()
        adapter = KukaAdapter(env)
        _, c = adapter.read()
        fields = adapter.mdp.context
        assert fields.get(c, "body_mass")[:, 0].std() > 0
        assert fields.get(c, "cube_mass").std() > 0
        for i, name in enumerate(("hook", "cube")):
            write_state(
                env,
                name,
                torch.tensor([i]),
                torch.tensor([[0.5, 0, -0.3]]),
                yaw_quaternion(torch.zeros(1)),
            )
        env.sim.forward()
        term = cfg.terminations["object_fell"]
        assert term.func(env, **term.params).tolist() == [True, True, False, False]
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
                adapter=adapter,
                config=config,
                run_config=run,
                output=tmp_path,
                task="hook_pull",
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
            expected = load_policy(env, checkpoint, task_name="hook_pull")(obs)
            torch.testing.assert_close(loaded.policy(obs["actor"]), expected)
            bundle = tmp_path / "actor.pt"
            export_policy(checkpoint, bundle)
            actor = DeployedKukaPolicy(bundle)
            for frame in obs["actor"][0].reshape(5, 78):
                raw, _ = actor.act(frame, [0.4, 0, 0.2], [1, 0, 0, 0])
            torch.testing.assert_close(raw, expected[0])


@torch.no_grad()
def test_two_free_bodies_and_history():
    cfg = make_train_env_cfg("hook_pull", 2, play=True)
    assert (cfg.sim.nconmax, cfg.sim.njmax) == (task.TASK.nconmax, task.TASK.njmax)
    assert "object_fell" not in cfg.terminations
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        reset_episodes(env, [47, 53])
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        assert (mdp.frame_dim, mdp.obs_dim, mdp.max_steps) == (78, 390, 640)
        assert mdp.delta.widths["cube_rotation"] == 3
        for name in ("cube_rotation", "cube_position"):
            assert (mdp.delta.get(mdp.error_floor, name) == 1e-3).all()
        ctx = task.expert(env).ctx
        ids = torch.arange(2)
        history = env.obs_buf["actor"].clone()
        before, _ = adapter.read()
        errors = []
        for i in range(6):
            turn = rotation_z(torch.tensor([2.9, -3.0]) + 0.8 * i)
            tilt = rotation_from_vector(torch.tensor([[0.22, -0.1, 0], [0.0, 0.0, 0.0]]))
            for obj, y, rotation in (("cube", 0.18, turn @ tilt), ("hook", -0.2, tilt @ turn.mT)):
                p = torch.tensor([[0.48, y, 0.12], [0.52, y, 0.14]])
                write_state(env, obj, ids, p, quat_from_matrix(rotation))
            env.sim.forward()
            a = (ids[:, None] + torch.arange(7) + i).float().sin()
            obs, _, terminated, truncated, _ = env.step(a)
            assert not (terminated | truncated).any()
            s, c = adapter.read()
            delta = mdp.targets(before, s)
            plant = mdp._integrate_plant(before, delta)
            torch.testing.assert_close(plant, s[:, : plant.shape[1]], rtol=0, atol=2e-6)
            before = s
            p, yaw = task.grasp(ctx)
            gp, gr = geo.grasp_pose(*mdp._actor_poses(s, c)[:2])
            torch.testing.assert_close(gp, p, rtol=0, atol=1e-6)
            torch.testing.assert_close(gr, top_down(yaw), rtol=0, atol=1e-6)
            history = mdp.advance_obs(history, s, a, c)
            errors.append((history - obs["actor"]).abs().max())
            assert torch.equal(mdp.critic_features(s, c, obs["actor"]), obs["critic"])
        print("max history error", max(errors).item())
        assert max(errors) <= 1e-5


@pytest.fixture(scope="module")
def mdp():
    return HookPullMDP(
        GripperKinematics(robot_spec().compile(), prefix=""),
        Fields((("fixture_position", 3), ("fixture_rotation", 6))),
    )


def pinch(mdp, n):
    s = torch.zeros(n, mdp.state_dim, dtype=torch.float64)
    g = mdp.state.get
    q = g(s, "arm_q")
    q.copy_(s.new_tensor(names.HOME_POSE_DEG).deg2rad())
    g(s, "q_des").copy_(q)
    tcp, wrist = IiwaKinematics.tcp_pose(q)
    g(s, "setpoint_position").copy_(tcp)
    g(s, "setpoint_rotation").copy_(matrix_to_six(wrist))
    g(s, "gripper_q").copy_(0.59 * s.new_tensor((1, 0, 1, -1) * 2))
    g(s, "object_rotation").copy_(matrix_to_six(rotation_z(s.new_full((n,), -task.HOOK_PRINT_YAW))))
    g(s, "object_position").copy_(tcp - s.new_tensor((0, 0, task.GRASP_Z)))
    g(s, "cube_position").copy_(s.new_tensor((0.63, 0.04, task.TABLE_Z + task.CUBE_HALF)))
    g(s, "cube_rotation").copy_(matrix_to_six(torch.eye(3)))
    c = s.new_tensor([0.66, 0, task.TABLE_Z, 1, 0, 0, 0, 1, 0]).repeat(n, 1)
    return s, c


def test_commands_and_grip(mdp):
    s, c = pinch(mdp, 5)
    g = mdp.state.get
    g(s, "gripper_q")[2].zero_()
    g(s, "gripper_q")[3:] *= 0.8 / 0.59
    g(s, "object_position")[4, 0] += 0.12
    g(s, "cube_position")[1, 0] = task.PULL_TO_X
    held, opening, between = mdp._grasp_from_hand(mdp._actor_poses(s, c), mdp._hand(s))
    print("grip", held, opening, between)
    assert held.tolist() == [1, 1, 0, 0, 0]
    assert between[2] == 1 and between[4] == 0
    a = s.new_zeros(len(s), 7)
    a[:, 6] = s.new_tensor([1.5, -1, -1, -1, -1.5])
    post = s.clone().requires_grad_()
    reward = mdp._task_reward(s, a.requires_grad_(), post, c)
    slope, grad = torch.autograd.grad(reward.sum(), (a, post))
    torch.testing.assert_close(slope[:, 6], s.new_tensor([-0.0125, 0, 0, 0, 0.005]))
    assert grad.isfinite().all() and g(grad, "object_position")[4, 0] < 0
    assert g(grad, "cube_position")[0, 0] < 0


def test_candidate_limits_and_streak(mdp):
    s, c = pinch(mdp, 7)
    g = mdp.state.get
    cube = g(s, "cube_position")
    cube[:, 0] = task.PULL_TO_X
    c[1, 0] = task.PULL_TO_X
    cube[2, 0] = task.GOAL_X
    cube[3, 2] += 0.011
    g(s, "cube_velocity")[4, 0] = 0.031
    g(s, "cube_velocity")[5, 4] = 0.51
    cube[6, 2] += 0.008
    g(s, "object_velocity")[:, 0] = 0.1
    valid = s.new_tensor([1, 0, 0, 0, 0, 0, 1])
    assert torch.equal(mdp._candidate(s, c), valid)
    a = s.new_zeros(len(s), 7)
    obs = mdp.observe(s, c).repeat(1, 5)
    delta = s.new_zeros(len(s), mdp.delta_dim)
    for i in range(1, 12):
        _, command, tendon = mdp.command_inputs(s, a, c)
        s, reward, done, obs = mdp.imagine_endpoint(s, a, c, obs, delta, command, tendon)
        assert torch.equal(g(s, "success_count").flatten(), i * valid)
        assert torch.equal(done, int(i >= 10) * valid)
        if i == 1:
            ordinary = reward.clone()
        torch.testing.assert_close(reward, ordinary + (10 if i == 10 else 0) * valid)


def test_tool_path():
    # Arch yaw zero, cube in the middle of the expert's sampling range.
    # Follow the native head waypoints, including the gap before first contact.
    x = torch.tensor(
        [-0.076, -0.076, -0.04, 0.0085, 0.0085, 0.0085, 0.0025, -0.04, -0.0875, -0.0755, -0.0755],
        dtype=torch.float64,
    )
    z = x.new_tensor([0.09] + [0] * 9 + [0.04])
    y = x.new_tensor([-0.0475] * 4 + [-0.024, -0.0005] + [-0.0005] * 5)
    angle = task.ENTRY_YAW * ((0.0085 - x) / 0.0845).clamp(0, 1)
    angle[3:] = 0
    rotation = rotation_z(angle - task.HOOK_PRINT_YAW)
    arch = x.new_tensor([0.66, 0, task.TABLE_Z]).expand(len(x), 3)
    basis = rotation_z(torch.zeros_like(x))
    head = torch.stack((x, y, z + task.DRAG_Z), -1).requires_grad_()
    hook = arch + head - task.GRIP_TO_HEAD * geo.shaft(rotation)[:, :, 0]
    cube = arch + x.new_tensor([-0.03, 0.04, task.CUBE_HALF])
    cube[7, 0] = 0.5875
    cube[8:, 0] = task.PULL_TO_X
    local = geo.arch_xy(cube, arch, basis)
    placed = (geo.placement(cube, local) > 0).all(-1)
    guide = geo.tool_progress((hook, rotation, arch, basis), basis, local, placed)
    (grad,) = torch.autograd.grad(guide.sum(), head)
    assert grad.isfinite().all()
    assert grad[0, 2] < 0 and grad[2, 0] > 0 and grad[4, 1] > 0
    assert grad[7, 0] < 0 and grad[8, 0] > 0 and grad[9, 2] > 0
    assert (guide[:8].diff() > 0).all() and (guide[8:].diff() > 0).all()

    # No local dip where the lateral waypoint moves from beside to behind.
    u = torch.linspace(0, 1, 101, dtype=x.dtype)
    angle = task.ENTRY_YAW * (1 - u)
    rotation = rotation_z(angle - task.HOOK_PRINT_YAW)
    head = torch.lerp(head[1], head[3], u[:, None])
    hook = arch[:1] + head - task.GRIP_TO_HEAD * geo.shaft(rotation)[:, :, 0]
    guide = geo.tool_progress(
        (hook, rotation, arch[:1], basis[:1]), basis[:1], local[:1], placed[:1]
    )
    assert (guide.diff() > 0).all()


@torch.no_grad()
def test_expert_collection_and_pull(tmp_path, monkeypatch):
    categories = categories_for("hook_pull")
    assert list(categories) == [
        "approach",
        "pre_grasp",
        "grasped_on_table",
        "at_entry",
        "inserted",
        "engaged",
        "pulled",
    ]
    batch = collect._episode_batch

    def measured_batch(env, native, categories, seeds):
        adapter = KukaAdapter(env)
        trace = []

        def recorded_success(env):
            # The bare-env recorder already called the native predicate once.
            won = adapter.native_candidate.clone()
            trace.append((*adapter.read(), won, robot_touches(env, "cube")))
            return won

        # Measure the carry hover too, without adding an eighth bank category.
        observed = categories | {"hover": Category("carry", "grasped")}
        result = batch(env, replace(native, success=recorded_success), observed, seeds)
        states, contexts, wins, contacts = (torch.stack(x) for x in zip(*trace, strict=True))
        streak = wins.unfold(0, 10, 1).all(-1)
        assert streak.any(0).all()
        end = streak.int().argmax(0) + 10
        active = torch.arange(len(trace))[:, None] < end
        candidates = adapter.mdp._candidate(states.flatten(0, 1), contexts.flatten(0, 1))
        candidates = candidates.view_as(wins).bool()
        print(
            "expert end",
            end.tolist(),
            "native",
            (active & wins).sum().item(),
            "misses",
            (active & wins & ~candidates).sum().item(),
            "robot contacts",
            (active & contacts).sum().item(),
            "false positives",
            (active & contacts & candidates).sum().item(),
            "other extra",
            (active & ~wins & candidates).sum().item(),
        )
        assert candidates[active & wins].all() and not candidates[active & contacts].any()
        hover = result[0].pop("hover")
        index = (hover["step"] - 1, hover["seed"])
        s, c = states[index], contexts[index]
        command = s.new_zeros(len(s), 7)
        command[:, 6] = -1
        hover_reward = adapter.mdp._task_reward(s, command, s, c).mean()
        print("hover", hover_reward.item())
        hover_rewards.append(hover_reward)
        return result

    hover_rewards = []
    monkeypatch.setattr(collect, "_episode_batch", measured_batch)
    bank = collect.collect("hook_pull", categories, range(4), 4, "cpu")
    assert bank["meta"]["validation_hold"] == "zero_relative"
    for name, row in bank["meta"]["acceptance"].items():
        assert row["tested"] == row["passed"] == 4, (name, row)
        assert bank["states"][name]["seed"].tolist() == [0, 1, 2, 3]
    path = tmp_path / "bank.pt"
    torch.save(bank, path)
    check_restored(path, hover_rewards[0])


def check_restored(path, hover_reward):
    cfg = make_train_env_cfg("hook_pull", 4, path, play=True, forced_category=7)
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        # Compare frozen endpoints with the same command, excluding the sparse event.
        phases = ("at_entry", "inserted", "engaged", "pulled")
        rewards = [hover_reward]
        for name in phases:
            env.event_manager.get_term_cfg("reset_from_bank").params["category"] = (
                list(categories_for("hook_pull")).index(name) + 1
            )
            reset_episodes(env, list(range(4)))
            s, c = adapter.read()
            command = mdp.state.get(s, "previous_action")
            held, _, _ = mdp._grasp_from_hand(mdp._actor_poses(s, c), mdp._hand(s))
            assert held.all(), (name, held)
            dense = mdp._task_reward(s, command, s, c)
            rewards.append(dense.mean())
            print(name, dense.tolist())
        reward = torch.stack(rewards)
        values = reward / (1 - SuperMimicConfig().gamma)
        print("phase rewards and values", reward.tolist(), values.tolist())
        assert (reward.diff() > 0).all() and 0 < values[0] < values[-1] < 10
        reset_episodes(env, list(range(4)))
        a = torch.zeros(4, 7)
        a[:, 6] = -1
        finished = torch.zeros(4, dtype=torch.long)
        for i in range(1, 23):
            a[:, 0] = 0.25 if i <= 3 else 0
            a[:, 2] = 0 if i <= 3 else 0.25
            env.step(a)
            won = env.termination_manager.get_term("success")
            finished[(finished == 0) & won] = i
            if finished.all():
                break
        print("pulled to success", finished.tolist())
        assert finished.all()

        # A normal expert keeps the robot away from the cube. Force a native
        # negative control per seed at a valid target, with the cube at rest.
        reset_episodes(env, list(range(4)))
        s, c = adapter.read()
        pad = mdp._pads(mdp._hand(s))[0][:, 0].clone()
        pad[:, 2] = task.TABLE_Z + task.CUBE_HALF
        write_state(env, "cube", torch.arange(4), pad, yaw_quaternion(torch.zeros(4)))
        env.sim.forward()
        env.sim.sense()
        s, c = adapter.read()
        margins = mdp.candidate_margins(s, c)
        assert robot_touches(env, "cube").all()
        assert (margins.pop("released") < 0).all()
        assert all((v > 0).all() for v in margins.values())
        assert not mdp._candidate(s, c).any()
