"""CPU regressions for color_sort replay, three picks, release and policy deployment.

Run uv run pytest -qs tests/test_color_sort_rl.py. Poses are in iiwa_link_0,
SI and wxyz. Bank, checkpoint and CLI outputs use pytest temporary storage.
"""

import json
from contextlib import closing
from dataclasses import replace

import mujoco
import pytest
import torch
from collection_benchmark import Peaks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_from_matrix

from clab.algorithms.supermimic.config import SuperMimicConfig
from clab.algorithms.supermimic.inference import load_policy
from clab.algorithms.supermimic.runner import RunConfig, SuperMimicRunner, finite_tensors
from clab.cell import names
from clab.cell.robot import robot_spec
from clab.cli import main
from clab.control.arm import rotation_from_vector
from clab.env.make import make_env, reset_episodes
from clab.env.task import robot_touches, rotation_z, write_state, yaw_quaternion
from clab.rl import collect
from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.export import DeployedKukaPolicy
from clab.rl.kinematics import GripperKinematics, IiwaKinematics
from clab.rl.kuka_mdp import Fields, matrix_to_six
from clab.rl.reset_categories import categories_for
from clab.rl.tasks.color_sort import geometry as geo
from clab.rl.tasks.color_sort.binding import CONTACT_CAPACITY, ColorSortCapture
from clab.rl.tasks.color_sort.mdp import ColorSortMDP
from clab.tasks.color_sort import task


def qpos0(env):
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print("qpos0", data.ncon, data.nefc)
    return data.ncon, data.nefc


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("smoke")
    cfg = make_train_env_cfg("color_sort", 4, seed=17)
    assert (cfg.sim.nconmax, cfg.sim.njmax) == CONTACT_CAPACITY
    assert cfg.terminations["object_fell"].params == {"entity_name": task.TASK.objects}
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        ncon, nefc = qpos0(env)
        assert ncon < cfg.sim.nconmax and nefc < cfg.sim.njmax
        env.sim.reset()
        env.sim.step()
        assert not env.sim.data.overflow.any()
        env.reset()
        adapter = KukaAdapter(env)
        _, c = adapter.read()
        h = adapter.mdp.context.get
        model = env.sim.mj_model
        for i, name in enumerate(task.TASK.objects):
            body = model.body(f"{name}/{name}").id
            for field, width in (("mass", 1), ("inertia", 3), ("ipos", 3)):
                key = f"{name}_{field}" if i else f"body_{field}"
                recorded = h(c, key)[:, :width]
                expected = getattr(env.sim.model, f"body_{field}")[:, body].reshape_as(recorded)
                assert torch.equal(recorded, expected) and (recorded.std(0) > 0).all()
            write_state(
                env,
                name,
                torch.tensor([i]),
                torch.tensor([[0.5, 0, -0.3]]),
                yaw_quaternion(torch.zeros(1)),
            )
        geoms = [model.geom(k).id for k in ColorSortCapture.task_geoms]
        assert len(geoms) == 18
        assert torch.equal(
            h(c, "geom_friction").view(4, -1, 3)[:, 12:-1], env.sim.model.geom_friction[:, geoms]
        )
        env.sim.forward()
        term = cfg.terminations["object_fell"]
        assert term.func(env, **term.params).tolist() == [True, True, True, False]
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
                task="color_sort",
                logger="none",
            )
        ) as runner:
            runner.collect(1)
            runner.agent.update_world_model(runner.buffer)
            runner.agent.update_policy(runner.buffer)
            assert runner.agent.world_model_updates == runner.agent.policy_updates == 1
            checkpoint = runner.save()
            saved = torch.load(checkpoint, weights_only=True)["agent"]
            with torch.no_grad():
                for network in (runner.agent.wm, runner.agent.policy, runner.agent.critic):
                    next(network.parameters()).zero_()
            runner.load(checkpoint)
            assert finite_tensors(runner.agent.state_dict())
            for module in ("world_model", "policy", "critic"):
                torch.testing.assert_close(
                    runner.agent.state_dict()[module], saved[module], atol=0, rtol=0
                )
            obs = runner.observations
            expected = load_policy(env, checkpoint, task_name="color_sort")(obs)
            torch.testing.assert_close(runner.agent.policy(obs["actor"]), expected)
            bundle = tmp_path / "actor.pt"
            main(["export", "policy", "--checkpoint", str(checkpoint), "--output", str(bundle)])
            actor = DeployedKukaPolicy(bundle)
            assert actor.config.get("extra_dim", 0) == 0
            for frame in obs["actor"][0].reshape(5, 105):
                raw, _ = actor.act(frame, [0.4, 0, 0.2], [1, 0, 0, 0])
            torch.testing.assert_close(raw, expected[0])
    return checkpoint


def test_runner_and_export(checkpoint):
    assert checkpoint.is_file()


def check_peaks(peaks, label):
    contacts, rows, overflow = peaks.peak.numpy().max(0)
    print(label, "ncon, nefc, overflow", int(contacts), int(rows), int(overflow))
    assert contacts < CONTACT_CAPACITY[0] and rows < CONTACT_CAPACITY[1] and not overflow


@torch.no_grad()
def expert_trace(env):
    env.cfg.auto_reset = False
    adapter = KukaAdapter(env)
    peaks = Peaks(env)
    env.metrics_manager.compute_substep = peaks.observe
    frames = []

    def observe(env):
        # The bare adapter recorder already ran the native predicate.
        won = adapter.native_candidate.clone()
        touches = torch.stack([robot_touches(env, obj) for obj in task.TASK.objects], 1)
        frames.append((*adapter.read(), won, touches))
        return won

    rows, outcomes, retry, _ = collect._episode_batch(
        env, replace(task.TASK, success=observe), categories_for("color_sort"), list(range(4))
    )
    assert not retry and outcomes["success"] == 4, outcomes
    check_peaks(peaks, "expert")
    return rows, tuple(torch.stack(values) for values in zip(*frames, strict=True))


@torch.no_grad()
def test_history_and_integration():
    cfg = make_train_env_cfg("color_sort", 2, play=True, episode_seeds=[47, 53])
    assert (cfg.sim.nconmax, cfg.sim.njmax) == (384, 1536)
    assert "object_fell" not in cfg.terminations
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        ncon, nefc = qpos0(env)
        assert ncon < cfg.sim.nconmax and nefc < cfg.sim.njmax
        reset_episodes(env, [47, 53])
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        assert (mdp.frame_dim, mdp.obs_dim, mdp.max_steps) == (105, 525, 900)
        ids = torch.arange(2)
        history = env.obs_buf["actor"].clone()
        before, _ = adapter.read()
        errors, plant_errors = [], []
        for i in range(6):
            turn = rotation_z(torch.tensor([2.9, -3.0]) + 0.8 * i)
            tilt = rotation_from_vector(torch.tensor([[0.22, -0.1, 0], [0.0, 0.1, 0.0]]))
            for j, rotation in enumerate((turn @ tilt, tilt @ turn.mT, tilt.mT @ turn)):
                y = 0.18 * (j - 1)
                p = torch.tensor([[0.48, y, 0.12], [0.52, y, 0.14]])
                write_state(env, task.TASK.objects[j], ids, p, quat_from_matrix(rotation))
            env.sim.forward()
            a = (ids[:, None] + torch.arange(7) + i).float().sin()
            obs, _, terminated, truncated, _ = env.step(a)
            assert not (terminated | truncated).any()
            s, c = adapter.read()
            delta = mdp.targets(before, s)
            rebuilt = mdp.integrate(before, delta, a, c)
            end = mdp.state.slices["setpoint_position"].start
            plant_errors.append((rebuilt[:, :end] - s[:, :end]).abs().max())
            before = s
            history = mdp.advance_obs(history, s, a, c)
            errors.append((history - obs["actor"]).abs().max())
            assert torch.equal(mdp.critic_features(s, c, obs["actor"]), obs["critic"])
        print("plant, history, critic", max(plant_errors).item(), max(errors).item(), 0)
        assert max(plant_errors) < 2e-6 and max(errors) < 1e-5


@pytest.fixture(scope="module")
def mdp():
    return ColorSortMDP(
        GripperKinematics(robot_spec().compile(), prefix=""),
        Fields(ColorSortCapture.context_widths),
    )


OBJECTS = ("object", "cube_green", "cube_brown")
TRAYS = ("fixture", "tray_green", "tray_brown")


def scene(mdp, n):
    s = torch.zeros(n, mdp.state_dim, dtype=torch.float64)
    c = s.new_zeros(n, mdp.context_dim)
    g, h = mdp.state.get, mdp.context.get
    q = g(s, "arm_q")
    q.copy_(s.new_tensor(names.HOME_POSE_DEG).deg2rad())
    g(s, "q_des").copy_(q)
    tcp, wrist = IiwaKinematics.tcp_pose(q)
    g(s, "setpoint_position").copy_(tcp)
    g(s, "setpoint_rotation").copy_(matrix_to_six(wrist))
    for i, (cube, tray) in enumerate(zip(OBJECTS, TRAYS, strict=True)):
        g(s, cube + "_rotation").copy_(matrix_to_six(torch.eye(3)))
        h(c, tray + "_rotation").copy_(matrix_to_six(torch.eye(3)))
        p = tcp + s.new_tensor((0.18, (i - 1) * 0.16, -0.12))
        g(s, cube + "_position").copy_(p)
        h(c, tray + "_position").copy_(p - s.new_tensor((0, 0, geo.HEIGHT)))
    return s, c, tcp


def test_three_round_staircase(mdp):
    # Steady endpoints with a green, brown, red order. Keep action L2 and
    # eliminate the rate term by repeating the command in previous_action.
    s, c, tcp = scene(mdp, 10)
    g, h = mdp.state.get, mdp.context.get
    pinch = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    for i, start, end in ((1, 0, 3), (2, 4, 5), (0, 6, 9)):
        cube = g(s, OBJECTS[i] + "_position")
        tray = h(c, TRAYS[i] + "_position")
        cube[:start, 0] -= 0.32
        cube[start:end] = pinch[start:end]
        tray[start:end] = cube[start:end] - s.new_tensor((0, 0, geo.HEIGHT))
        tray[start, 2] -= 0.045
        g(s, "gripper_q")[start:end] = 0.405 * s.new_tensor((1, 0, 1, -1) * 2)
    a = s.new_zeros(len(s), 7)
    a[:, 6] = s.new_tensor([-1, -1, 1, 1, -1, 1, -1, -1, 1, 1])
    g(s, "previous_action").copy_(a)
    reward, done = mdp.reward(s, a.requires_grad_(), s, c)
    values = reward / (1 - SuperMimicConfig().gamma)
    print("stationary R, V", reward.tolist(), values.tolist())
    assert not done.any() and (reward.diff() > 0).all() and 0 < values[0] < values[-1] < 10
    slopes = torch.autograd.grad(reward.sum(), a)[0]
    assert slopes[1, 6] > 0 and slopes[7, 6] > 0
    assert torch.equal(mdp._candidate(s, c).bool(), torch.arange(len(s)) == 9)


def test_active_pinches_and_gradients(mdp):
    s, c, tcp = scene(mdp, 6)
    g = mdp.state.get
    for i, name in enumerate(OBJECTS):
        g(s, name + "_position")[:] = tcp + s.new_tensor((0.16 - i * 0.04, 0, -0.11))
    green = g(s, "cube_green_position")
    green[:3] = tcp[:3] - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    g(s, "object_position")[0, :2] = tcp[0, :2]
    g(s, "gripper_q")[:2] = s.new_tensor((1, 0, 1, -1) * 2) * 0.405
    g(s, "gripper_q")[2:4] = s.new_tensor((1, 0, 1, -1) * 2) * 0.8
    g(s, "object_position")[4, 0] -= 0.14
    green[5, 0] -= 0.10
    pairs = mdp._pairs(s, c)
    held, between, opening = mdp._pinches(mdp._hand(s), pairs)
    print("opening", opening.tolist())
    assert held[:, 1].tolist() == [1, 1, 0, 0, 0, 0]
    assert between[2, 1] and opening[2] < 0.002
    chosen = geo.active(pairs, tcp, held, torch.zeros_like(held))
    assert chosen.int().argmax(1).tolist() == [1, 1, 1, 2, 0, 1]
    a = s.new_zeros(len(s), 7)
    a[:, 6] = s.new_tensor([1.5, -1, -1, -1.5, -1.5, -1.5])
    post = s.clone().requires_grad_()
    reward = mdp._task_reward(s, a.requires_grad_(), post, c)
    slope, grad = torch.autograd.grad(reward.sum(), (a, post))
    torch.testing.assert_close(slope[:, 6], s.new_tensor([-0.0125, 0, 0, 0.005, 0.005, 0.005]))
    assert grad.isfinite().all() and g(grad, "arm_q")[3].norm() > 0
    assert g(grad, "cube_brown_position")[3, 0] < 0
    assert g(grad, "cube_green_position")[0, 2] < 0
    for i, obj in enumerate(OBJECTS):
        inactive = ~chosen[:, i]
        assert g(grad, obj + "_position")[inactive].abs().max() < 1e-8
    yaw = torch.arange(4, dtype=s.dtype) * torch.pi / 2
    _, rot = geo.grasp_pose(green[:4], rotation_z(yaw))
    torch.testing.assert_close(rot, rot[:1].expand_as(rot))


def test_candidate_limits_and_streak(mdp):
    s, c, _ = scene(mdp, 8)
    g = mdp.state.get
    for i, cube in enumerate(OBJECTS):
        g(s, cube + "_velocity")[i + 1, 0] = 0.031
        g(s, cube + "_velocity")[i + 4, 5] = 0.51
    g(s, "cube_brown_position")[7, 2] += 0.005  # inside height band but unsupported
    valid = s.new_tensor([1, 0, 0, 0, 0, 0, 0, 0])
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


def test_grasp_command_through_first_contact(mdp):
    # Same pick after zero, one or two placements, with the approaching cube
    # in a different observation slot each time. Compare identical endpoints.
    s, c, tcp = scene(mdp, 3)
    g = mdp.state.get
    for i, name in enumerate(OBJECTS):
        p = g(s, name + "_position")
        p[:i, 0] -= 0.32
        p[i] = tcp[i] - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    g(s, "previous_action")[:, 6] = 1
    a = s.new_zeros(len(s), 7)
    a[:, 6] = 0.5
    pads = s.new_tensor((1, 0, 1, -1) * 2)
    for angle in (0, 0.25, 0.405):
        post = s.clone()
        g(post, "gripper_q")[:] = angle * pads
        opened = mdp.reward(s, a.requires_grad_(), post, c)[0]
        closed = mdp.reward(s, -a, post, c)[0]
        assert (closed > opened).all()
        assert (torch.autograd.grad(opened.sum(), a)[0][:, 6] < 0).all()
        s = post
    assert torch.equal(mdp._pinches(mdp._hand(s), mdp._pairs(s, c))[0], torch.eye(3))


@pytest.mark.parametrize("held", [False, True])
def test_waypoint_descent_is_inward(mdp, held):
    s, c, tcp = scene(mdp, 4)
    cube = mdp.state.get(s, "object_position")
    tray = mdp.context.get(c, "fixture_position")
    cube[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    miss = s.new_tensor([0.0, 0.005, 0.010, 0.015]).requires_grad_()
    height = s.new_full((4,), 0.045).requires_grad_()
    offset = torch.stack((miss, 0 * miss, height), 1)
    if held:
        mdp.state.get(s, "gripper_q")[:] = s.new_tensor((1, 0, 1, -1) * 2) * 0.405
        tray[:] = cube - offset - s.new_tensor((0, 0, geo.HEIGHT))
    else:
        cube[:] = cube - offset
    a = s.new_zeros(len(s), 7)
    a[:, 6] = -1 if held else 1
    reward = mdp._task_reward(s, a, s, c)
    lateral, vertical = torch.autograd.grad(reward.sum(), (miss, height))
    assert (reward.diff() < 0).all()
    assert (lateral[1:] < 0).all() and (vertical < 0).all()


def test_idle_placement_credit_is_separate_from_success(mdp):
    s, c, _ = scene(mdp, 4)
    post = s.clone()
    g = mdp.state.get
    g(post, "object_position")[1, 2] += 0.0015
    g(post, "object_velocity")[2, 0] = 0.031
    g(post, "object_position")[3, 0] += 0.12
    a = s.new_zeros(len(s), 7)
    a[:, 6] = 1
    score = mdp._task_reward(s, a, post.requires_grad_(), c)
    torch.testing.assert_close(score[:3], score[0].expand(3))
    assert score[3] < score[0]
    grad = torch.autograd.grad(score.sum(), post)[0]
    assert g(grad, "object_position")[:3].abs().max() < 1e-8
    assert mdp._candidate(post, c).tolist() == [1, 0, 0, 0]


def test_approach_carry_and_release_commands(mdp):
    s, c, tcp = scene(mdp, 5)
    g, h = mdp.state.get, mdp.context.get
    cube = g(s, "object_position")
    tray = h(c, "fixture_position")
    cube[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    cube[:2, 0] += 0.20
    cube[:2, 2] -= 0.08
    g(s, "q_des")[1, 0] += 1  # No translation incentive under spring pressure.
    g(s, "gripper_q")[2:] = s.new_tensor((1, 0, 1, -1) * 2) * 0.405
    tray[2:] = cube[2:] - s.new_tensor((0, 0, geo.HEIGHT))
    tray[2, 0] += 0.20
    tray[2, 2] -= 0.08
    tray[3, 2] -= 0.05
    a = s.new_zeros(len(s), 7)
    a[:, 6] = s.new_tensor((1, 1, -1, -1, 1))
    a[2:, 4] = 0.5
    a[4, 0] = 0.5
    score = mdp._task_reward(s, a.requires_grad_(), s, c)
    grad = torch.autograd.grad(score.sum(), a)[0]
    assert (grad[[0, 2], 0] > 0).all() and grad[3, 2] < 0
    assert grad[1, :3].abs().sum() == 0
    assert (grad[2:, 4] < 0).all() and grad[4, 0] < 0


def test_lift_before_transport_to_a_distant_tray(mdp):
    # A distant tray must not turn the expert's initial vertical lift into a penalty.
    s, c, tcp = scene(mdp, 3)
    g = mdp.state.get
    cube = g(s, "object_position")
    cube[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    g(s, "gripper_q")[:] = s.new_tensor((1, 0, 1, -1) * 2) * 0.405
    mdp.context.get(c, "fixture_position")[:] = cube + s.new_tensor((0.3, 0, -task.CUBE_HALF))
    a = s.new_zeros(len(s), 7)
    a[:, 6] = -1
    a[0, 2] = 1
    a[2, 0] = 1
    score = mdp._task_reward(s, a.requires_grad_(), s, c)
    grad = torch.autograd.grad(score.sum(), a)[0]
    assert score[0] > score[1] > score[2]
    assert grad[1, 2] > 0 and grad[1, :2].abs().sum() == 0


def test_transport_guidance_does_not_certify_a_grasp(mdp):
    s, c, tcp = scene(mdp, 3)
    g, h = mdp.state.get, mdp.context.get
    _, wrist = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    cube = g(s, "object_position")
    cube[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT)) + 0.004 * wrist[:, :, 1]
    tray = h(c, "fixture_position")
    tray[:] = cube + s.new_tensor((0.15, 0, -geo.HEIGHT))
    tray[0, 2] -= 0.08
    tray[2, 2] -= 0.08
    g(s, "gripper_q")[:2] = s.new_tensor((1, 0, 1, -1) * 2) * 0.405
    pairs = mdp._pairs(s, c)
    assert not mdp._pinches(mdp._hand(s), pairs)[0].any()
    assert not mdp._candidate(s, c).any()
    a = s.new_zeros(len(s), 7)
    a[:, 6] = -1
    reward = mdp._task_reward(s, a, s, c.requires_grad_())
    grad = h(torch.autograd.grad(reward.sum(), c)[0], "fixture_position")
    assert grad[0, 0] < 0 and grad[1:].abs().sum() == 0


def check_expert_staircase(mdp, rows, trace):
    # Freeze actual postures, remove residual spring/velocity and rate costs,
    # keep action L2 and workspace costs. Exclude the one-time terminal event.
    states, contexts, wins, _ = trace
    pairs = mdp._pairs(states.flatten(0, 1), contexts.flatten(0, 1))
    landed = geo.placed(torch.stack([geo.offset(pair) for pair in pairs], 1))
    first = landed.bool().any(1).view_as(wins).int().argmax(0)
    last = wins.int().argmax(0)
    step = {name: row["step"][row["seed"].argsort()] - 1 for name, row in rows.items()}
    frames = torch.stack(
        (
            step["over_tray_0"],
            first,
            first,
            step["after_first"],
            step["over_tray_1"],
            step["after_second"],
            step["over_tray_2"],
            step["lowered_2"],
            step["lowered_2"],
            last,
        )
    )
    index = frames, torch.arange(len(first))
    s, c = states[index].flatten(0, 1), contexts[index].flatten(0, 1)
    g = mdp.state.get
    a = s.new_zeros(len(s), 7)
    a[:, 6] = s.new_tensor([-1, -1, 1, 1, -1, 1, -1, -1, 1, 1]).repeat_interleave(len(first))
    g(s, "previous_action").copy_(a)
    g(s, "q_des").copy_(g(s, "arm_q"))
    for key in ("arm_dq", "qdot_des", "success_count", *(name + "_velocity" for name in OBJECTS)):
        g(s, key).zero_()
    reward = mdp.reward(s, a, s, c)[0].view_as(frames)
    values = reward / (1 - SuperMimicConfig().gamma)
    print("expert mean R, V", reward.mean(1).tolist(), values.mean(1).tolist())
    assert (reward.diff(dim=0) > 0).all() and values.min() > 0 and values.max() < 10


def check_trace(mdp, trace):
    states, contexts, wins, touches = trace
    streak = wins.unfold(0, 10, 1).all(-1)
    assert streak.any(0).all()
    end = streak.int().argmax(0) + 10
    active = torch.arange(len(wins))[:, None] < end
    s, c = states[active], contexts[active]
    native, contacts = wins[active], touches[active]
    hand = mdp._hand(s)
    pairs = mdp._pairs(s, c)
    clear = torch.stack([geo.contact_margins(hand, pair)[1] for pair in pairs], 1)
    candidates = mdp._candidate(s, c).bool()
    print(
        "expert steps, positives, misses, extras",
        end.tolist(),
        int(native.sum()),
        int((native & ~candidates).sum()),
        int((~native & candidates).sum()),
    )
    print(
        "contacts per color, clear FP, success FP",
        contacts.sum(0).tolist(),
        int((clear[contacts] > 0).sum()),
        int(candidates[contacts.any(1)].sum()),
    )
    assert native.sum() >= 40 and candidates[native].all()
    assert contacts.any(0).all() and (clear[contacts] <= 0).all()
    assert not candidates[contacts.any(1)].any()


@pytest.fixture(scope="module")
@torch.no_grad()
def bank(tmp_path_factory):
    categories = categories_for("color_sort")
    assert list(categories) == [
        "approach_0",
        "pre_grasp_0",
        "over_tray_0",
        "after_first",
        "over_tray_1",
        "after_second",
        "over_tray_2",
        "lowered_2",
    ]
    with closing(make_env(task.TASK, num_envs=4, device="cpu")) as env:
        rows, trace = expert_trace(env)
        check_trace(KukaAdapter(env).mdp, trace)
        check_expert_staircase(KukaAdapter(env).mdp, rows, trace)
        for name in categories:
            row = rows[name]
            assert row["seed"].sort().values.tolist() == list(range(4))
            report = collect.validate_detailed(env, row, name)
            assert report["accepted"].all(), (name, report)
        print("32/32 held")
        meta = dict(
            controller="imp", physics_dt=env.physics_dt, policy_dt=env.step_dt, seeds=list(range(4))
        )
    path = tmp_path_factory.mktemp("sort") / "bank.pt"
    torch.save(dict(task="color_sort", categories=list(categories), states=rows, meta=meta), path)
    return path


@torch.no_grad()
def test_last_release(bank):
    seeds = list(range(4))
    cfg = make_train_env_cfg(
        "color_sort", 4, bank, play=True, forced_category=8, episode_seeds=seeds
    )
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        env.reset()
        assert torch.equal(
            env.sim.data.qpos[:], torch.load(bank, weights_only=True)["states"]["lowered_2"]["qpos"]
        )
        action = torch.zeros(4, 7)
        action[:, 6] = 1
        steps = torch.zeros(4, dtype=torch.long)
        for step in range(1, 31):
            _, reward, term, trunc, _ = env.step(action)
            won = env.termination_manager.get_term("success")
            assert not ((term | trunc) & ~won).any()
            assert (reward[won] > 9).all()
            steps[(steps == 0) & won] = step
            if steps.all():
                break
        print("pure opening from lowered_2", steps.tolist())
        assert steps.all()


@pytest.mark.parametrize("worlds", [16, 64])
@torch.no_grad()
def test_random_capacity(bank, worlds):
    cfg = make_train_env_cfg("color_sort", worlds, bank, seed=17, forced_category=0)
    generator = torch.Generator().manual_seed(42)
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        for label, category in (("live", 0), ("mixed", torch.arange(worlds) % 9)):
            env.event_manager.get_term_cfg("reset_from_bank").params["category"] = category
            env.reset()
            assert (env.extras["reset_category"] == category).all()
            peaks = Peaks(env)
            env.metrics_manager.compute_substep = peaks.observe
            for _ in range(5):
                env.step(2 * torch.rand(worlds, 7, generator=generator) - 1)
                assert not env.sim.data.overflow.any()
            check_peaks(peaks, f"{worlds} {label}")


def test_eval_policy(bank, checkpoint, tmp_path):
    report = tmp_path / "eval.json"
    main(
        [
            "eval",
            "policy",
            "--task",
            "color_sort",
            "--checkpoint",
            str(checkpoint),
            "--bank",
            str(bank),
            "--episodes-per-category",
            "1",
            "--clab-seeds",
            "0",
            "--num-envs",
            "9",
            "--device",
            "cpu",
            "--cuda-graph-mode",
            "auto",
            "--output",
            str(report),
        ]
    )
    results = json.loads(report.read_text())["held_out"]
    assert list(results) == ["full_task", *categories_for("color_sort")]
    assert all(row["episodes"] == 1 and not row["nonfinite"] for row in results.values())


@torch.no_grad()
def test_contact_scan(bank):
    # Sweep the last cube through both pads at tray height. Keep the other
    # placements intact, so contact alone can spoil a complete success.
    cfg = make_train_env_cfg(
        "color_sort", 4, bank, play=True, forced_category=8, episode_seeds=range(4)
    )
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        env.reset()
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        s, c = adapter.read()
        tcp, wrist = IiwaKinematics.tcp_pose(mdp.state.get(s, "arm_q"))
        pairs = mdp._pairs(s, c)
        choice = torch.stack([(pair[0] - tcp).norm(dim=-1) for pair in pairs], 1).argmin(1)
        negatives = 0
        for shift in torch.arange(-8, 9) * 0.0005:
            for i, (cube, rotation, tray, _) in enumerate(pairs):
                ids = (choice == i).nonzero().flatten()
                if len(ids):
                    p = cube + shift * wrist[:, :, 1]
                    p[:, 2] = tray[:, 2] + geo.HEIGHT - 0.0001
                    write_state(
                        env, task.TASK.objects[i], ids, p[ids], quat_from_matrix(rotation[ids])
                    )
            env.sim.forward()
            env.sim.sense()
            env.scene.update(0)
            contact = torch.stack([robot_touches(env, obj) for obj in task.TASK.objects], 1)
            state, context = adapter.read()
            hand = mdp._hand(state)
            clear = torch.stack(
                [geo.contact_margins(hand, pair)[1] for pair in mdp._pairs(state, context)], 1
            )
            assert (clear[contact] <= 0).all()
            assert not mdp._candidate(state, context)[contact.any(1)].any()
            negatives += int(contact.any(1).sum())
        print("near-contact negatives rejected", negatives)
        assert negatives > 0
