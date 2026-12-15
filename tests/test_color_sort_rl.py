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
from clab.cell.control import POLICY_DT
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


def test_unfinished_return_and_command_directions(mdp):
    # Freeze the plant to isolate a stalled command. The rows are reach,
    # descend, close, lift, transport, lower and release respectively.
    s, c, tcp = scene(mdp, 7)
    g = mdp.state.get
    cube = g(s, "object_position")
    cube[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    cube[:2, 2] -= 0.06
    cube[0, 0] += 0.20
    tray = mdp.context.get(c, "fixture_position")
    tray[3:] = cube[3:] - s.new_tensor((0, 0, geo.HEIGHT))
    tray[3:5, 1] += 0.20
    tray[4, 2] -= 0.08
    tray[5, 2] -= 0.05
    g(s, "gripper_q")[3:] = 0.405 * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target")[3:] = mdp.cfg.gripper_closed
    stay = s.new_zeros(len(s), 7)
    stay[:, 6] = s.new_tensor((1, 1, 1, -1, -1, -1, -1))
    progress = stay.clone()
    progress[range(7), [0, 2, 6, 2, 1, 2, 6]] = s.new_tensor((1, -1, -1, 1, 1, -1, 1))
    idle, done = mdp.reward(s, stay.requires_grad_(), s, c)
    # At release the first measurable change is in tendon preload.
    post = mdp.integrate(s, mdp.targets(s, s), progress, c)
    advance = mdp.reward(s, progress, post, c)[0]
    slope = torch.autograd.grad(idle.sum(), stay)[0]
    assert not done.any() and ((progress - stay) * slope).sum(1).min() > 0
    gamma = SuperMimicConfig().gamma
    horizon = sum(gamma**t for t in range(16))
    assert ((advance - idle) * horizon > 0.1).all()
    assert (idle / (1 - gamma) < mdp.bootstrap_limit).all()
    # A non-terminal tail plus even the densest command sequence must
    # stay below the single success event on the last imagined step.
    assert 0.1 * horizon + gamma**16 * mdp.bootstrap_limit < gamma**15 * 10
    for a in (stay, progress, progress.sign() * 3, torch.ones_like(stay)):
        assert (mdp._task_reward(s, a, s, c) < 0.1).all()
    raw = (2 * stay.detach()).requires_grad_()
    cost = mdp.action_bound_cost(raw)
    assert (torch.autograd.grad(cost.sum(), raw)[0][:, 6] * raw[:, 6] > 0).all()


def test_no_unfinished_horizon_can_outpay_the_terminal_event(mdp):
    cfg = SuperMimicConfig()
    # A cube cannot score both its landing and an active reach/carry.
    placed = 0.48 + 0.15
    geometry = max(3 * placed, 2 * placed + 0.12 + 0.10)
    dense = POLICY_DT * (0.25 * geometry + mdp.progress_limit)
    infinite = dense / (1 - cfg.gamma)
    # For any horizon H the stalled return is a convex combination of
    # this infinite sum and the bootstrap limit with weight gamma**H.
    upper = max(infinite, mdp.bootstrap_limit)
    assert upper < 7.5 < 10 * cfg.gamma ** (cfg.horizon - 1)
    short = infinite + cfg.gamma**cfg.horizon * (mdp.bootstrap_limit - infinite)
    assert short < 6.25


def test_blocked_descent_cannot_collect_full_progress(mdp):
    s, c, tcp = scene(mdp, 2)
    g = mdp.state.get
    cube = g(s, "object_position")
    cube[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    mdp.context.get(c, "fixture_position")[:] = cube - s.new_tensor((0, 0, geo.HEIGHT + 0.05))
    g(s, "gripper_q")[:] = 0.405 * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target")[:] = mdp.cfg.gripper_closed
    a = s.new_zeros(2, 7)
    a[:, 2], a[:, 6] = -0.8, -1
    # Same command, but only the second TCP moves towards the release height.
    position = tcp.clone()
    position[1, 2] -= 0.005
    cost, _ = mdp._command_terms(s, a.requires_grad_(), s, c, position)
    assert cost[0] - cost[1] > 0.5
    assert torch.autograd.grad(cost.sum(), a)[0][0, 2] > 0


def test_shared_gripper_bias_recovers_from_closing_everywhere(mdp):
    # A correct local sign at T8 was insufficient. Backpropagate through
    # one shared logit across the seven starts, including mid-preload.
    s, c, tcp = scene(mdp, 7)
    g = mdp.state.get
    cube = g(s, "object_position")
    tray = mdp.context.get(c, "fixture_position")
    cube[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    # T7, T8, T16, T13, T10, T20 and the approach from T6.
    cube[5:, 2] -= 0.06
    cube[6, 0] += 0.18
    tray[:] = cube - s.new_tensor((0, 0, geo.HEIGHT))
    tray[2:, 0] += 0.22
    tray[:3, 2] -= s.new_tensor((0.056, 0.004, 0.09))
    g(s, "gripper_q")[:4] = 0.405 * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target")[:4, 0] = s.new_tensor((0.8, 0.8, 0.8, 0.64))
    g(s, "previous_action")[:4, 6] = -1
    bias = s.new_tensor(-0.2, requires_grad=True)
    a = torch.cat((s.new_zeros(7, 6), bias.expand(7, 1)), dim=1)
    post = mdp.integrate(s, mdp.targets(s, s), a, c)
    reward, done = mdp.reward(s, a, post, c)
    assert not done.any()
    gradient = torch.autograd.grad(reward.sum(), a, retain_graph=True)[0]
    assert gradient[1, 6] > -gradient[[0, 2, 3, 4], 6].sum()
    assert torch.autograd.grad(reward.mean(), bias)[0] > 0
    # Preload must finish before lifting, and a distant new pick requires
    # lateral approach before the final vertical descent.
    assert gradient[0, 2] < 0 and gradient[2, 0] > 0
    assert gradient[5, 2] < 0 and gradient[6, 0] > 0
    assert (gradient[5:, 6] > 0).all()


def test_release_cannot_profit_from_drag_or_regrasp(mdp):
    s, c, tcp = scene(mdp, 6)
    g = mdp.state.get
    cube = g(s, "object_position")
    cube[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    mdp.context.get(c, "fixture_position")[:] = cube - s.new_tensor((0, 0, geo.HEIGHT))
    # Lowered and still pinching, unloading with clear pads, then fully open.
    g(s, "gripper_q")[:2] = 0.405 * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target")[:, 0] = s.new_tensor((0.8, 0.8, 0.12, 0.12, 0, 0))
    opened = s.new_zeros(6, 7)
    opened[:, 6] = 1
    drag = opened.clone()
    drag[::2, 0] = 1
    drag[1::2, 4] = -1
    post = s.clone()
    g(post, "gripper_target").sub_(0.04).clamp_min_(0)
    good = mdp._task_reward(s, opened, post, c)
    assert (good > mdp._task_reward(s, -opened, s, c)).all()
    assert (good > mdp._task_reward(s, drag, post, c)).all()
    g(post, "object_position")[:, 0] += 0.08
    assert (good > mdp._task_reward(s, drag, post, c)).all()


def test_release_credit_until_the_tendon_is_open(mdp):
    s, c, tcp = scene(mdp, 3)
    g = mdp.state.get
    cube = g(s, "object_position")
    cube[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    mdp.context.get(c, "fixture_position")[:] = cube - s.new_tensor((0, 0, geo.HEIGHT))
    # The pads are clear but the tendon is still unloading. Compare
    # a stall, a further opening and the same opening with lateral drift.
    g(s, "gripper_target")[:] = 0.12
    post = s.clone()
    g(post, "gripper_target")[1:] = 0.08
    a = s.new_zeros(3, 7)
    a[:, 6] = 1
    a[2, 0] = 0.5
    cost, _ = mdp._command_terms(s, a, post, c, tcp)
    assert cost[1] < cost[2] < cost[0]
    assert (cost[2] - cost[1]).item() == pytest.approx(0.25)


def test_wrist_braking_leaves_a_loaded_lift_free(mdp):
    s, c, tcp = scene(mdp, 3)
    g = mdp.state.get
    cube = g(s, "object_position")
    cube[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    mdp.context.get(c, "fixture_position")[:] = cube + s.new_tensor((0.2, 0, -geo.HEIGHT))
    g(s, "gripper_q")[:] = 0.405 * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target")[:] = mdp.cfg.gripper_closed
    post = s.clone()
    g(post, "arm_q")[1:, 5] = s.new_tensor((110, -110)).deg2rad()
    a = s.new_zeros(len(s), 7)
    a[:, 6] = -1
    # Hold the TCP and hand fixed to separate the wrist cost from FK.
    cost, _ = mdp._command_terms(s, a.requires_grad_(), post.requires_grad_(), c, tcp)
    command, end = torch.autograd.grad(cost.sum(), (a, post))
    wrist = g(end, "arm_q")[:, 5]
    assert wrist[2] < wrist[0] == 0 < wrist[1]
    assert (command[:, 2] < 0).all() and (cost[1:] > cost[0]).all()
    # Approaching the push band at 40 deg/s needs a head start.
    g(s, "arm_q")[:, 5] = s.new_tensor(95).deg2rad()
    g(s, "arm_dq")[:, 5] = s.new_tensor((-40, 0, 40)).deg2rad()
    inward, still, outward = mdp._wrist_cost(s)
    assert inward == still == 0 < outward
    assert outward.item() == pytest.approx(2.0)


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


def test_close_without_retreat_or_rotation(mdp):
    # At the grasp point all six pose commands should stop and the
    # seventh component should close, even if the actuator has not moved.
    s, c, tcp = scene(mdp, 3)
    for i, obj in enumerate(OBJECTS):
        mdp.state.get(s, obj + "_position")[i] = tcp[i] - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    a = s.new_tensor((0.25, -0.4, 0.8, -0.3, 0.2, -0.4, 1.3)).repeat(3, 1)
    a[1, :6].neg_()
    reward = mdp.reward(s, a.requires_grad_(), s, c)[0]
    grad = torch.autograd.grad(reward.sum(), a)[0]
    assert (grad * a < 0).all()
    still = torch.zeros_like(a)
    still[:, 6] = -1
    assert (mdp.reward(s, still, s, c)[0] > reward).all()


def test_return_from_tray_is_not_the_next_pregrasp(mdp):
    # Both starts have an open hand 60 mm above a grasp. At T6 the
    # underlying cube is already sorted. T20 is above the unfinished one.
    s, c, tcp = scene(mdp, 2)
    g = mdp.state.get
    p = g(s, "object_position")
    p[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT + 0.06))
    tray = mdp.context.get(c, "fixture_position")
    tray[:] = p - s.new_tensor((0, 0, geo.HEIGHT))
    tray[1, 0] -= 0.2
    g(s, "cube_green_position")[0] = p[0] + s.new_tensor((0.2, 0, 0))
    a = s.new_zeros(2, 7)
    a[:, 2] = -0.25
    down = mdp._task_reward(s, a.requires_grad_(), s, c)
    grad = torch.autograd.grad(down.sum(), a)[0]
    assert grad[0, 0] > 0 and grad[0, 2] > 0 > grad[1, 2]
    assert grad[0, 6] > grad[1, 6] > 0
    across = a.detach().clone()
    across[:, 2] = 0
    across[:, 0] = 0.25
    better = mdp._task_reward(s, across, s, c) > down
    assert better.tolist() == [True, False]
    # A saturated downward request still needs a restoring gradient.
    a = a.detach()
    a[:, 2] = -1.25
    score = mdp._task_reward(s, a.requires_grad_(), s, c)
    assert torch.autograd.grad(score.sum(), a)[0][0, 2] > 0


def test_descend_without_sweeping_past_the_next_cube(mdp):
    s, c, tcp = scene(mdp, 2)
    mdp.state.get(s, "object_position")[:] = tcp - s.new_tensor(
        (0.003, 0, task.GRASP_HEIGHT + 0.06)
    )
    a = s.new_tensor((0.5, 0, -0.5, 0, 0, 0, 1)).repeat(2, 1)
    a[1, 0] = -0.1
    reward = mdp._task_reward(s, a.requires_grad_(), s, c)
    grad = torch.autograd.grad(reward.sum(), a)[0]
    assert reward[1] > reward[0]
    assert grad[0, 0] < grad[1, 0] < 0 and (grad[:, 2] < 0).all()


def test_clear_the_last_cube_through_the_success_hold(mdp):
    s, c, tcp = scene(mdp, 2)
    g = mdp.state.get
    cube = g(s, "object_position")
    cube[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    mdp.context.get(c, "fixture_position")[:] = cube - s.new_tensor((0, 0, geo.HEIGHT))
    g(s, "gripper_q")[1] = 0.405 * s.new_tensor((1, 0, 1, -1) * 2)
    a = s.new_zeros(2, 7)
    a[:, 6] = -0.2
    grad = torch.autograd.grad(mdp._task_reward(s, a.requires_grad_(), s, c).sum(), a)[0]
    assert (grad[:, 6] > 0).all()
    assert grad[0, 2] > 0 and grad[1, 2] == 0


def test_closure_keeps_an_eccentric_cube_between_the_jaws(mdp):
    # During the stroke the TCP can slip along the pad face and down the
    # cube without losing overlap. Crossing an edge is a different case.
    s, c, tcp = scene(mdp, 2)
    g = mdp.state.get
    _, wrist = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    p = g(s, "object_position")
    p[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT - 0.008))
    p += s.new_tensor([0.016, 0.04])[:, None] * wrist[:, :, 0]
    fingers = s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_q")[:] = 0.36 * fingers
    g(s, "gripper_target").fill_(0.44)
    a = s.new_tensor((0.2, 0, -0.3, 0, 0, 0, 0.5)).repeat(2, 1)
    post = s.clone()
    g(post, "setpoint_velocity")[:, 0] = 0.1
    score = mdp._task_reward(s, a.requires_grad_(), post.requires_grad_(), c)
    grad, end = torch.autograd.grad(score.sum(), (a, post))
    assert g(end, "setpoint_velocity")[0, 0] < 0
    assert grad[0, 0] < 0 and grad[0, 2] > 0 and grad[0, 6] < 0
    prediction = s.clone()
    g(prediction, "gripper_q")[:] = 0.55 * fingers
    close = s.new_zeros(2, 7)
    close[:, 6] = -1
    post = mdp.integrate(s, mdp.targets(s, prediction), close, c)
    held, _, _ = mdp._pinches(mdp._hand(post), mdp._pairs(post, c))
    assert held[:, 0].tolist() == [1, 0]
    torch.testing.assert_close(g(post, "gripper_q")[1], g(prediction, "gripper_q")[1])


def test_preload_then_lift_and_carry_level(mdp):
    s, c, tcp = scene(mdp, 3)
    g = mdp.state.get
    p = g(s, "object_position")
    p[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    tray = mdp.context.get(c, "fixture_position")
    tray[:] = p + s.new_tensor((0.15, 0, -task.CUBE_HALF))
    tray[2, 2] -= 0.10
    g(s, "gripper_q")[:] = 0.405 * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target")[:, 0] = s.new_tensor((0.64, 0.8, 0.8))
    g(s, "previous_action")[:, 6] = -1
    a = s.new_zeros(3, 7)
    a[:, 2] = s.new_tensor((0.4, 0.4, -0.4))
    a[:, 6] = -1
    grad = torch.autograd.grad(mdp._task_reward(s, a.requires_grad_(), s, c).sum(), a)[0]
    assert grad[0, 2] < 0 < grad[1, 2]
    assert grad[2, 0] > 0 and grad[2, 2] > 0
    # A zero command starts opening. Recover the lift without waiting
    # for a second closing stroke on an already loaded cube.
    g(s, "previous_action")[0, 6] = 0
    grad = torch.autograd.grad(mdp._task_reward(s, a, s, c).sum(), a)[0]
    assert grad[0, 2] > 0


def test_brake_before_the_rim_even_with_a_saturated_command(mdp):
    s, c, tcp = scene(mdp, 3)
    g = mdp.state.get
    p = g(s, "object_position")
    p[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    tray = mdp.context.get(c, "fixture_position")
    tray[:] = p - s.new_tensor((0, 0, geo.HEIGHT + 0.05))
    tray[:2, 0] += 0.075
    g(s, "gripper_q")[:] = 0.405 * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target").fill_(mdp.cfg.gripper_closed)
    a = s.new_zeros(3, 7)
    a[:, 2] = s.new_tensor((-1.4, -1.4, -0.5))
    a[:, 6] = -1
    post = s.clone()
    g(post, "setpoint_velocity")[1:, 2] = -mdp.cfg.setpoint_speed
    score = mdp._task_reward(s, a.requires_grad_(), post.requires_grad_(), c)
    command, end = torch.autograd.grad(score.sum(), (a, post))
    speed = g(end, "setpoint_velocity")[:, 2]
    assert score[1] < score[0]
    assert (command[:2, 2] > 0).all() and command[2, 2] < 0
    assert speed[1] > 0 and speed[2] == 0
    opened = a.detach().clone()
    opened[:, 6] = 1
    loss = score - mdp._task_reward(s, opened, post, c)
    assert loss[0] > loss[2] > 0


def test_open_an_empty_pinch_at_the_tray_wall_before_lifting(mdp):
    s, c, tcp = scene(mdp, 3)
    g = mdp.state.get
    g(s, "object_position")[:] = tcp + s.new_tensor((0, 0.06, 0))
    tray = mdp.context.get(c, "fixture_position")
    tray[:] = tcp - s.new_tensor((0.07, 0, 0.02))
    tray[2, 0] -= 0.15
    g(s, "gripper_q")[:] = 0.68 * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target").fill_(mdp.cfg.gripper_closed)
    a = s.new_zeros(3, 7)
    a[:, 2] = s.new_tensor((1.5, 0.5, 0.5))
    a[:, 6] = -1.5
    grad = torch.autograd.grad(mdp._task_reward(s, a.requires_grad_(), s, c).sum(), a)[0]
    assert (grad[:2, 2] < 0).all() and grad[2, 2] > 0
    assert (grad[:2, 6] > grad[2, 6]).all() and grad[2, 6] > 0


def test_shallow_bilateral_slip_keeps_the_measured_increment(mdp):
    s, c, tcp = scene(mdp, 1)
    g = mdp.state.get
    _, wrist = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    p = g(s, "object_position")
    p[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT)) + 0.016 * wrist[:, :, 0]
    g(s, "gripper_q")[:] = s.new_tensor((0.40727, 0.00051, 0.40475, -0.40112) * 2)
    g(s, "gripper_target").fill_(0.64)
    measured = s.clone()
    g(measured, "object_position").add_(0.0004 * wrist[:, :, 0])
    pair = mdp._pairs(measured, c)[0]
    gaps = geo.jaw_gaps(mdp._pads(mdp._hand(measured)), pair[:2])
    assert (gaps < 0).all() and (gaps > -0.00055).all()
    a = s.new_zeros(1, 7)
    a[:, 6] = -1
    post = mdp.integrate(s, mdp.targets(s, measured), a, c)
    torch.testing.assert_close(g(post, "object_position"), pair[0], atol=1e-7, rtol=0)


def test_loaded_projection_does_not_invent_a_grasp(mdp):
    # One loaded crossing per colour. Misses, opening, an eccentric
    # pinch and an empty closed hand must keep their learned deltas.
    s, c, tcp = scene(mdp, 7)
    g = mdp.state.get
    q = s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_q")[:] = 0.36 * q
    g(s, "gripper_target").fill_(0.44)
    for i, obj in enumerate(OBJECTS):
        p = g(s, obj + "_position")
        p[i] = tcp[i] - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    p = g(s, "object_position")
    p[3:] = tcp[3:] - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    p[3, 0] += 0.04
    p[5] += 0.004 * IiwaKinematics.tcp_pose(g(s, "arm_q"))[1][5, :, 1]
    g(s, "gripper_q")[5] = 0.405 * q
    g(s, "gripper_q")[6] = 0.6 * q
    a = s.new_zeros(len(s), 7)
    a[:, 6] = -1
    a[4, 6] = 1
    prediction = s.clone()
    g(prediction, "gripper_q")[:] = 0.55 * q
    corrected = mdp.integrate(s, mdp.targets(s, prediction), a, c)
    held, _, width = mdp._pinches(mdp._hand(corrected), mdp._pairs(corrected, c))
    assert torch.equal(held[:3], torch.eye(3)) and not held[3:].any()
    assert ((width[:3] - 0.04445).abs() < 0.0001).all()
    torch.testing.assert_close(g(corrected, "gripper_q")[3:], g(prediction, "gripper_q")[3:])
    assert (g(corrected, "gripper_target")[:3] > g(s, "gripper_target")[:3]).all()


def test_bounce_defers_regrasp_without_placement_credit(mdp):
    s, c, tcp = scene(mdp, 3)
    g = mdp.state.get
    g(s, "object_position")[:, 2] += s.new_tensor([-0.014, 0.011, -0.014])
    g(s, "object_velocity")[:2, 4] = 2
    g(s, "cube_green_position")[:, 0] += 0.15
    pairs = mdp._pairs(s, c)
    target = mdp._target(s, pairs, mdp._hand(s), IiwaKinematics.tcp_pose(g(s, "arm_q")))
    assert not target.landed[:, 0].any() and not mdp._candidate(s, c).any()
    assert target.settling[:, 0].tolist() == [True, False, False]
    assert torch.equal(target.approach[0, :2], tcp[0, :2] - pairs[1][0][0, :2])
    assert torch.equal(target.approach[1:, :2], tcp[1:, :2] - pairs[0][0][1:, :2])


def test_lift_follows_fingers_despite_lagging_cube_velocity(mdp):
    s, c, tcp = scene(mdp, 1)
    g = mdp.state.get
    p = g(s, "cube_green_position")
    p[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    g(s, "gripper_q")[:] = 0.405 * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target").fill_(0.7)
    a = s.new_zeros(1, 7)
    a[:, 2], a[:, 6] = 1, -1
    q = g(s, "arm_q").clone().requires_grad_()
    dz = torch.autograd.grad(IiwaKinematics.tcp_pose(q)[0][:, 2].sum(), q)[0]
    prediction = s.clone()
    g(prediction, "arm_q").add_(0.005 * dz / dz.square().sum())
    post = mdp.integrate(s, mdp.targets(s, prediction), a, c)
    rise = g(post, "cube_green_position")[:, 2] - p[:, 2]
    assert 0.0045 < rise < 0.0055
    assert mdp._pinches(mdp._hand(post), mdp._pairs(post, c))[0][0, 1]


def test_overhead_reach_protects_only_undisturbed_tray_cubes(mdp):
    # T6 starts above the previous tray, still inside the 100 mm radius.
    # Guard both ends of a stroke, not a falling cube, pinch or side impact.
    s, c, tcp = scene(mdp, 6)
    g = mdp.state.get
    p = g(s, "object_position")
    p[:] = tcp
    p[:4, 2] -= s.new_tensor([0.077, 0.043, 0.043, 0.077])
    p[4:, 2] -= task.GRASP_HEIGHT
    p[5, 1] += 0.025
    tray = mdp.context.get(c, "fixture_position")
    tray[:] = p - s.new_tensor((0, 0, geo.HEIGHT))
    tray[3, 2] -= 0.003
    g(s, "gripper_q")[4] = 0.405 * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target")[4] = 0.64
    gaps = geo.jaw_gaps(mdp._pads(mdp._hand(s)), mdp._pairs(s, c)[0][:2])
    assert gaps[5].min() < 0 < gaps[5].max()
    predicted = s.clone()
    # Approach and retreat through the clearance margin in one stride.
    q = g(s, "arm_q").clone().requires_grad_()
    dz = torch.autograd.grad(IiwaKinematics.tcp_pose(q)[0][0, 2], q)[0][0]
    down = -0.005 * dz / dz.square().sum()
    g(predicted, "arm_q")[1] += down
    g(s, "arm_q")[2] += down
    p1 = g(predicted, "object_position")
    p1[:3, 2] += 0.005
    p1[3, 2] -= 0.003
    p1[4, 0] += 0.0004
    p1[5, 1] -= 0.003
    g(predicted, "object_velocity")[3, 4] = 0.2
    a = s.new_zeros(len(s), 7)
    a[:, 6] = 1
    a[4, 6] = -1
    post = mdp.integrate(s, mdp.targets(s, predicted), a, c)
    torch.testing.assert_close(g(post, "object_position")[0], p[0])
    torch.testing.assert_close(g(post, "object_position")[1:], p1[1:], atol=1e-7, rtol=0)
    assert g(post, "object_velocity")[3].norm() == 0
    assert mdp._pinches(mdp._hand(post), mdp._pairs(post, c))[0][4, 0]


def test_isolated_cube_cannot_take_off_with_another_colour(mdp):
    from clab.cell.workspace import TABLE_Z

    s, c, tcp = scene(mdp, 5)
    g, h = mdp.state.get, mdp.context.get
    cube = g(s, "cube_brown_position")
    tray = h(c, "tray_brown_position")
    tray[:, 2] = TABLE_Z
    cube[:, 2] = TABLE_Z + geo.HEIGHT - 0.0001
    # Already in motion, off support, a neighbour in range, or ordinary
    # compression on the floor: none of these permits immobilization.
    g(s, "cube_brown_velocity")[1, 0] = 0.02
    cube[2, 2] += 0.04
    g(s, "cube_green_position")[3] = cube[3] + s.new_tensor((0.06, 0, 0))
    assert ((tcp - cube).norm(dim=-1) > 0.1).all()
    prediction = s.clone()
    g(prediction, "cube_brown_position")[:, 2] += s.new_tensor([0.005] * 4 + [-0.0005])
    g(prediction, "cube_brown_velocity")[:, 2] = 0.1
    post = mdp.integrate(s, mdp.targets(s, prediction), s.new_zeros(len(s), 7), c)
    for key in ("cube_brown_position", "cube_brown_velocity"):
        torch.testing.assert_close(g(post, key)[0], g(s, key)[0])
        torch.testing.assert_close(g(post, key)[1:], g(prediction, key)[1:])


def test_only_settle_a_clear_slow_landing_inside_the_tray(mdp):
    s, c, tcp = scene(mdp, 6)
    g = mdp.state.get
    cube = g(s, "object_position")
    cube[:] = tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT))
    tray = mdp.context.get(c, "fixture_position")
    tray[:] = cube - s.new_tensor((0, 0, geo.HEIGHT + 0.003))
    tray[1, 0] += geo.CLEARANCE + 0.005
    g(s, "object_velocity")[2, 0] = 0.1
    g(s, "gripper_q")[3] = 0.405 * s.new_tensor((1, 0, 1, -1) * 2)
    predicted = s.clone()
    g(predicted, "object_position")[:4, 2] -= 0.003
    g(predicted, "object_position")[5, 2] -= 0.0025
    g(predicted, "object_velocity")[5, 2] = 0.1
    g(predicted, "object_velocity")[:, 4] = 0.2
    a = s.new_zeros(len(s), 7)
    a[:, 6] = 1
    delta = mdp.targets(s, predicted).requires_grad_()
    post = mdp.integrate(s, delta, a, c)
    assert g(post, "object_velocity")[0].norm() == 0
    torch.testing.assert_close(g(post, "object_velocity")[1:], g(predicted, "object_velocity")[1:])
    assert mdp._candidate(post, c).tolist() == [1, 0, 0, 0, 0, 0]
    # A projection on one row must not detach free rotations elsewhere.
    grad = torch.autograd.grad(g(post, "object_rotation")[:, 1].sum(), delta)[0]
    assert (mdp.delta.get(grad, "object_rotation")[1:].norm(dim=1) > 0).all()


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
    assert native.sum() >= 40 and torch.equal(candidates, native)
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
        "pre_grasp_1",
        "pre_grasp_2",
        "grasped_0",
        "grasped_1",
        "grasped_2",
        "lifted_0",
        "lifted_1",
        "lifted_2",
        "lowered_0",
        "lowered_1",
        "approach_1",
        "approach_2",
    ]
    with closing(make_env(task.TASK, num_envs=4, device="cpu")) as env:
        rows, trace = expert_trace(env)
        check_trace(KukaAdapter(env).mdp, trace)
        check_expert_staircase(KukaAdapter(env).mdp, rows, trace)

        phase_names = [phase.name for phase in task.expert(env).phases]

        def steps(name):
            row = rows[name]
            return row["step"][row["seed"].argsort()]

        for k in range(3):
            if k:
                name = f"approach_{k}"
                gap = steps(f"pre_grasp_{k}") - steps(name)
                assert ((0 < gap) & (gap <= SuperMimicConfig().horizon)).all()
                assert (rows[name]["phase"] == phase_names.index(f"pick_{k}_descend")).all()
                assert (rows[name]["gripper_goal"] == 0).all()
            grasped = steps(f"grasped_{k}")
            gap = grasped - steps(f"pre_grasp_{k}")
            assert categories[f"grasped_{k}"].after_steps == 16
            assert (gap == 16).all()
            lifted = steps(f"lifted_{k}")
            hover = steps(f"over_tray_{k}")
            assert ((grasped < lifted) & (lifted < hover)).all()
            assert (hover < steps(f"lowered_{k}")).all()
            # Both lift completion and the odd-seed carry midpoint are in carry.
            carry = f"place_{k}_carry"
            assert categories[f"lifted_{k}"].alternate_midpoint == carry
            assert (rows[f"lifted_{k}"]["phase"] == phase_names.index(carry)).all()

        for name in categories:
            row = rows[name]
            assert row["seed"].sort().values.tolist() == list(range(4))
            report = collect.validate_detailed(env, row, name)
            assert report["accepted"].all(), (name, report)
        print(f"{len(categories) * 4} holds passed")
        meta = dict(
            controller="imp", physics_dt=env.physics_dt, policy_dt=env.step_dt, seeds=list(range(4))
        )
    path = tmp_path_factory.mktemp("sort") / "bank.pt"
    torch.save(dict(task="color_sort", categories=list(categories), states=rows, meta=meta), path)
    return path


def test_approach_retries_stay_on_the_same_path(monkeypatch):
    from clab.rl.tasks.color_sort import bridges

    def row(seed, step):
        return {"seed": torch.tensor([seed]), "step": torch.tensor([step])}

    calls = []

    def validate(env, rows, category):
        calls.append((rows["seed"].tolist(), rows["step"].tolist()))
        return {"accepted": rows["step"] == 60}

    monkeypatch.setattr(bridges, "validate_detailed", validate)
    candidates = [
        [row(3, 59), row(3, 60)],
        [row(7, 60), row(7, 61)],
        [row(9, 62), row(9, 63), row(9, 61)],
    ]
    name = "approach_2"
    rows = bridges.select_approaches(None, name, categories_for("color_sort")[name], candidates)
    assert calls == [([3, 7, 9], [59, 60, 62]), ([3, 9], [60, 63]), ([9], [61])]
    # The exhausted seed still goes to production validation as a rejection.
    assert rows["seed"].tolist() == [3, 7, 9]
    assert rows["step"].tolist() == [60, 60, 62]


@pytest.mark.parametrize("count", [8, 18])
@torch.no_grad()
def test_legacy_bank(bank, tmp_path, count):
    saved = torch.load(bank, weights_only=True)
    old = saved["categories"][:count]
    saved["categories"] = old
    saved["states"] = {name: saved["states"][name] for name in old}
    path = tmp_path / "legacy.pt"
    torch.save(saved, path)
    cfg = make_train_env_cfg(
        "color_sort", count, path, play=True, forced_category=list(range(1, count + 1)),
        episode_seeds=[0] * count,
    )
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        env.reset()
        expected = torch.stack([saved["states"][name]["qpos"][0] for name in old])
        assert torch.equal(env.sim.data.qpos[:], expected)
        assert env.extras["reset_category"].tolist() == list(range(1, count + 1))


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
        total = 1 + len(categories_for("color_sort"))
        for label, category in (("live", 0), ("mixed", torch.arange(worlds) % total)):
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
            str(1 + len(categories_for("color_sort"))),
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


def test_candidate_native_rest_and_exact_support(mdp):
    from clab.env.task import REST_ANGULAR, REST_LINEAR

    s, c, _ = scene(mdp, 13)
    g = mdp.state.get
    for i, obj in enumerate(OBJECTS):
        v = g(s, obj + "_velocity")
        v[0, 0] = REST_LINEAR
        v[0, 5] = REST_ANGULAR
        v[1 + i, 1] = REST_LINEAR + 1e-4
        v[4 + i, 3] = REST_ANGULAR + 1e-4
        p = g(s, obj + "_position")
        p[7 + i, 2] += 0.0005  # Air gap within the native height band.
        q = g(s, OBJECTS[(i + 1) % 3] + "_position")
        p[10 + i], q[10 + i] = q[0], p[0]
    assert (mdp._candidate(s, c) == (torch.arange(len(s)) == 0)).all()


def test_pinch_requires_both_pad_faces(mdp):
    # All openings are in the loaded band. First centre, then graze just
    # one pad, then centre again with a small air gap to both pads.
    s, c, tcp = scene(mdp, 3)
    g = mdp.state.get
    _, wrist = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    q = s.new_tensor((0.405, 0.405, 0.40))
    g(s, "gripper_q").copy_(q[:, None] * s.new_tensor((1, 0, 1, -1) * 2))
    p = g(s, "cube_brown_position")
    p.copy_(tcp - s.new_tensor((0, 0, task.GRASP_HEIGHT)))
    p[1] += 0.001 * wrist[1, :, 1]
    held, between, op = mdp._pinches(mdp._hand(s), mdp._pairs(s, c))
    assert ((op > mdp.held_band[0]) & (op < mdp.held_band[1])).all()
    assert between[:, 2].all() and held[:, 2].tolist() == [1, 0, 0]


def test_release_beside_sloping_follower(mdp):
    # Place a cube corner across a plane that supports the true follower
    # hull. The mesh's principal box extends beyond this slanted side.
    s, c, _ = scene(mdp, 2)
    hand = mdp._hand(s)
    slots, vertices = hand.mesh_hulls[-1]
    normal = s.new_tensor((0, 1, 0.1))
    normal = normal / normal.norm()
    vertex = vertices[(vertices @ normal).argmax()]
    rotation = hand.geom_rotation[:, slots[0]]
    face = hand.geom_position[:, slots[0]] + rotation @ vertex
    axis = rotation @ normal
    cube = face + task.CUBE_HALF * axis.sign() + s.new_tensor([[0.0015], [-0.0015]]) * axis
    _, basis, tray, frame = mdp._pairs(s, c)[0]
    _, clear = geo.contact_margins(hand, (cube, basis, tray, frame))
    assert clear[0] > 0.0014 and clear[1] < 0


@pytest.mark.parametrize("k", [1, 2])
def test_later_pregrasp_requires_same_seated_cubes(monkeypatch, k):
    from types import SimpleNamespace

    from clab.rl import reset_validation as rv

    # Only transient motion during the first half of the hold is allowed.
    ticks = torch.tensor([0, 1, 5, 6, 10, 1, 1, 1, 1])
    n = len(ticks)
    env = SimpleNamespace(scene={}, episode_length_buf=ticks)
    arm = SimpleNamespace(_gripper_goal=torch.zeros(n, 1))
    monkeypatch.setattr(rv, "arm_term", lambda env: arm)
    monkeypatch.setattr(rv, "_between_pads", lambda env, name, ids: torch.ones(n, dtype=torch.bool))

    def entity(**data):
        return SimpleNamespace(data=SimpleNamespace(**data))

    for i, color in enumerate(task.COLORS):
        tray = torch.tensor([0.4, 0.2 * i, 0.0]).repeat(n, 1)
        point = tray + torch.tensor([0.0 if i < k else 0.2, 0.0, geo.HEIGHT])
        env.scene[f"tray_{color}"] = entity(
            root_link_pos_w=tray, root_link_quat_w=yaw_quaternion(torch.zeros(n))
        )
        env.scene[f"cube_{color}"] = entity(
            root_link_pos_w=point,
            root_link_lin_vel_w=torch.zeros_like(point),
            root_link_ang_vel_w=torch.zeros_like(point),
        )
        env.scene[f"{color}_support"] = entity(found=torch.full((n, 1), i < k))
        env.scene[f"robot_cube_{color}"] = entity(found=torch.zeros(n, 1, dtype=torch.bool))
    start = rv._sort_positions(env, task.TASK.objects)
    env.scene["cube_red"].data.root_link_lin_vel_w[:5, 0] = 0.011
    env.scene["red_support"].data.found[5] = False
    env.scene["robot_cube_red"].data.found[6] = True
    env.scene["cube_red"].data.root_link_pos_w[7, 0] += 0.006
    contacts = SimpleNamespace(pad_ids=[])
    categories = categories_for("color_sort")
    ok = rv._sort_ok(env, categories[f"pre_grasp_{k}"], contacts, start)
    assert ok.nonzero().flatten().tolist() == [1, 2, 8]
    previous = "after_first" if k == 1 else "after_second"
    strict = rv._sort_ok(env, categories[previous], contacts, start)
    assert strict.nonzero().flatten().tolist() == [8]
