"""CPU regressions for shape_sorter replay, keyed insertions, release and policy deployment.

Run uv run pytest -qs tests/test_shape_sorter_rl.py. Poses are in iiwa_link_0,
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
from clab.rl.kuka_mdp import Fields, matrix_to_six, six_to_matrix
from clab.rl.reset_categories import Category, categories_for
from clab.rl.resets import restore, snapshot
from clab.rl.task_geometry import distance_reward
from clab.rl.tasks.shape_sorter import geometry as geo
from clab.rl.tasks.shape_sorter.binding import CONTACT_CAPACITY
from clab.rl.tasks.shape_sorter.capture import BLOCKS, ShapeSorterCapture
from clab.rl.tasks.shape_sorter.mdp import ShapeSorterMDP
from clab.rl.tasks.shape_sorter.release import clearance
from clab.tasks.shape_sorter import task


def check_rim_capacity(env):
    # A cross grazing several hole rims exceeds Warp's default 64 sensor
    # matches. Load all four shapes on the top surface in the same world.
    env.sim.reset()
    base = torch.tensor(env.sim.mj_model.body("base/base").pos, dtype=torch.float32)
    poses = (
        ("cross", 0.009, 0.039, torch.pi / 4),
        ("square", 0.060, 0.048, 0.0),
        ("triangle", -0.046, 0.041, torch.pi / 3),
        ("circle", -0.015, -0.020, 0.0),
    )
    for name, x, y, yaw in poses:
        p = base + torch.tensor([x, y, task.BASE_TOP + task.HALF_HEIGHT - 0.0001])
        write_state(env, name, torch.tensor([0]), p[None], yaw_quaternion(torch.tensor([yaw])))
    env.sim.forward()
    env.sim.sense()
    env.scene.update(0)
    assert env.scene["cross_support"].data.found[0].max() > 64
    peaks = Peaks(env)
    peaks.observe()
    check_peaks(peaks, "rim")


def qpos0(env):
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print("qpos0", data.ncon, data.nefc)
    return data.ncon, data.nefc


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("smoke")
    cfg = make_train_env_cfg("shape_sorter", 4, seed=17)
    assert (cfg.sim.nconmax, cfg.sim.njmax) == CONTACT_CAPACITY
    assert cfg.terminations["object_fell"].params == {"entity_name": task.SHAPES}
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        ncon, nefc = qpos0(env)
        assert ncon == 0 and nefc < cfg.sim.njmax
        assert cfg.sim.contact_sensor_maxmatch == task.TASK.nconmax
        env.sim.reset()
        env.sim.step()
        assert not env.sim.data.overflow.any()
        check_rim_capacity(env)
        env.reset()
        adapter = KukaAdapter(env)
        _, c = adapter.read()
        h = adapter.mdp.context.get
        model = env.sim.mj_model
        for i, name in enumerate(task.SHAPES):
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
        geoms = [model.geom(k).id for k in ShapeSorterCapture.task_geoms]
        assert len(geoms) == 56
        assert torch.equal(
            h(c, "geom_friction").view(4, -1, 3)[:, 12:-1], env.sim.model.geom_friction[:, geoms]
        )
        # EVD2 applies one shared surface multiplier to all 50 base boxes and
        # six block colliders. The fixed base has no randomized inertial fields.
        friction = env.sim.model.geom_friction[:, geoms, 0]
        scale = friction / torch.tensor(model.geom_friction[geoms, 0], dtype=friction.dtype)
        torch.testing.assert_close(scale, scale[:, :1].expand_as(scale))
        assert (scale.std(0) > 0).all()
        print("friction scale", scale[:, 0].tolist())
        env.sim.forward()
        term = cfg.terminations["object_fell"]
        assert term.func(env, **term.params).tolist() == [True] * 4
        env.reset()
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
                task="shape_sorter",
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
            expected = load_policy(env, checkpoint, task_name="shape_sorter")(obs)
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
def test_history_and_integration():
    cfg = make_train_env_cfg("shape_sorter", 2, play=True, episode_seeds=[47, 53])
    assert (cfg.sim.nconmax, cfg.sim.njmax) == (512, 2048)
    assert "object_fell" not in cfg.terminations
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        ncon, nefc = qpos0(env)
        assert ncon < cfg.sim.nconmax and nefc < cfg.sim.njmax
        reset_episodes(env, [47, 53])
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        assert (mdp.frame_dim, mdp.obs_dim, mdp.max_steps) == (105, 525, 1600)
        ids = torch.arange(2)
        history = env.obs_buf["actor"].clone()
        before, _ = adapter.read()
        errors, plant_errors = [], []
        for i in range(6):
            turn = rotation_z(torch.tensor([2.9, -3.0]) + 0.8 * i)
            tilt = rotation_from_vector(torch.tensor([[0.22, -0.1, 0], [0.0, 0.1, 0.0]]))
            for j, rotation in enumerate(
                (turn @ tilt, tilt @ turn.mT, tilt.mT @ turn, turn.mT @ tilt.mT)
            ):
                y = 0.14 * (j - 1.5)
                p = torch.tensor([[0.48, y, 0.22], [0.52, y, 0.20]])
                write_state(env, task.SHAPES[j], ids, p, quat_from_matrix(rotation))
            env.sim.forward()
            a = (ids[:, None] + torch.arange(7) + i).float().sin()
            obs, _, terminated, truncated, _ = env.step(a)
            assert not (terminated | truncated).any()
            s, c = adapter.read()
            poses = mdp._poses(s, c)
            torch.testing.assert_close(
                geo.holes(*poses[2:]), task._holes(env)[0], atol=1e-7, rtol=0
            )
            delta = mdp.targets(before, s)
            rebuilt = mdp.integrate(before, delta, a, c)
            end = mdp.state.slices["setpoint_position"].start
            plant_errors.append((rebuilt[:, :end] - s[:, :end]).abs().max())
            before = s
            history = mdp.advance_obs(history, s, a, c)
            errors.append((history - obs["actor"]).abs().max())
            assert torch.equal(mdp.critic_features(s, c, obs["actor"]), obs["critic"])
        print("plant, history, critic", max(plant_errors).item(), max(errors).item(), 0)
        assert max(plant_errors) < 1e-6 and max(errors) < 1e-5


@pytest.fixture(scope="module")
def mdp():
    return ShapeSorterMDP(
        GripperKinematics(robot_spec().compile(), prefix=""),
        Fields(ShapeSorterCapture.context_widths),
    )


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
    base = h(c, "fixture_position")
    base[:] = tcp + s.new_tensor((0.18, 0, -0.12))
    basis = torch.eye(3, dtype=s.dtype).expand(n, 3, 3)
    h(c, "fixture_rotation").copy_(matrix_to_six(basis))
    holes = geo.holes(base, basis)
    for j, obj in enumerate(BLOCKS):
        g(s, obj + "_position").copy_(holes[:, j])
        g(s, obj + "_rotation").copy_(matrix_to_six(basis))
    return s, c, tcp


def test_symmetries(mdp):
    s, c, _ = scene(mdp, 3)
    p, r, base, basis = mdp._poses(s, c)
    yaw = s.new_tensor((0.73, torch.pi / 2, 2 * torch.pi / 3, torch.pi / 2))
    r[0] = rotation_z(yaw)
    r[1] = rotation_z(yaw * 0.5)
    _, _, miss = geo.errors(p, r, base, basis)
    torch.testing.assert_close(miss[0], torch.zeros_like(yaw))
    assert miss[1, 0] == 0 and (miss[1, 1:].abs() > 0.7).all()
    r[1] = rotation_z(s.new_tensor((1.2, torch.pi / 2, torch.pi, torch.pi / 2)))
    _, targets = geo.grasps(p, r, IiwaKinematics.tcp_pose(mdp.state.get(s, "arm_q"))[1])
    torch.testing.assert_close(targets[1], targets[2])
    assert not torch.allclose(targets[0, 2], targets[2, 2])


def test_diagonal_circle_release(mdp):
    s, c, tcp = scene(mdp, 2)
    g = mdp.state.get
    g(s, "object_position")[:] = tcp - s.new_tensor((0, 0, 0.022))
    g(s, "object_rotation")[:] = matrix_to_six(rotation_z(s.new_tensor([torch.pi / 4])))
    g(s, "gripper_q")[:] = s.new_tensor([0.35, 0.39])[:, None] * s.new_tensor((1, 0, 1, -1) * 2)
    gap = clearance(mdp._hand(s), *mdp._poses(s, c)[:2])
    assert (gap[:, 0] > 0).tolist() == [True, False]


@pytest.mark.parametrize("i", range(4), ids=task.SHAPES)
def test_transport_gradients(mdp, i):
    # Keep a real FK pinch while varying only its alignment with the hole.
    # Even above the safe approach height, increasing yaw must never pay.
    s, c, tcp = scene(mdp, 8)
    g, h = mdp.state.get, mdp.context.get
    driver = 0.46 if task.SHAPES[i] == "triangle" else 0.41
    g(s, "gripper_q")[:] = driver * s.new_tensor((1, 0, 1, -1) * 2)
    xy = task.PARTS[task.SHAPES[i]]["grasp_xy"]
    p = g(s, BLOCKS[i] + "_position")
    p.copy_(tcp - s.new_tensor((*xy, task.HALF_HEIGHT - task.GRASP_BELOW_TOP)))
    yaw = s.new_tensor([0, 0, 0, 0, 0.2, -0.2, 0.5, -0.5]).requires_grad_()
    tilt = s.new_tensor([0, 0, 0.21, -0.21, 0, 0, 0, 0]).requires_grad_()
    basis = rotation_z(-yaw) @ rotation_from_vector(torch.stack((-tilt, 0 * tilt, 0 * tilt), 1))
    delta = s.new_zeros(len(s), 3)
    delta[:, 2] = 0.030
    delta[1, 0] = 0.020
    delta[6:, 2] = 0.085
    centre = s.new_tensor((*task.HOLES[task.SHAPES[i]]["centre"], geo.SEAT))
    h(c, "fixture_rotation").copy_(matrix_to_six(basis))
    h(c, "fixture_position").copy_(
        p - (basis @ (delta.requires_grad_() + centre)[..., None]).squeeze(-1)
    )
    a = s.new_zeros(len(s), 7)
    a[:, 6] = -1
    g(s, "previous_action").copy_(a)
    reward = mdp.reward(s, a, s, c)[0]
    dp, dt, dy = torch.autograd.grad(reward.sum(), (delta, tilt, yaw))
    assert dp[0, 2] < 0 and (dp[1:4, 2] > 0).all()
    assert dp[1, 0] < 0 and dt[2] < 0 < dt[3]
    if i == 0:
        assert (dp[4:, 2] < 0).all() and dy.abs().max() < 1e-10
    else:
        assert (dp[4:6, 2] > 0).all() and (dy[4:] * yaw[4:] < 0).all()


def test_waypoint_counts_remaining_descent():
    # A moving waypoint used to reward drifting off-centre even though its
    # detached backward pass pointed in the right direction.
    z = torch.tensor([0.008, 0.012, 0.020, 0.030, 0.045, 0.075, 0.085])
    x = torch.linspace(0, 0.030, 301)
    height, lateral = torch.meshgrid(z, x, indexing="ij")
    offset = torch.stack((lateral, 0 * lateral, height), -1).requires_grad_()
    travel, alignment = geo.guidance(offset, 0 * height, 0 * height)
    progress = 0.06 * distance_reward(travel) + 0.035 * alignment
    grad = torch.autograd.grad(progress.sum(), offset)[0]
    assert (progress.diff(dim=1) < 0).all()
    assert (grad[:, 1:, 0] < 0).all()
    assert (grad[:, x < task.CLEARANCE, 2] < 0).all()


@pytest.mark.parametrize("i", range(4), ids=task.SHAPES)
def test_close_through_first_contact_and_release_in_place(mdp, i):
    s, c, tcp = scene(mdp, 1)
    g, h = mdp.state.get, mdp.context.get
    xy = task.PARTS[task.SHAPES[i]]["grasp_xy"]
    p = g(s, BLOCKS[i] + "_position")
    centre = p.clone()
    p.copy_(tcp - s.new_tensor((*xy, task.HALF_HEIGHT - task.GRASP_BELOW_TOP)))
    loaded = s.clone()
    driver = 0.46 if task.SHAPES[i] == "triangle" else 0.41
    g(loaded, "gripper_q")[:] = driver * s.new_tensor((1, 0, 1, -1) * 2)
    opened = s.new_zeros(1, 7)
    opened[:, 6] = 0.5
    g(s, "previous_action")[:] = opened
    for post in (s, loaded):
        a = opened.clone().requires_grad_()
        reward = mdp.reward(s, a, post, c)[0]
        assert mdp.reward(s, -opened, post, c)[0] > reward
        assert torch.autograd.grad(reward.sum(), a)[0][0, 6] < 0

    # Move the fixture and its other three blocks under the loaded gripper.
    h(c, "fixture_position").add_(p - centre)
    for j, obj in enumerate(BLOCKS):
        if j != i:
            g(loaded, obj + "_position").add_(p - centre)
    lift = opened.clone()
    lift[:, 2] = 1.5
    still = mdp._task_reward(loaded, opened, loaded, c)
    moving = mdp._task_reward(loaded, lift.requires_grad_(), loaded, c)
    assert still > moving and still > mdp._task_reward(loaded, -opened, loaded, c)
    assert torch.autograd.grad(moving.sum(), lift)[0][0, 2] < 0
    assert not mdp._candidate(loaded, c).any()

    # Keep the grip unchanged. Move the plate down to the low hover, then
    # sideways or further down. Only a centred low release should pay.
    h(c, "fixture_position")[:, 2] -= task.BASE_TOP - task.HOLE_FLOOR + 0.002
    # A saturated wrong command must still receive a gradient. Stop pushing
    # once the gripper is already commanded open beyond the margin.
    for raw in (-1.5, 1.5):
        a = opened.clone()
        a[:, 6] = raw
        reward = mdp._task_reward(loaded, a.requires_grad_(), loaded, c)
        grad = torch.autograd.grad(reward.sum(), a)[0][0, 6]
        assert (grad > 0) if raw < 0 else (grad == 0)
    for dx, dz, safe in ((0, 0, True), (0.004, 0, False), (0, -0.004, False)):
        fixture = c.clone()
        h(fixture, "fixture_position").add_(s.new_tensor((dx, 0, dz)))
        release = mdp._task_reward(loaded, opened, loaded, fixture)
        keep = mdp._task_reward(loaded, -opened, loaded, fixture)
        assert (release > keep) if safe else (release < keep)
        assert not mdp._candidate(loaded, fixture).any()


def test_aperture_requires_angular_alignment():
    offset = torch.tensor([[0.0, 0.0, 0.030]]).expand(3, -1)
    tilt = torch.tensor([0.0, 0.2, 0.0])
    yaw = torch.tensor([0.0, 0.0, -0.2])
    assert geo.in_aperture(offset, tilt, yaw).tolist() == [True, False, False]


def test_pick_uses_central_wrist_branch(mdp):
    s, c, tcp = scene(mdp, 4)
    _, wrist = IiwaKinematics.tcp_pose(mdp.state.get(s, "arm_q"))
    wrist = rotation_z(s.new_full((4,), 2.8)) @ wrist
    _, r, _, _ = mdp._poses(s, c)
    move, turn, lift = geo.approach(tcp, wrist, tcp, r[:, 0], torch.arange(4))
    assert (turn[:, 2] < -2.7).all() and (lift > 0.09).all()
    torch.testing.assert_close(move[:, 2], lift)


@pytest.mark.parametrize("i", range(4), ids=task.SHAPES)
def test_guide_closes_lifts_and_centres_before_release(mdp, i):
    s, c, tcp = scene(mdp, 3)
    g = mdp.state.get
    xy = task.PARTS[task.SHAPES[i]]["grasp_xy"]
    p = g(s, BLOCKS[i] + "_position")
    p.copy_(tcp - s.new_tensor((*xy, task.HALF_HEIGHT - task.GRASP_BELOW_TOP)))
    # Same grasp geometry. Open, loaded over the table, loaded 5 mm
    # right of the aperture and one carry height above the sorter.
    base = mdp.context.get(c, "fixture_position")
    base[:2, 2] = p[:2, 2] - task.HALF_HEIGHT
    base[2] = p[2] - s.new_tensor((*task.HOLES[task.SHAPES[i]]["centre"], geo.SEAT))
    base[2, 0] -= 0.005
    base[2, 2] -= task.BASE_TOP - task.HOLE_FLOOR + task.CARRY
    driver = 0.46 if task.SHAPES[i] == "triangle" else 0.41
    g(s, "gripper_q")[1:] = driver * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target")[1:] = mdp.cfg.gripper_closed
    action = s.new_zeros(3, 7)
    action[0, 2] = 0.5
    action[0, 6] = 1.5
    score = mdp._task_reward(s, action.requires_grad_(), s, c)
    grad = torch.autograd.grad(score.sum(), action)[0]
    assert (grad[:, 6] < 0).all()
    assert grad[0, 2] < 0 < grad[1, 2]
    assert grad[2, 0] < 0 and grad[2, 2] < 0
    # Newly touching pads do not yet have the preload for a lift.
    g(s, "gripper_target")[1] = 0.56
    assert not mdp._waypoint(s, c)[0][1].any()


def test_predicted_closure_cannot_pass_through_a_centred_block(mdp):
    s, c, tcp = scene(mdp, 3)
    g = mdp.state.get
    g(s, "object_position")[:2] = tcp[:2] - s.new_tensor((0, 0, 0.022))
    hinges = s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_q")[:] = 0.39 * hinges
    g(s, "gripper_target")[:] = 0.50
    delta = s.new_zeros(len(s), mdp.delta_dim)
    mdp.delta.get(delta, "gripper_q")[:] = 0.08 * hinges
    a = s.new_zeros(len(s), 7)
    a[:, 6] = s.new_tensor((-1, 1, -1))
    post = mdp.integrate(s, delta, a, c)
    width = mdp.gripper.opening(mdp._hand(post))
    assert mdp.held_band[0][0] < width[0] < mdp.held_band[0][1]
    # Keep unconstrained dynamics on opening or a missed approach.
    torch.testing.assert_close(g(post, "gripper_q")[1:], (0.47 * hinges).expand(2, -1))
    assert g(post, "gripper_target")[0] > g(s, "gripper_target")[0]


def test_loaded_pinch_corrects_local_slip_only(mdp):
    s, c, tcp = scene(mdp, 4)
    g = mdp.state.get
    g(s, "object_position").copy_(tcp - s.new_tensor((0, 0, 0.022)))
    g(s, "gripper_q")[:] = s.new_tensor((0.40915, 0.00051, 0.40663, -0.40288) * 2)
    g(s, "gripper_target")[:3] = mdp.cfg.gripper_closed
    a = s.new_zeros(4, 7)
    a[:, 6] = -1
    delta = s.new_zeros(4, mdp.delta_dim)
    # One lost pad, an intact pinch sliding along both pads, a large
    # displacement and a hand with no tendon preload.
    mdp.delta.get(delta, "object_position")[:, 1] = s.new_tensor([0.002, 0, 0.03, 0.002])
    mdp.delta.get(delta, "object_position")[1, 0] = 0.001
    mdp.delta.get(delta, "gripper_q")[2] = -0.02
    post = mdp.integrate(s, delta, a, c)
    expected = g(s, "object_position") + mdp.delta.get(delta, "object_position")
    torch.testing.assert_close(g(post, "object_position")[1:], expected[1:])
    torch.testing.assert_close(g(post, "gripper_q")[2], g(s, "gripper_q")[2] - 0.02)
    assert abs(g(post, "object_position")[0, 1] - tcp[0, 1]) < 0.0002
    (_, wrist), hand = mdp._tcp_and_hand(post)
    p, r, *_ = mdp._poses(post, c)
    held, _, _ = mdp._pinches(hand, p, r, geo.grasps(p, r, wrist)[0])
    assert held[:, 0].tolist() == [1, 1, 0, 0]


def test_aligned_descent_and_stationary_release(mdp):
    s, c, tcp = scene(mdp, 6)
    g = mdp.state.get
    block = g(s, "square_position")
    shift = tcp - s.new_tensor((0, 0, 0.022)) - block
    mdp.context.get(c, "fixture_position").add_(shift)
    block.add_(shift)
    mdp.context.get(c, "fixture_position")[:, 2] -= 0.015
    g(s, "gripper_q")[:] = 0.41 * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target")[:] = mdp.cfg.gripper_closed
    assert mdp._waypoint(s, c)[5].all()
    a = s.new_zeros(len(s), 7)
    a[:4, 6], a[4:, 6] = -1, 1
    a[:, 2] = s.new_tensor([-0.04, 0, 0.04, -0.04, 0, -0.04])
    a[3, 0] = 0.04
    score = mdp._task_reward(s, a.requires_grad_(), s, c)
    grad = torch.autograd.grad(score.sum(), a)[0]
    assert score[0] > score[1] > score[2] and score[0] > score[3]
    assert score[4] > score[5]
    assert grad[0, 2] < 0 and grad[3, 0] < 0 and grad[5, 2] > 0


def seated_pinch(mdp, n):
    s, c, tcp = scene(mdp, n)
    g = mdp.state.get
    shift = tcp - s.new_tensor((0, 0, 0.022)) - g(s, "square_position")
    mdp.context.get(c, "fixture_position").add_(shift)
    for obj in BLOCKS:
        g(s, obj + "_position").add_(shift)
    g(s, "gripper_q")[:] = 0.41 * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target")[:] = mdp.cfg.gripper_closed
    return s, c


def test_shared_gripper_gradient_across_insertion_and_transport(mdp):
    # One seated release, four aligned lowerings, sixteen transports or
    # preloads and four acquisitions, as in the 29-category bank. Omit
    # the five empty-hand approaches that would also favour opening.
    s, c = seated_pinch(mdp, 25)
    g = mdp.state.get
    base = mdp.context.get(c, "fixture_position")
    base[1:5, 2] -= 0.015
    base[5:, 0] -= 0.10
    g(s, "gripper_q")[21:] = 0
    g(s, "gripper_target")[21:] = 0
    _, _, acquire, carry, release, drop, *_ = mdp._waypoint(s, c)
    assert release[0] and drop[1:5].all() and acquire[21:].all()
    assert carry[5:21].all() and not drop[5:].any()

    bias = s.new_zeros((), requires_grad=True)
    a = torch.cat((s.new_zeros(len(s), 6), bias.expand(len(s), 1)), 1)
    reward = mdp._task_reward(s, a, s, c)
    slope, shared = torch.autograd.grad(reward.sum(), (a, bias))
    assert (slope[:5, 6] > 0).all() and (slope[5:, 6] < 0).all()
    assert shared > 0


def test_keep_open_through_unloading_and_retreat(mdp):
    s, c = seated_pinch(mdp, 3)
    g = mdp.state.get
    g(s, "gripper_q")[1:] = 0
    g(s, "gripper_target")[1:] = 0
    g(s, "triangle_position")[2, 0] += 0.2
    a = s.new_zeros(3, 7)
    a[:, 2] = 0.01
    a[:, 6] = -0.05
    reward = mdp._task_reward(s, a.requires_grad_(), s, c)
    slope = torch.autograd.grad(reward.sum(), a)[0]
    assert (slope[:, 6] > 0).all()
    assert slope[0, 2] < 0 and (slope[1:, 2] > 0).all()
    # Keep a wider opening margin after contact breaks, even with no
    # remaining pick, until the fingers clear the seated piece.
    a = a.detach()
    a[:, 6] = 0.15
    reward = mdp._task_reward(s, a.requires_grad_(), s, c)
    slope = torch.autograd.grad(reward.sum(), a)[0][:, 6]
    assert (slope[1:] > slope[0]).all()


def test_release_beats_a_full_horizon_of_nonterminal_credit(mdp):
    s, c = seated_pinch(mdp, 5)
    g = mdp.state.get
    a = s.new_zeros(len(s), 7)
    a[:, 6] = -1
    a[1, 0], a[2, 2], a[3, 2], a[4, 6] = 0.1, 1, -0.1, 1
    # Holding, shaking, pulling and pressing with the hand still loaded.
    r, done = mdp.reward(s, a.requires_grad_(), s, c)
    grad = torch.autograd.grad(r.sum(), a)[0]
    assert not done.any() and r[4] > r[0] > r[1:4].max()
    assert grad[0, 6] > 0 and grad[1, 0] < 0 and grad[2, 2] < 0 and grad[3, 2] > 0

    cfg = SuperMimicConfig()
    discount = cfg.gamma ** torch.arange(cfg.horizon, dtype=s.dtype)
    # Four seats + release, bounded guidance and the low opening bonus.
    # With an unfinished block, reach plus carry cannot replace a full seat.
    assert 0.08 + 0.5 * (0.06 + 0.035) < 0.27 + 0.01
    ceiling = POLICY_DT * (4 * (0.27 + 0.01) + 0.10 + 0.01)
    assert r.max() <= ceiling
    stay = ceiling * discount.sum() + cfg.gamma**cfg.horizon * mdp.bootstrap_limit
    assert stay < 5.61 and ceiling / (1 - cfg.gamma) < 7.4 < 10 * discount[-1]
    opened = s[-1:].clone()
    g(opened, "gripper_q").zero_()
    g(opened, "gripper_target").zero_()
    g(opened, "success_count").fill_(mdp.required_steps - 1)
    event, done = mdp.reward(opened, a[-1:], opened, c[-1:])
    assert done.item() and discount[-1] * event > stay + 3


def test_descent_tracks_the_servo_speed_and_corrects_offset(mdp):
    s, c = seated_pinch(mdp, 5)
    fixture = mdp.context.get(c, "fixture_position")
    fixture[:, 2] -= 0.015
    fixture[3, 0] += 0.001
    fixture[4, 1] -= 0.001
    assert mdp._waypoint(s, c)[5].all()
    a = s.new_zeros(len(s), 7)
    a[:, 6] = -1
    a[:, 2] = -task.DESCENT * POLICY_DT / mdp.cfg.position_scale
    a[0, 2] *= 0.5
    a[2, 2] *= 1.5
    r = mdp._task_reward(s, a.requires_grad_(), s, c)
    grad = torch.autograd.grad(r.sum(), a)[0]
    assert r[1] > r[0] and r[1] > r[2]
    assert grad[0, 2] < 0 < grad[2, 2]
    assert grad[3, 0] > 0 and grad[4, 1] < 0


def test_supported_drift_preserves_impacts_and_liftoff(mdp):
    s, c, _ = scene(mdp, 6)
    g = mdp.state.get
    g(s, "success_count").fill_(mdp.required_steps - 1)
    g(s, "object_velocity")[1, 2] = -0.008
    g(s, "object_velocity")[2, 5] = 0.4
    g(s, "object_position")[3, 2] += 0.001
    delta = s.new_zeros(len(s), mdp.delta_dim)
    d = mdp.delta.get
    d(delta, "object_position")[0, 2] = 0.0003
    d(delta, "object_position")[1:3, 2] = -0.0003
    d(delta, "object_velocity")[1, 2] = 0.019
    d(delta, "object_rotation")[2, 2] = 0.03
    d(delta, "object_position")[4, 0] = 0.01
    d(delta, "object_position")[5, 2] = 0.004
    d(delta, "object_velocity")[5, 2] = 0.08
    a = s.new_zeros(len(s), 7)
    post = mdp.integrate(s, delta, a, c)
    assert g(post, "success_count").flatten().tolist() == [10, 0, 0, 0, 0, 0]
    torch.testing.assert_close(g(post, "object_position")[0], g(s, "object_position")[0])


def test_reclosing_interrupts_the_release_streak(mdp):
    # A stale predicted opening cannot outlast a renewed closing stroke.
    g = mdp.state.get
    s, c = seated_pinch(mdp, 2)
    g(s, "gripper_q").mul_(0.36 / 0.41)
    g(s, "gripper_target").fill_(0.48)
    g(s, "success_count").fill_(mdp.required_steps - 1)
    a = s.new_zeros(2, 7)
    a[:, 6] = s.new_tensor([-1, 1])
    post = mdp.integrate(s, s.new_zeros(2, mdp.delta_dim), a, c)
    assert g(post, "success_count").flatten().tolist() == [0, 10]


def test_rise_before_switching_pieces_without_reversing_approach(mdp):
    s, c = seated_pinch(mdp, 3)
    g = mdp.state.get
    g(s, "gripper_q").zero_()
    g(s, "gripper_target").zero_()
    mdp.context.get(c, "fixture_position")[:, 2] -= 0.08
    for obj in BLOCKS:
        g(s, obj + "_position")[:, 2] -= 0.08
    # First row has finished all four. The other two have another pick.
    g(s, "triangle_position")[1:, 0] += 0.20
    g(s, "setpoint_velocity")[:, 2] = s.new_tensor([0.1, 0.1, -0.05])
    move = mdp._waypoint(s, c)[0]
    assert (move[:2, 2] > 0).all() and not move[:2, :2].any()
    assert move[2, :2].norm() > 0
    a = s.new_zeros(3, 7)
    a[:, 6] = 1
    r = mdp._task_reward(s, a.requires_grad_(), s, c)
    grad = torch.autograd.grad(r.sum(), a)[0]
    assert (grad[:2, 2] > 0).all() and grad[2, :2] @ move[2, :2] > 0


def test_action_history_averages_only_direct_feedback(mdp):
    s, c, _ = scene(mdp, 1)
    g = mdp.state.get
    g(s, "previous_action")[:] = torch.arange(7)
    frame = mdp.observe(s.requires_grad_(), c)
    assert torch.equal(frame[:, :7], g(s, "previous_action"))
    grad = torch.autograd.grad(frame[:, :14].sum(), s)[0]
    torch.testing.assert_close(g(grad, "previous_action"), s.new_full((1, 7), 0.2))
    torch.testing.assert_close(g(grad, "arm_q"), s.new_ones(1, 7))


def test_home_value_includes_workspace_cost_and_increases_per_block(mdp):
    # Hold the open hand at home. Vary only the subset of seated blocks.
    # The first pick can be far enough for the old reach score to saturate.
    s, c, tcp = scene(mdp, 16)
    masks = torch.arange(16)
    for i, name in enumerate(BLOCKS):
        free = (masks & (1 << i)) == 0
        start = tcp + s.new_tensor((0.36, (i - 1.5) * 0.09, -0.09))
        mdp.state.get(s, name + "_position")[free] = start[free]
    reward, done = mdp.reward(s, s.new_zeros(16, 7), s, c)
    value = reward / (1 - SuperMimicConfig().gamma)
    assert not done.any() and 0 < value[0] < value[-1] < 10
    for i in range(4):
        free = masks[(masks & (1 << i)) == 0]
        assert (value[free | (1 << i)] > value[free]).all()


@pytest.mark.parametrize("obj", BLOCKS)
def test_candidate_rejects_hover_floor_penetration_and_slow_motion(mdp, obj):
    s, c, _ = scene(mdp, 6)
    g = mdp.state.get
    p = g(s, obj + "_position")
    p[1, 2] += 0.0001
    p[2, 2] -= 0.0011
    p[3, 0] += 0.0051
    g(s, obj + "_velocity")[4, 0] = 0.011
    g(s, obj + "_velocity")[5, 5] = 0.11
    assert mdp._candidate(s, c).tolist() == [1, 0, 0, 0, 0, 0]


def test_seating_beats_hover_even_if_neighbours_move(mdp):
    s, c, tcp = scene(mdp, 1)
    g = mdp.state.get
    delta = tcp - s.new_tensor((0, 0, 0.022)) - g(s, "square_position")
    mdp.context.get(c, "fixture_position").add_(delta)
    for obj in BLOCKS:
        g(s, obj + "_position").add_(delta)
    g(s, "gripper_q")[:] = 0.41 * s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_target")[:] = mdp.cfg.gripper_closed
    a = s.new_zeros(1, 7)
    a[:, 6] = 1
    hover = s.clone()
    g(hover, "square_position")[:, 2] += task.DEPTH_TOL + 0.0001
    assert mdp._waypoint(hover, c)[5].all()  # aligned low release
    assert mdp._waypoint(s, c)[4].all()  # still held on the seat
    for obj in BLOCKS:
        if obj != "square":
            g(s, obj + "_velocity")[:, 0] = 0.011
    assert mdp._task_reward(s, -a, s, c) > mdp._task_reward(hover, a, hover, c)
    assert not mdp._candidate(s, c).any()


def test_tilted_support_requires_contact_at_the_low_edge(mdp):
    s, c, _ = scene(mdp, 2)
    g = mdp.state.get
    angle = s.new_tensor(0.08)
    turn = s.new_zeros(2, 3)
    turn[:, 0] = angle
    g(s, "square_rotation").copy_(matrix_to_six(rotation_from_vector(turn)))
    # A tilted square can touch the floor while its centre is well above
    # the nominal seat. Raise the second by another 0.1 mm to lose contact.
    height = task.HALF_HEIGHT * (angle.cos() - 1) + 0.0225 * angle.sin()
    g(s, "square_position")[:, 2] += height + s.new_tensor((0, 0.0001))
    assert mdp._candidate(s, c).tolist() == [1, 0]


def test_bilateral_pinch_can_slip_off_the_nominal_midline(mdp):
    s, c, tcp = scene(mdp, 2)
    g = mdp.state.get
    g(s, "square_position").copy_(tcp - s.new_tensor((0.010, 0, 0.022)))
    g(s, "gripper_q")[:] = s.new_tensor([0.41, 0.39])[:, None] * s.new_tensor((1, 0, 1, -1) * 2)
    (_, wrist), hand = mdp._tcp_and_hand(s)
    p, r, *_ = mdp._poses(s, c)
    points, _ = geo.grasps(p, r, wrist)
    held, between, _ = mdp._pinches(hand, p, r, points)
    assert not between[:, 1].any() and held[:, 1].tolist() == [1, 0]


def test_triangle_edge_pinch_is_narrower_than_centred_grasp(mdp):
    s, c, tcp = scene(mdp, 2)
    g = mdp.state.get
    # Measured edge grasp in the home wrist frame, then pull one pad clear.
    p = g(s, "triangle_position")
    p.copy_(tcp + s.new_tensor((0.009022, 0.000035, -0.035584)))
    p[1, 1] += 0.003
    rot = rotation_from_vector(s.new_tensor([[-0.151223, 0.624271, -0.460743]]))
    g(s, "triangle_rotation").copy_(matrix_to_six(rot))
    g(s, "gripper_q")[:] = s.new_tensor((0.61096, 0.00066, 0.60793, -0.5995) * 2)
    (_, wrist), hand = mdp._tcp_and_hand(s)
    p, r, *_ = mdp._poses(s, c)
    held, _, width = mdp._pinches(hand, p, r, geo.grasps(p, r, wrist)[0])
    assert (width < mdp.held_band[2][0]).all()
    assert held[:, 2].tolist() == [1, 0]


def test_grazing_corners_do_not_make_a_pinch(mdp):
    # Replay a tilted square with one touching pad and a cylinder just
    # outside both pad corners, transformed to the home wrist frame.
    s, c, tcp = scene(mdp, 2)
    g = mdp.state.get
    g(s, "square_position")[0] = tcp[0] + s.new_tensor((0.003849, 0.000328, -0.040616))
    g(s, "object_position")[1] = tcp[1] + s.new_tensor((0.029067, -0.000094, -0.029939))
    turn = s.new_tensor([[0.072678, 0.021693, -1.642503], [0.078647, 0.043195, 2.394269]])
    square, circle = matrix_to_six(rotation_from_vector(turn))
    g(s, "square_rotation")[0] = square
    g(s, "object_rotation")[1] = circle
    g(s, "gripper_q")[0] = s.new_tensor(
        (0.35849, -0.22732, 0.16987, 0.15434, 0.35852, 0.00010, 0.35775, -0.34371)
    )
    g(s, "gripper_q")[1] = s.new_tensor((0.56146, 0.00009, 0.56096, -0.53887) * 2)
    (_, wrist), hand = mdp._tcp_and_hand(s)
    p, r, *_ = mdp._poses(s, c)
    held, _, _ = mdp._pinches(hand, p, r, geo.grasps(p, r, wrist)[0])
    assert not held.any()


def test_lifted_grip_drift_keeps_partial_guidance(mdp):
    s, c, tcp = scene(mdp, 4)
    g = mdp.state.get
    p = g(s, "object_position")
    p.copy_(tcp - s.new_tensor((0, 0.005, 0.022)))
    p[1, 1] -= 0.030  # away from the hand
    h = mdp.context.get(c, "fixture_position")
    h[2, 2] = p[2, 2] - task.HALF_HEIGHT  # on the table
    g(s, "gripper_q")[:3] = 0.41 * s.new_tensor((1, 0, 1, -1) * 2)
    poses = mdp._poses(s, c)
    _, wrist = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    points, _ = geo.grasps(*poses[:2], wrist)
    held, _, opening = mdp._pinches(mdp._hand(s), *poses[:2], points)
    assert not held[:, 0].any()
    grip = mdp._transport_grip(held, opening, (tcp[:, None] - points).norm(dim=-1), poses)
    assert 0 < grip[0, 0] < 1 and not grip[1:, 0].any()
    assert not mdp._candidate(s, c).any()


def test_active_pinches_and_gradients(mdp):
    s, c, tcp = scene(mdp, 7)
    g = mdp.state.get
    seated = g(s, "object_position")[6].clone()
    for j, obj in enumerate(BLOCKS):
        g(s, obj + "_position")[:] = tcp + s.new_tensor((0.18 - j * 0.04, 0, -0.12))
        xy = task.PARTS[task.SHAPES[j]]["grasp_xy"]
        point = s.new_tensor((*xy, task.HALF_HEIGHT - task.GRASP_BELOW_TOP))
        g(s, obj + "_position")[j] = tcp[j] - point
    # A different, ungrasped shape is closer in xy than the triangle.
    g(s, "object_position")[2, :2] = tcp[2, :2]
    g(s, "object_position")[4] = g(s, "object_position")[0]
    g(s, "object_position")[6] = seated
    g(s, "object_velocity")[6, 0] = 0.005
    g(s, "square_position")[5, 0] -= 0.12
    g(s, "gripper_q")[:] = s.new_tensor([0.41, 0.41, 0.46, 0.41, 0.8, 0.8, 0.8])[
        :, None
    ] * s.new_tensor((1, 0, 1, -1) * 2)
    poses = mdp._poses(s, c)
    points, _ = geo.grasps(*poses[:2], IiwaKinematics.tcp_pose(g(s, "arm_q"))[1])
    held, between, opening = mdp._pinches(mdp._hand(s), *poses[:2], points)
    assert torch.equal(held[:4], torch.eye(4)) and not held[4:].any()
    assert between[4, 0] and opening[4, 0] < 0.002
    active = geo.active(poses[0], tcp, held, geo.seated(*geo.errors(*poses)))
    assert active.int().argmax(1).tolist() == [0, 1, 2, 3, 0, 1, 3]
    a = s.new_zeros(len(s), 7)
    a[:, 6] = s.new_tensor([1.5, 1.5, 1.5, 1.5, -1, -1.5, -1.5])
    post = s.clone().requires_grad_()
    score = mdp._task_reward(s, a.requires_grad_(), post, c)
    slope, grad = torch.autograd.grad(score.sum(), (a, post))
    torch.testing.assert_close(slope[:, 6], s.new_tensor([-0.0125] * 4 + [0, 0.005, 0.005]))
    assert grad.isfinite().all() and (g(grad, "arm_q")[5:].norm(dim=-1) > 0).all()
    assert g(grad, "cross_position")[6, 0] < 0
    for name in ("position", "rotation", "velocity"):
        assert not mdp._blocks(grad, name)[~active].any()


def test_candidate_limits_and_streak(mdp):
    s, c, _ = scene(mdp, 14)
    g = mdp.state.get
    for i, obj in enumerate(BLOCKS):
        g(s, obj + "_velocity")[i + 1, 0] = 0.031
        g(s, obj + "_velocity")[i + 5, 5] = 0.51
    p = g(s, "triangle_position")
    p[9, 2] += 0.002  # unsupported, still inside the relaxed seat
    p[10, 2] += task.BASE_TOP - task.HOLE_FLOOR
    p[11, 0] += 0.008
    g(s, "triangle_rotation")[12] = matrix_to_six(rotation_z(s.new_tensor([torch.pi / 2])))[0]
    p[13, 0] += 0.006
    p[13, 2] -= 0.006
    valid = s.new_zeros(len(s))
    valid[0] = 1  # Row 13 is both outside the native aperture and through the floor.
    margins = mdp.candidate_margins(s, c)
    passed = torch.stack(
        [v > 0 if k in mdp.strict_margins else v >= 0 for k, v in margins.items()]
    )
    assert torch.equal(passed.all(0), valid.bool())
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


def check_expert_staircase(mdp, rows, trace):
    # Freeze each expert snapshot, including measured velocities, spring and
    # guard costs. Repeating the same command removes just the rate cost.
    states, contexts, wins, _ = trace
    step = {name: row["step"][row["seed"].argsort()] - 1 for name, row in rows.items()}
    frames = torch.stack(
        (
            step["carry_0"],
            step["insert_0"],
            step["insert_0"],
            step["after_first"],
            step["carry_1"],
            step["after_second"],
            step["carry_2"],
            step["after_third"],
            step["carry_3"],
            step["inserted_3"],
            step["inserted_3"],
            wins.int().argmax(0),
        )
    )
    index = frames, torch.arange(wins.shape[1])
    s, c = states[index].flatten(0, 1), contexts[index].flatten(0, 1)
    g = mdp.state.get
    a = s.new_zeros(len(s), 7)
    a[:, 6] = s.new_tensor([-1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, 1]).repeat_interleave(
        wins.shape[1]
    )
    g(s, "previous_action").copy_(a)
    g(s, "success_count").zero_()
    reward, done = mdp.reward(s, a, s, c)
    reward = reward.view_as(frames)
    values = reward / (1 - SuperMimicConfig().gamma)
    print("expert mean R, V", reward.mean(1).tolist(), values.mean(1).tolist())
    print("minimum increase", reward.diff(dim=0).min().item())
    assert not done.any() and (reward.diff(dim=0) > 0).all(), reward
    assert values.min() > 0 and values.max() < 10
    # Measure one stable pinch per round and seed, independently of pick order.
    pick = [0, 4, 6, 8]
    carry = states[frames[pick], torch.arange(wins.shape[1])].flatten(0, 1)
    touches = trace[3][frames[pick], torch.arange(wins.shape[1])].flatten(0, 1)
    (tcp, wrist), hand = mdp._tcp_and_hand(carry)
    p = mdp._blocks(carry, "position")
    r = six_to_matrix(mdp._blocks(carry, "rotation"))
    points, _ = geo.grasps(p, r, wrist)
    held, between, opening = mdp._pinches(hand, p, r, points)
    assert torch.equal(held.bool(), touches) and between[touches].all()
    local = (r.mT @ (tcp[:, None] - p)[..., None]).squeeze(-1)
    for i, name in enumerate(task.SHAPES):
        mask = touches[:, i]
        width = opening[mask, 0]
        grip = local[mask, i]
        print(name, "mm", (width * 1000).tolist(), (grip.mean(0) * 1000).tolist())
        assert len(width) == 4
        target = (*task.PARTS[name]["grasp_xy"], task.HALF_HEIGHT - task.GRASP_BELOW_TOP)
        assert (grip - grip.new_tensor(target)).norm(dim=-1).max() < 0.005


def check_trace(mdp, trace):
    states, contexts, wins, touches = trace
    streak = wins.unfold(0, 10, 1).all(-1)
    assert streak.any(0).all()
    end = streak.int().argmax(0) + 10
    active = torch.arange(len(wins))[:, None] < end
    s, c = states[active], contexts[active]
    native, contacts = wins[active], touches[active]
    clear = clearance(mdp._hand(s), *mdp._poses(s, c)[:2])
    candidates = mdp._candidate(s, c).bool()
    print(
        "expert steps, positives, misses, extras",
        end.tolist(),
        int(native.sum()),
        int((native & ~candidates).sum()),
        int((~native & candidates).sum()),
    )
    print("contacts, clear FP", contacts.sum(0).tolist(), int((clear[contacts] > 0).sum()))
    assert native.sum() >= 40 and candidates[native].all()
    assert contacts.any(0).all() and (clear[contacts] <= 0).all()
    assert not candidates[contacts.any(1)].any()


@torch.no_grad()
def expert_trace(env, categories):
    env.cfg.auto_reset = False
    adapter = KukaAdapter(env)
    peaks = Peaks(env)
    env.metrics_manager.compute_substep = peaks.observe
    frames = []

    def observe(env):
        # Read the recorder's result without calling the predicate a second time.
        won = adapter.native_candidate.clone()
        touches = torch.stack([robot_touches(env, obj) for obj in task.SHAPES], 1)
        frames.append((*adapter.read(), won, touches))
        return won

    extra = {key: Category(key, "grasped") for key in ("insert_0", "insert_1", "insert_2")}
    rows, outcomes, retry, _ = collect._episode_batch(
        env, replace(task.TASK, success=observe), categories | extra, list(range(4))
    )
    assert not retry and outcomes["success"] == 4, outcomes
    check_peaks(peaks, "expert")
    trace = tuple(torch.stack(values) for values in zip(*frames, strict=True))
    check_trace(adapter.mdp, trace)
    check_expert_staircase(adapter.mdp, rows, trace)
    check_contact_scan(env, rows)
    steps = {key: row["step"][row["seed"].argsort()] for key, row in rows.items()}
    for k in range(4):
        grasp, lift = steps[f"grasped_{k}"], steps[f"lifted_{k}"]
        carry, lower = steps[f"carry_{k}"], steps[f"lowering_{k}"]
        end = steps["inserted_3" if k == 3 else f"insert_{k}"]
        assert torch.equal(grasp, steps[f"pre_grasp_{k}"] + 16)
        assert ((grasp < lift) & (lift < carry)).all()
        assert torch.equal(steps[f"mid_carry_{k}"], (lift + carry) // 2)
        assert torch.equal(lower, carry + 16)
        assert (lower < end).all()
    return {name: rows[name] for name in categories}


@pytest.fixture(scope="module")
@torch.no_grad()
def bank(tmp_path_factory):
    categories = categories_for("shape_sorter")
    assert list(categories) == [
        "approach_0",
        "pre_grasp_0",
        "carry_0",
        "after_first",
        "carry_1",
        "after_second",
        "after_third",
        "carry_3",
        "inserted_3",
        "carry_2",
        *(f"lowering_{k}" for k in range(4)),
        *(f"grasped_{k}" for k in range(4)),
        *(f"pre_grasp_{k}" for k in range(1, 4)),
        *(f"lifted_{k}" for k in range(4)),
        *(f"mid_carry_{k}" for k in range(4)),
    ]
    with closing(make_env(task.TASK, num_envs=4, device="cpu")) as env:
        rows = expert_trace(env, categories)
        for name, row in rows.items():
            assert row["seed"].sort().values.tolist() == list(range(4))
            report = collect.validate_detailed(env, row, name)
            assert report["accepted"].all(), (name, report)
            rows[name] = collect._rows(row, row["seed"].argsort())
        assert len(rows) == 29
        print("116/116 held")
        for k in range(4):
            assert not rows[f"pre_grasp_{k}"]["gripper_goal"].any()
            preload = rows[f"grasped_{k}"]["gripper_target"]
            torch.testing.assert_close(preload, torch.full_like(preload, 0.64))
            for phase in ("grasped", "lifted", "mid_carry", "carry", "lowering"):
                assert (rows[f"{phase}_{k}"]["gripper_goal"] > 0).all()
        meta = dict(
            controller="imp", physics_dt=env.physics_dt, policy_dt=env.step_dt, seeds=list(range(4))
        )
    path = tmp_path_factory.mktemp("sorter") / "bank.pt"
    torch.save(dict(task="shape_sorter", categories=list(categories), states=rows, meta=meta), path)
    return path


@torch.no_grad()
def test_restored_starts(bank):
    rows = torch.load(bank, weights_only=True)["states"]
    categories = torch.arange(1, len(rows) + 1).repeat_interleave(2)
    cfg = make_train_env_cfg(
        "shape_sorter", len(categories), bank, play=True, forced_category=categories,
        episode_seeds=[0, 1] * len(rows),
    )
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        env.reset()
        actual = snapshot(env, torch.arange(len(categories)))
        assert torch.equal(env.extras["reset_category"], categories)
        for key in ("qpos", "gripper_goal", "gripper_target"):
            assert torch.equal(actual[key], torch.cat([row[key][:2] for row in rows.values()]))


@pytest.mark.parametrize("lift", [0.0, 0.05])
@torch.no_grad()
def test_last_release(bank, lift):
    cfg = make_train_env_cfg(
        "shape_sorter", 4, bank, play=True, forced_category=9, episode_seeds=range(4)
    )
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        env.reset()
        assert torch.equal(
            env.sim.data.qpos[:],
            torch.load(bank, weights_only=True)["states"]["inserted_3"]["qpos"],
        )
        action = torch.zeros(4, 7)
        action[:, 6] = 1
        action[:, 2] = lift
        steps = torch.zeros(4, dtype=torch.long)
        history = []
        for step in range(1, 41):
            _, reward, term, trunc, _ = env.step(action)
            won = env.termination_manager.get_term("success")
            history.append(env._kuka_transition.native_candidate.clone())
            assert not ((term | trunc) & ~won).any()
            assert (reward[won] > 9).all()
            steps[(steps == 0) & won] = step
            if steps.all():
                break
        print("opening from inserted_3", lift, steps.tolist())
        streak = torch.stack(history).unfold(0, 10, 1).all(-1)
        assert streak.any(0).all() and torch.equal(streak.int().argmax(0) + 10, steps)


@pytest.mark.parametrize("worlds", [16, 64])
@torch.no_grad()
def test_random_capacity(bank, worlds):
    cfg = make_train_env_cfg("shape_sorter", worlds, bank, seed=17, forced_category=0)
    generator = torch.Generator().manual_seed(42)
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        starts = len(categories_for("shape_sorter")) + 1
        for label, category in (("live", 0), ("mixed", torch.arange(worlds) % starts)):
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
    # Old held-out banks retain the original ten evaluation starts, including home.
    original = torch.load(bank, weights_only=True)
    original["categories"] = original["categories"][:9]
    original["states"] = {k: original["states"][k] for k in original["categories"]}
    legacy_bank = tmp_path / "legacy.pt"
    torch.save(original, legacy_bank)
    report = tmp_path / "eval.json"
    main(
        [
            "eval",
            "policy",
            "--task",
            "shape_sorter",
            "--checkpoint",
            str(checkpoint),
            "--bank",
            str(legacy_bank),
            "--episodes-per-category",
            "1",
            "--clab-seeds",
            "0",
            "--num-envs",
            "10",
            "--device",
            "cpu",
            "--cuda-graph-mode",
            "auto",
            "--output",
            str(report),
        ]
    )
    results = json.loads(report.read_text())["held_out"]
    assert list(results) == ["full_task", *original["categories"]]
    assert all(row["episodes"] == 1 and not row["nonfinite"] for row in results.values())


@torch.no_grad()
def check_contact_scan(env, rows):
    # Put the other three blocks at rest in their holes so the contact veto
    # matters even in rounds 0–2. Keep the actual pinched orientation.
    adapter = KukaAdapter(env)
    mdp = adapter.mdp
    ids = torch.arange(env.num_envs)
    rejected = torch.zeros(len(task.SHAPES), dtype=torch.long)
    for key in ("insert_0", "insert_1", "insert_2", "inserted_3"):
        restore(env, ids, rows[key])
        env.scene.update(0)
        s, c = adapter.read()
        _, wrist = IiwaKinematics.tcp_pose(mdp.state.get(s, "arm_q"))
        p, r, _, base_r = mdp._poses(s, c)
        holes, _ = task._holes(env)
        holes[..., 2] += task.HOLE_FLOOR + task.HALF_HEIGHT - task.BASE_TOP - 0.0001
        held = torch.stack([robot_touches(env, name) for name in task.SHAPES], 1)
        assert (held.sum(1) == 1).all()
        q = quat_from_matrix(torch.where(held[..., None, None], r, base_r[:, None]))
        hand = mdp._hand(s)
        for shift in torch.arange(-8, 9) * 0.0005:
            displaced = p + shift * wrist[:, None, :, 1]
            displaced[..., 2] = holes[..., 2]
            positions = torch.where(held[..., None], displaced, holes)
            for j, name in enumerate(task.SHAPES):
                write_state(env, name, ids, positions[:, j], q[:, j])
            env.sim.forward()
            env.sim.sense()
            env.scene.update(0)
            contact = torch.stack([robot_touches(env, name) for name in task.SHAPES], 1)
            state, context = adapter.read()
            clear = clearance(hand, *mdp._poses(state, context)[:2])
            assert (clear[contact] <= 0).all()
            assert not mdp._candidate(state, context)[contact.any(1)].any()
            rejected += contact.sum(0)
    print("contact scan negatives rejected", rejected.tolist())
    assert rejected.tolist() == [68] * len(task.SHAPES)
