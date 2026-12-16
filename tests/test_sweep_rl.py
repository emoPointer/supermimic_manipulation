"""Exercise sweep replay, imagination, expert holds and deployment on CPU.

Run uv run pytest -qs tests/test_sweep_rl.py. Checkpoints and the bank stay
in pytest's temporary directory. Poses are in iiwa_link_0, metres and wxyz.
"""

from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_from_matrix
from test_reward_gradients import command_slopes

from clab.algorithms.supermimic import SuperMimicConfig
from clab.algorithms.supermimic.runner import RunConfig, SuperMimicRunner
from clab.cell.control import PHYSICS_DT, POLICY_DT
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
from clab.rl.tasks.sweep.binding import CONTACT_CAPACITY, PUSH_PHASES, TASK_BINDING
from clab.rl.tasks.sweep.bridges import SweepCaptures, bridge_steps, transfer_steps
from clab.rl.tasks.sweep.mdp import SweepMDP
from clab.tasks.sweep import task


@pytest.fixture(scope="module")
def mdp():
    gripper = GripperKinematics(robot_spec().compile(), prefix="")
    return SweepMDP(gripper, Fields(TASK_BINDING.context_fields))


def _held(mdp, n=1, pose=HOME_POSE_DEG):
    s, c = torch.zeros(n, mdp.state_dim), torch.zeros(n, mdp.context_dim)
    g = mdp.state.get
    q = g(s, "arm_q")
    q.copy_(s.new_tensor(pose).deg2rad())
    g(s, "q_des").copy_(q)
    tcp, wrist = IiwaKinematics.tcp_pose(q)
    g(s, "setpoint_position").copy_(tcp)
    g(s, "setpoint_rotation").copy_(matrix_to_six(wrist))
    # Compress both pads on the 25 mm handle. At 0.58 rad a gap remains.
    g(s, "gripper_q").copy_(0.585 * s.new_tensor((1, 0, 1, -1) * 2))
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


def test_value_gradient_follows_pose_and_hold_without_replaying_commands(mdp):
    s, c = _held(mdp)
    g = mdp.state.get
    g(s, "previous_action").copy_(torch.linspace(-1, 1, 7))
    s.requires_grad_()
    frame = mdp.observe(s, c)
    assert torch.equal(frame[:, 9:16], g(s, "previous_action"))
    (grad,) = torch.autograd.grad(frame[:, 9:16].sum(), s)
    history = mdp.obs_dim // mdp.frame_dim
    torch.testing.assert_close(g(grad, "previous_action") * history, torch.ones(1, 7))
    obs = frame.repeat(1, history)
    features = mdp.critic_features(s, c, obs)
    (grad,) = torch.autograd.grad(features.sum(), s)
    for key in ("arm_q", "object_position", "cube_0_position", "success_count"):
        assert g(grad, key).eq(1).all()
    for key in ("previous_action", "qdot_des", "cube_0_velocity"):
        assert g(grad, key).eq(0).all()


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


def test_aligned_first_close_and_first_contact(mdp):
    contact, c = _held(mdp)
    empty = contact.clone()
    mdp.state.get(empty, "gripper_q").zero_()
    # Close decisively on target before the 16-step rollout can see a grasp.
    # Remove the extra margin once both fingers are in contact.
    _, first = command_slopes(mdp, empty, empty, c, (0.0,))
    _, loaded = command_slopes(mdp, contact, contact, c, (0.0,))
    assert first.item() < loaded.item() < 0
    for post in (empty, contact):
        values, slope = command_slopes(mdp, empty, post, c, (-1.0, 1.0, 2.0))
        assert values[0] > values[1] and (slope < 0).all()
    action = torch.zeros(1, 7)
    action[:, 6] = -1
    still = mdp._task_reward(empty, action, empty, c)
    for axis in range(3):
        moving = action.clone()
        moving[:, axis] = 0.5
        assert mdp._task_reward(empty, moving, empty, c) < still
    # A centimetre of model drift must not trigger a premature close, nor
    # reverse one already in progress while the handle remains between the pads.
    mdp.state.get(empty, "object_position")[:, 2] += 0.010
    _, slope = command_slopes(mdp, empty, empty, c, (-0.5,))
    assert slope.item() > 0
    mdp.state.get(empty, "gripper_target").fill_(0.4)
    _, slope = command_slopes(mdp, empty, empty, c, (-0.5,))
    assert slope.item() < 0


def test_grasp_requires_contact_on_both_sides(mdp):
    s, c = _held(mdp, 4)
    q = mdp.state.get(s, "gripper_q")
    # Both jaws still approaching, only one pad engaged, and fully off the handle.
    q[1] = 0.58 * s.new_tensor((1, 0, 1, -1) * 2)
    q[2, :4] = q[1, :4]
    mdp.state.get(s, "object_position")[3, 0] += 0.05
    assert mdp._grasp(s, mdp._actor_poses(s, c))[0].tolist() == [1, 0, 0, 0]

    # During release the pads may still overlap despite a lost contact.
    s, c = _held(mdp, 3)
    mdp.state.get(s, "gripper_target")[:, 0] = torch.tensor([0.56, 0.60, 0.56])
    mdp.state.get(s, "gripper_dq")[:2].fill_(-0.22)
    assert mdp._grasp(s, mdp._actor_poses(s, c))[0].tolist() == [0, 1, 1]
    # Slow unwinding can leave both pads compressed through the midpoint.
    mdp.state.get(s, "gripper_dq")[0].fill_(-0.02)
    assert mdp._grasp(s, mdp._pose(s, c))[0].tolist() == [1, 1, 1]


def test_wide_diagonal_contact_does_not_lock_the_handle(mdp):
    s, c = _held(mdp, 2)
    g = mdp.state.get
    g(s, "gripper_q").copy_(0.54 * s.new_tensor((1, 0, 1, -1) * 2))
    g(s, "gripper_target").fill_(0.8)
    yaw = torch.pi / 2 + s.new_tensor([0.0, 0.28])
    g(s, "object_rotation").copy_(matrix_to_six(rotation_z(yaw)))
    held, width = mdp._grasp(s, mdp._pose(s, c))
    assert (width > mdp.held_band[1]).all() and held.tolist() == [0, 1]
    delta = torch.zeros(2, mdp.delta_dim)
    mdp.delta.get(delta, "object_position")[:, 0] = 0.002
    action = torch.zeros(2, 7)
    action[:, 6] = -1
    post = mdp.integrate(s, delta, action, c)
    dx = (g(post, "object_position") - g(s, "object_position"))[:, 0]
    torch.testing.assert_close(dx, torch.full_like(dx, 0.002))


def test_preload_only_constrains_a_stable_grasp(mdp):
    s, c = _held(mdp, 5)
    g = mdp.state.get
    g(s, "gripper_target")[:, 0] = torch.tensor([0.8, 0.8, 0.6, 0.8, 0.8])
    g(s, "gripper_q")[3].zero_()
    a = torch.zeros(5, 7)
    a[:, 6] = -1
    a[1, 6] = 1
    delta = torch.zeros(5, mdp.delta_dim)
    slip = mdp.delta.get(delta, "object_position")
    slip[:, 0] = 0.002
    slip[4, 0] = 0.025
    post = mdp.integrate(s, delta, a, c)
    dx = (g(post, "object_position") - g(s, "object_position"))[:, 0]
    # Opening, partial preload, missing bilateral contact and an impact
    # must each allow the handle to slip away from the TCP.
    torch.testing.assert_close(dx, torch.tensor([0, 0.002, 0.002, 0.002, 0.025]))


def test_handle_seats_between_closing_pads_only(mdp):
    s, c = _held(mdp, 3)
    g = mdp.state.get
    g(s, "gripper_target").fill_(0.68)
    g(s, "object_position")[:, 1] += 0.001
    g(s, "object_position")[2, 0] += 0.05
    assert not mdp._grasp(s, mdp._pose(s, c))[0].any()
    a = torch.zeros(len(s), 7)
    a[:, 6] = torch.tensor([-1.0, 1.0, -1.0])
    post = mdp.integrate(s, torch.zeros(len(s), mdp.delta_dim), a, c)
    assert mdp._grasp(post, mdp._pose(post, c))[0].tolist() == [1, 0, 0]
    torch.testing.assert_close(g(post, "object_position")[1:], g(s, "object_position")[1:])


def test_closure_bounds_tendon_lag_only_until_contact(mdp):
    s, _ = _held(mdp, 4)
    g = mdp.state.get
    g(s, "gripper_target").fill_(0.6)
    q = g(s, "gripper_q")
    q[:3] = 0.53 * q.new_tensor((1, 0, 1, -1) * 2)
    targets = s.new_tensor([[0.64], [0.6], [0.56], [0.64]])
    predicted = mdp._close_fingers(s, s, targets)
    torch.testing.assert_close(mdp._opening_at(q), mdp.gripper.opening(mdp._hand(s)))
    assert mdp._opening_at(predicted)[0] < mdp._opening_at(q)[0]
    assert mdp._opening_at(predicted)[0] >= 0.025
    torch.testing.assert_close(predicted[1:], q[1:])


def test_remote_resting_cube_isolated_from_handle_motion(mdp):
    s, c = _held(mdp, 4)
    g = mdp.state.get
    p = g(s, "cube_0_position")
    p[:, 0] += 0.2
    g(s, "cube_0_velocity")[1, 0] = 0.05
    g(s, "cube_1_position")[2] = p[2] + p.new_tensor([0.031, 0, 0])
    p[3, 2] += 0.02
    delta = torch.zeros(len(s), mdp.delta_dim)
    for field in ("position", "velocity", "rotation"):
        mdp.delta.get(delta, "cube_0_" + field)[:, 0] = 0.001
    delta.requires_grad_()
    post = mdp.integrate(s, delta, torch.zeros(len(s), 7), c)
    for field in ("position", "velocity", "rotation"):
        key = "cube_0_" + field
        torch.testing.assert_close(g(post, key)[0], g(s, key)[0])
    dx = (g(post, "cube_0_position") - p)[:, 0]
    torch.testing.assert_close(dx, torch.tensor([0, 0.001, 0.001, 0.001]))
    (grad,) = torch.autograd.grad(dx.sum(), delta)
    torch.testing.assert_close(
        mdp.delta.get(grad, "cube_0_position")[:, 0], torch.tensor([0.0, 1.0, 1.0, 1.0])
    )


def test_only_the_advancing_low_face_pushes(mdp):
    s, c = _held(mdp, 7)
    g = mdp.state.get
    p = g(s, "object_position")
    p.copy_(s.new_tensor((0.55, 0, TABLE_Z + task.SWEEP_GAP)))
    g(s, "object_rotation").copy_(matrix_to_six(torch.eye(3)))
    cube = g(s, "cube_0_position")
    cube[:, 1] = task.CUBE_HALF + task.COMB_HALF
    # High pass, lateral miss, separation, airborne cube, other face and free slide.
    p[1, 2] = TABLE_Z + task.CARRY
    cube[2, 0] += 0.09
    cube[4, 2] += 0.04
    cube[5, 1] *= -1
    d = s.new_zeros(len(s), mdp.delta_dim)
    mdp.delta.get(d, "object_position")[:, 1] = s.new_tensor([1, 1, 1, -1, 1, -1, 1]) * 0.003
    mdp.delta.get(d, "cube_0_position")[6, 1] = 0.004
    d.requires_grad_()
    post = mdp.integrate(s, d, s.new_zeros(len(s), 7), c)
    dy = (g(post, "cube_0_position") - cube)[:, 1]
    torch.testing.assert_close(dy, s.new_tensor([0.003, 0, 0, 0, 0, -0.003, 0.004]))
    speed = g(post, "cube_0_velocity")
    expected = torch.zeros_like(speed)
    expected[[0, 5], 1] = dy[[0, 5]] / POLICY_DT
    torch.testing.assert_close(speed, expected)
    (grad,) = torch.autograd.grad(dy.sum(), d)
    assert grad.isfinite().all()
    assert mdp.delta.get(grad, "object_position")[[0, 5], 1].gt(0).all()


def test_compressed_face_preserves_slide_and_faster_separation():
    broom = torch.tensor([[0.55, 0.0, TABLE_Z + task.SWEEP_GAP]])
    cube = torch.tensor([0.55, task.COMB_HALF + task.CUBE_HALF, TABLE_Z + task.CUBE_HALF])
    cubes = cube.expand(1, 2, 3)
    velocity = torch.zeros(1, 2, 6)
    velocity[:, :, 0] = 0.02
    velocity[0, 1, 1] = 0.1
    moving = broom.new_tensor([[0.0, task.SWEEP_SPEED, 0.0]])
    rot = torch.eye(3)[None]
    xy, post = geo.push_cubes(
        broom, broom + POLICY_DT * moving, rot, cubes, cubes, rot[:, None], velocity, moving
    )
    dy = task.SWEEP_SPEED * (POLICY_DT - PHYSICS_DT)
    torch.testing.assert_close(xy[0, :, 1] - cube[1], torch.full((2,), dy))
    expected = velocity.clone()
    expected[0, 0, 1] = dy / POLICY_DT
    torch.testing.assert_close(post, expected)


def test_bridge_uses_final_entry_and_skips_empty_strokes():
    ticks = torch.arange(100)
    stroke = torch.full_like(ticks, -1)
    stroke[5:35], stroke[40:65], stroke[70:90], stroke[92:] = 0, 1, 2, 3
    inside = ticks[:, None] >= torch.tensor([26, 27, 62])
    # Two entries on pass zero. The second cube comes back out on pass one.
    inside[56:86, 1] = False
    touch = (ticks == 12) | (ticks == 15) | (ticks == 48)
    starts = bridge_steps(inside, stroke, touch)
    assert starts["almost_stroke_0"] == 15
    assert starts["almost_stroke_1"] == 51
    assert starts["almost_swept"] == 75
    assert starts["last_push"] == 83
    assert starts["mid_last_stroke"] == 78
    assert starts["touch_stroke_0"] == 12
    assert starts["touch_stroke_1"] == 48
    assert all(stroke[i] >= 0 and not inside[i].all() for i in starts.values())

    # A single short stroke can complete the task before its phase midpoint.
    inside = ticks[:, None] >= torch.tensor([8, 9, 10])
    starts = bridge_steps(inside, stroke, touch)
    assert len(starts) == 9 and all(5 <= i < 10 for i in starts.values())

    # Two entries on the first push must not put T14 back on push zero.
    inside = ticks[:, None] >= torch.tensor([26, 27, 62])
    starts = bridge_steps(inside, stroke, touch)
    assert starts["almost_stroke_0"] == 15
    assert starts["almost_stroke_1"] == 51


def test_transfers_share_only_unfinished_flights():
    names = [
        f"{phase}_{i}"
        for i in range(len(PUSH_PHASES))
        for phase in ("aim", "lower", "sweep", "free", "lift")
    ]
    phase = torch.arange(15).repeat_interleave(6)
    ticks = torch.arange(len(phase))
    inside = ticks[:, None] >= torch.tensor([17, 47, 77])
    steps = transfer_steps(inside, phase, names)
    assert [steps[f"before_stroke_{i}"] for i in range(2)] == [12, 42]
    assert steps["before_last_stroke"] == 72
    assert [steps[f"transit_to_{i}"] for i in range(3)] == [3, 33, 63]
    assert [steps[f"after_stroke_{i}"] for i in range(2)] == [24, 48]
    assert steps["lowering_0"] == 6
    # All inside during free_1, then a cube rolls back out before sweep_2.
    inside[47:55] = True
    steps = transfer_steps(inside, phase, names)
    assert steps["before_last_stroke"] == 72
    assert [steps[f"transit_to_{i}"] for i in (1, 2)] == [32, 34]
    assert not inside[list(steps.values())].all(1).any()
    inside[17:] = True
    steps = transfer_steps(inside, phase, names)
    assert len(steps) == 11 and max(steps.values()) < 17


def test_last_push_reselects_only_unfinished_same_pass_after_penetration(monkeypatch):
    seeds = torch.tensor([31, 42, 53, 64])
    frames = []
    for step in range(100, 105):
        fields = dict(seed=seeds, step=torch.full_like(seeds, step), phase=torch.full_like(seeds, 2))
        fields["qpos"] = seeds[:, None] + 100 * step
        frames.append(fields)
    # The successful rows are in a different order from the original worlds.
    rows = {k: v[[2, 0, 3, 1]] for k, v in frames[-1].items()}
    history = [[] for _ in seeds]
    for i, frame in enumerate(frames):
        frame["phase"][2] = 1 if i == 0 else 2
        history[2].append((frame, 2, torch.tensor([True, True, i == 3]), True))
    capture = SimpleNamespace(env=None, seeds=seeds, history=history)
    tested = []

    def hold(env, fields, category):
        assert category == "last_push"
        if len(fields["seed"]) > 1:
            return dict(
                penetrated=torch.tensor([True, True, True, False]),
                stopped=torch.tensor([False, True, False, False]),
                condition_failed=torch.tensor([False, False, True, False]),
            )
        tested.append(int(fields["step"][0]))
        return {"accepted": fields["step"] == 101}

    monkeypatch.setattr("clab.rl.tasks.sweep.bridges.validate_detailed", hold)
    SweepCaptures.select_last_push(capture, rows)
    assert tested == [102, 101]
    assert rows["step"].tolist() == [101, 104, 104, 104]
    assert torch.equal(rows["qpos"][:, 0], rows["seed"] + 100 * rows["step"])


def test_approach_cannot_gain_by_raising_the_waypoint():
    yaw = torch.arange(360).deg2rad()
    outward = torch.stack((yaw.cos(), yaw.sin()), 1)
    target = top_down(yaw)
    grasp = torch.zeros(len(yaw), 3)
    torch.testing.assert_close(geo.grasp_turn(top_down(yaw + torch.pi), target), grasp)
    for z in (0.02, 0.06, 0.10):
        tcp = torch.cat((0.01 * outward, torch.full((len(yaw), 1), z)), 1).requires_grad_()
        reach, _, _ = geo.approach(tcp, target, grasp, target)
        (slope,) = torch.autograd.grad(reach.sum(), tcp)
        assert ((slope[:, :2] * outward).sum(1) < 0).all()


def test_carry_over_the_cube_then_push_past_contact():
    # The other block becomes farther out during the stroke. Keep this one
    # in front of the teeth until it is safely inside the square.
    positions = torch.tensor([
        [0.10, 0, 0.003], [0.10, 0, 0.050], [0.23, 0, 0.050],
        [0.23, 0, 0.003], [0.216, 0, 0.003], [0.142, 0, 0.003],
    ])
    positions[:, 2] += TABLE_Z
    positions.requires_grad_()
    n = len(positions)
    rot = rotation_z(torch.full((n,), torch.pi / 2))
    square = torch.zeros_like(positions)
    cubes = torch.zeros(n, 3, 3)
    cubes[:, :, 2] = TABLE_Z + task.CUBE_HALF
    cubes[:, 0, 0] = 0.184
    cubes[-1, 0, 0] = 0.11
    cubes[:, 1, 1] = 0.15
    axes = torch.eye(3).expand(n, 3, 3)
    inside, _ = geo.placement(cubes, axes[:, None], square, axes)
    move, turn, push, guide = geo.stroke(positions, rot, cubes, square, inside)
    assert move[0, 2] > 0 and move[1, 0] > 0 and move[2, 2] < 0
    assert push.tolist() == [False] * 3 + [True] * 3
    assert (move[3:, 0] < 0).all() and (guide.diff() > 0).all()
    assert turn.abs().max() < 1e-6
    (slope,) = torch.autograd.grad(guide.sum(), positions)
    assert (slope[3:, 0] < 0).all()
    # A lagging model cube can overlap the moving bristles. Never descend
    # on top of it or push it back out from the wrong side.
    lag = positions[:3].detach().clone()
    lag[:, 0] = torch.tensor([0.190, 0.190, 0.178])
    lag[2, 2] = lag[0, 2]
    move, _, push, _ = geo.stroke(lag, rot[:3], cubes[:3], square[:3], inside[:3])
    assert push.tolist() == [True, False, False]
    assert move[0, 0] < 0 and move[1, 2].abs() < 1e-6 and move[2, 2] > 0


def test_sweep_turn_and_entered_cube_protection():
    # A face parallel to the push direction must turn before descending.
    # A seated cube near the tape is no longer a target after back-off.
    square = torch.zeros(3, 3)
    cubes = torch.zeros(3, 3, 3)
    cubes[:, :, 2] = TABLE_Z + task.CUBE_HALF
    cubes[:, 0, 0] = torch.tensor([0.18, 0.049, 0.049])
    cubes[:, 1, 1] = torch.tensor([0.15, 0.15, 0.035])
    cubes[:, 2, 1] = -0.035
    axes = torch.eye(3).expand(3, 3, 3)
    inside, _ = geo.placement(cubes, axes[:, None], square, axes)
    broom = torch.tensor([[0.226, 0, 0.05], [0.13, 0, 0.003], [0.13, 0, 0.003]])
    broom[:, 2] += TABLE_Z
    move, turn, push, _ = geo.stroke(broom, axes, cubes, square, inside)
    assert not push.any() and turn[0, 2].abs() > 1.5 and move[0, 2].abs() < 1e-6
    assert move[1, 1] > 0.15 and move[1, 2] > 0
    assert not move[2, :2].any() and move[2, 2] > 0 and not turn[2].any()


def test_contact_can_recover_from_yaw_and_sideways_slip():
    square = torch.zeros(5, 3)
    cubes = torch.zeros(5, 3, 3)
    cubes[:, 0, 1] = 0.16
    cubes[:, :, 2] = TABLE_Z + task.CUBE_HALF
    axes = torch.eye(3).expand(5, 3, 3)
    inside, _ = geo.placement(cubes, axes[:, None], square, axes)
    rot = rotation_z(torch.tensor([0.35, 0, 0, 0, 0]))
    # Angled contact, off-centre contact, past the tip, wrong side, too high.
    broom = torch.tensor([
        [-0.011, 0.190, 0.003], [0.025, 0.190, 0.003],
        [0.080, 0.190, 0.003], [0.025, 0.130, 0.003], [0.025, 0.190, 0.04],
    ])
    broom[:, 2] += TABLE_Z
    move, turn, push, _ = geo.stroke(broom, rot, cubes, square, inside)
    assert push.tolist() == [True, True, False, False, False]
    assert (move[:2, 1] < 0).all() and not move[:2, 0].any()
    assert turn[0, 2] < 0 and (move[2:, 2] > 0).all()


def test_final_crossing_unloads_the_contact_face_before_lift():
    axes = torch.eye(3).expand(4, 3, 3)
    square = torch.zeros(4, 3)
    cubes = torch.zeros(4, 3, 3)
    cubes[:, :, 2] = TABLE_Z + task.CUBE_HALF
    cubes[:, 0, 1] = torch.tensor([0.051, 0.049, -0.049, 0.049])
    inside, _ = geo.placement(cubes, axes[:, None], square, axes)
    broom = torch.zeros_like(square)
    broom[:, 2] = TABLE_Z + task.SWEEP_GAP
    broom[:, 1] = torch.tensor([0.081, 0.079, -0.079, 0.11])
    move, _, push, _ = geo.stroke(broom, axes, cubes, square, inside)
    assert push.tolist() == [True, False, False, False]
    assert move[0, 1] < 0 and move[1, 1] > 0 and move[2, 1] < 0
    assert not move[1:3, 2].any()
    assert not move[3, :2].any() and move[3, 2] > 0


def test_unload_seated_neighbour_before_transfer_without_reversing_live_push():
    axes = torch.eye(3).expand(3, 3, 3)
    square = torch.zeros(3, 3)
    cubes = torch.zeros(3, 3, 3)
    cubes[:, :, 2] = TABLE_Z + task.CUBE_HALF
    cubes[:, 0, 1] = 0.048
    cubes[:, 1, 0] = 0.16
    cubes[:, 2, 1] = -0.15
    broom = torch.zeros_like(square)
    broom[:, 1] = torch.tensor([0.078, 0.090, 0.075])
    broom[:, 2] = TABLE_Z + task.SWEEP_GAP
    # The same brush face also catches an unfinished cube near its end.
    cubes[2, 0, :2] = torch.tensor([-0.004, 0.045])
    cubes[2, 1, :2] = torch.tensor([0.031, 0.045])
    tape = rotation_z(torch.tensor([0, 0, torch.pi / 4]))
    inside, _ = geo.placement(cubes, axes[:, None], square, tape)
    assert inside[:, 0].ge(0).all() and inside[:, 1].lt(0).all()
    move, turn, push, _ = geo.stroke(broom, axes, cubes, square, inside)
    assert move[0, 1] > 0 and not move[0, 2] and not turn[0].any()
    assert move[1, 2] > 0 and not push[1]
    assert push[2] and move[2, 1] < 0


def test_tape_crossing_blends_into_next_stroke(mdp):
    s, c = _held(mdp, 43)
    # A 0.25 mm nudge across either edge of the 10 mm band should change
    # the score by at most a small fraction of one cube, including handoff.
    square = mdp.context.get(c, "fixture_position")
    mdp.state.get(s, "cube_0_position")[:, 0] = square[:, 0] + torch.linspace(0.05525, 0.04475, 43)
    mdp.state.get(s, "cube_1_position")[:, 0] += 0.15
    a = torch.zeros(len(s), 7)
    a[:, 6] = -1
    increments = mdp._task_reward(s, a, s, c).diff()
    assert (increments > 0).all() and increments.max() < 0.001


def test_transport_drift_preserves_guidance_only_at_a_loaded_width(mdp):
    s, _ = _held(mdp, 5)
    mdp.state.get(s, "gripper_target")[:4] = 0.8
    held = torch.zeros(5)
    opening = torch.tensor([0.025, 0.019, 0.025, 0.025, 0.025])
    between = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0])
    distance = torch.tensor([0.005, 0.005, 0.005, 0.020, 0.005])
    guide = mdp._transport_grip(s, held, opening, between, distance)
    assert 0 < guide[0] < 1 and not guide[1:].any()


def test_native_height_and_rest_limits(mdp):
    s, c = _held(mdp, 4)
    mdp.state.get(s, "cube_0_position")[1, 2] += 0.006
    mdp.state.get(s, "cube_1_velocity")[2, 0] = 0.011
    mdp.state.get(s, "cube_2_velocity")[3, 3] = 0.11
    assert mdp._candidate(s, c).tolist() == [1, 0, 0, 0]


def test_contact_tolerance_is_only_for_microscopic_separation(mdp):
    s, c = _held(mdp, 5)
    g = mdp.state.get
    g(s, "object_rotation").copy_(matrix_to_six(torch.eye(3)))
    p = g(s, "object_position")
    p.copy_(g(s, "cube_2_position"))
    p[:, 2] = TABLE_Z + task.SWEEP_GAP
    p[:, 1] += task.CUBE_HALF + task.COMB_HALF
    p[:, 1] += 1e-6 * s.new_tensor([-1, -1, -1, -5, 1])
    g(s, "object_velocity")[:, 1] = s.new_tensor([0, -0.02, 0.02, 0.02, -0.02])
    assert mdp._candidate(s, c).tolist() == [0, 0, 1, 0, 1]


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


def test_success_streak_has_equal_per_tick_surrogate_sensitivity(mdp):
    s, _ = _held(mdp)
    candidate = torch.ones(10, 1, requires_grad=True)
    for tick in candidate:
        s = mdp._count_success(s, tick)
    count = mdp.state.get(s, "success_count")
    assert count.item() == 10
    (grad,) = torch.autograd.grad(count.sum(), candidate)
    torch.testing.assert_close(grad, torch.ones_like(candidate))


def test_stop_driving_after_the_last_entry(mdp):
    # Same low, loaded brush. T7 has 4 mm of clearance after backing off;
    # T10 still has a cube against the teeth. Both start a fresh hold.
    s, c = _held(mdp, 2, pose=(0, 38.64, 0, -90.49, 0, 50.87, 0))
    g = mdp.state.get
    g(s, "gripper_target").fill_(mdp.cfg.gripper_closed)
    broom = g(s, "object_position")
    square = mdp.context.get(c, "fixture_position")
    square[:, 0] = broom[:, 0] - s.new_tensor([0.074, 0.125])
    for name in task.CUBES:
        g(s, name + "_position")[:, 0] = square[:, 0]
    g(s, "cube_1_position")[:, 0] += s.new_tensor([0.040, 0.095])
    assert mdp._candidate(s, c).tolist() == [1, 0]
    hold = torch.zeros(2, 7)
    hold[:, 6] = -1
    g(s, "previous_action").copy_(hold)
    hold.requires_grad_()
    reward, done = mdp.reward(s, hold, s, c)
    (slope,) = torch.autograd.grad(reward.sum(), hold)
    assert not done.any() and (reward > 0).all()
    assert slope[0, 0] > 0 > slope[1, 0]
    push = hold.detach().clone()
    push[:, 0] = -0.2
    pushing = mdp.reward(s, push, s, c)[0]
    assert pushing[0] < reward[0] and pushing[1] > reward[1]
    # The same inward drive can stall if the head is pressed into the table.
    push[:, 2] = -0.15
    assert mdp.reward(s, push, s, c)[0][1] < pushing[1]


def test_no_success_return_bound_including_repeated_crossings(mdp):
    s, c = _held(mdp, 3)
    g = mdp.state.get
    g(s, "cube_2_position")[:, 0] += 0.12
    g(s, "gripper_target").fill_(mdp.cfg.gripper_closed)
    gamma = SuperMimicConfig().gamma
    total = torch.zeros(len(s))
    rng = torch.Generator().manual_seed(7)
    for i in range(16):
        # Stationary, alternating entries/exits, and a saturated policy.
        a = torch.zeros(3, 7)
        a[:, 6] = -1
        a[2] = 3 * torch.randn(7, generator=rng)
        post = s.clone()
        g(post, "cube_0_position")[1:, 0] += 0.08 * (-1) ** i
        r, done = mdp.reward(s, a, post, c)
        assert not done.any() and 0 < r[0] <= POLICY_DT * (0.326 + 0.5)
        total += gamma**i * (r - mdp.action_bound_cost(a))
        s = post
    tail = gamma**16 * mdp.bootstrap_limit
    rate = POLICY_DT * (0.2 * 1.63 + 1)
    bound = rate * sum(gamma**i for i in range(16)) + 3 * 0.25 + tail
    # At any horizon the dense part plus its discounted tail is a convex combination.
    ceiling = 3 * 0.25 + max(rate / (1 - gamma), mdp.bootstrap_limit)
    assert (total + tail <= bound).all() and bound <= ceiling < 7.5 < 10 * gamma**15


def test_supported_quiet_cubes_settle_without_stopping_a_push(mdp):
    s, c = _held(mdp, 4)
    g = mdp.state.get
    a = torch.zeros(len(s), 7)
    d = torch.zeros(len(s), mdp.delta_dim)
    # Same learned residual, but one block travels, one spins and one falls.
    mdp.delta.get(d, "cube_0_velocity")[:, 0] = 0.012
    mdp.delta.get(d, "cube_0_position")[:, 0] = torch.tensor([0.0001, 0.002, 0, 0])
    mdp.delta.get(d, "cube_0_rotation")[2, 2] = 0.3 * POLICY_DT
    g(s, "cube_0_position")[3, 2] += 0.008
    for i in range(mdp.required_steps):
        mdp.delta.get(d, "cube_0_velocity")[2, 5] = 0.3 - g(s, "cube_0_velocity")[2, 5]
        post = mdp.integrate(s, d, a, c)
        assert g(post, "cube_0_velocity")[:, 0].gt(0).tolist() == [False, True, True, True]
        assert g(post, "success_count")[:, 0].tolist() == [i + 1, 0, 0, 0]
        _, done = mdp.reward(s, a, post, c)
        assert done.bool().tolist() == [i + 1 == mdp.required_steps, False, False, False]
        s = post


def test_loaded_width_arrests_closure_only_on_a_centred_handle(mdp):
    s, c = _held(mdp, 4)
    g = mdp.state.get
    g(s, "gripper_target").fill_(0.64)
    g(s, "object_position")[1, 0] += 0.05
    axis = s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_q").copy_(0.565 * axis)
    g(s, "gripper_q")[3] = 0.51 * axis
    d = torch.zeros(len(s), mdp.delta_dim)
    mdp.delta.get(d, "gripper_q").copy_(0.04 * axis)
    a = torch.zeros(len(s), 7)
    a[:, 6] = s.new_tensor([-1, -1, 1, -1])
    post = mdp.integrate(s, d, a, c)
    held, opening = mdp._grasp(post, mdp._pose(post, c))
    assert held.tolist() == [1, 0, 0, 0]
    assert 0.024 < opening[0] < 0.025
    assert (opening[1:3] < mdp.held_band[0]).all()
    # The wide hand already moved a full step. Do not issue a second one.
    torch.testing.assert_close(g(post, "gripper_q")[3], 0.55 * axis)
    # Before contact, increasing preload beats leaving the tendon stalled.
    stall = post.clone()
    g(stall, "gripper_target").copy_(g(s, "gripper_target"))
    assert mdp._task_reward(s, a, post, c)[0] > mdp._task_reward(s, a, stall, c)[0]
    # Rewinding a tick must cost more than earning the same preload again.
    undo = stall.clone()
    g(undo, "gripper_target").sub_(mdp.cfg.gripper_speed * POLICY_DT)
    a[:, 6] = 1
    setback = mdp._task_reward(s, a, stall, c) - mdp._task_reward(s, a, undo, c)
    assert setback[0] > POLICY_DT


def test_transfer_gradient_and_elbow_braking(mdp):
    s, c = _held(mdp)
    g = mdp.state.get
    g(s, "gripper_target").fill_(mdp.cfg.gripper_closed)
    square = mdp.context.get(c, "fixture_position")
    g(s, "cube_0_position")[:, :2] = square[:, :2] + s.new_tensor((0.12, 0.12))
    # The loaded tool starts high, southwest of the next stroke.
    hold = torch.zeros(1, 7)
    hold[:, 6] = -1
    move = s.new_tensor([[1, 1, -1, 0, 0, 1, -1]])
    a = s.new_tensor([[-1.2, 0, 0, 0.2, -0.2, 0, 0.5]], requires_grad=True)
    post = s.clone()
    g(post, "q_des")[:, 3] = -torch.deg2rad(torch.tensor(114.0))
    post.requires_grad_()
    r = mdp._task_reward(s, a, post, c)
    da, ds = torch.autograd.grad(r.sum(), (a, post))
    assert ((move - a) * da > 0).all()
    assert g(ds, "q_des")[0, 3] > 0
    still = mdp._task_reward(s, hold, s, c)
    assert mdp._task_reward(s, move, s, c) > still > r
    assert mdp._task_reward(s, hold, post, c) < still


def test_transfer_chooses_home_face_only_in_flight():
    rotation = torch.eye(3).expand(2, 3, 3)
    wrist = rotation_z(torch.full((2,), torch.pi / 2))
    broom = torch.zeros(2, 3)
    broom[:, 2] = TABLE_Z + torch.tensor([task.CARRY, task.SWEEP_GAP])
    square = torch.zeros_like(broom)
    cubes = torch.zeros(2, 3, 3)
    cubes[:, 0, :2] = torch.tensor([0.12, 0.16])
    inside, _ = geo.placement(cubes, rotation[:, None], square, rotation)
    _, turn, _, _ = geo.stroke(broom, rotation, cubes, square, inside, wrist=wrist)
    assert turn[0, 2] > 0 > turn[1, 2]
    assert (turn[0, 2] - turn[1, 2]).item() == pytest.approx(torch.pi)


def test_tracking_projection_respects_joint_limit_band(mdp):
    s, _ = _held(mdp, 3)
    g = mdp.state.get
    g(s, "gripper_target").fill_(mdp.cfg.gripper_closed)
    for field in ("arm_q", "q_des"):
        g(s, field)[:2, 3] = -torch.deg2rad(torch.tensor(85.0))
        g(s, field)[1, 0] = torch.deg2rad(torch.tensor(164.99))
    tcp, wrist = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    g(s, "setpoint_position").copy_(tcp)
    g(s, "setpoint_rotation").copy_(matrix_to_six(wrist))
    g(s, "setpoint_position")[:, 0] += 0.003
    step = mdp._tracking_correction(
        s, IiwaKinematics.frames(g(s, "arm_q")), tcp, wrist, torch.ones(3, dtype=torch.bool)
    )
    after, _ = IiwaKinematics.tcp_pose(g(s, "arm_q") + step)
    assert 0 < after[0, 0] - tcp[0, 0] < 0.003
    assert not step[1:].any()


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
        "mid_stroke_0",
        "mid_stroke_1",
        "mid_last_stroke",
        "almost_swept",
        "last_push",
        "almost_stroke_0",
        "almost_stroke_1",
        "touch_stroke_0",
        "touch_stroke_1",
        "closing_broom",
        "lifted_broom",
        "before_stroke_0",
        "before_stroke_1",
        "retract_0",
        "retract_1",
        "transit_to_1",
        "transit_to_2",
        "transit_to_0",
        "lowering_0",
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
        assert torch.equal(candidate, native) and not candidate[contact].any()
        assert set(rows) == set(categories)
        # The second stroke finishes two layouts. The other two need a third.
        # The collector stores the phase entered at the end of lower_k or free_k.
        for name, phase in (("before_last_stroke", "sweep"), ("all_swept", "lift")):
            fields = rows[name]
            indices = fields["phase"][fields["seed"].argsort()]
            assert [phases[i] for i in indices] == [f"{phase}_{k}" for k in (2, 2, 1, 1)]
        for i in range(2):
            fields = rows[f"mid_stroke_{i}"]
            assert fields["phase"].eq(phases.index(f"sweep_{i}")).all()
            # The collector samples before stepping. Frame zero is the
            # first completed step, so inspect the preceding endpoint.
            assert contact.view(-1, 4)[fields["step"] - 1, fields["seed"]].all()
        mdp = adapter.mdp
        cube, rot, _ = mdp._cubes(state)
        margins, _ = geo.placement(cube, rot, *mdp._actor_poses(state, context)[2:])
        entered = (margins >= 0).all(1).view(-1, 4)
        across = torch.arange(1, len(entered) + 1)[:, None]
        entry = (across * ~entered).amax(0) + 1
        mid_push = []
        for name, category in categories.items():
            fields = rows[name]
            steps = fields["step"][fields["seed"].argsort()]
            if name != "all_swept":
                assert not entered[steps - 1, torch.arange(4)].any()
            if name in ("almost_stroke_1", "before_stroke_1"):
                assert fields["phase"].eq(phases.index("sweep_1")).all()
            if category.condition == "pushing":
                if name.startswith("touch_stroke_"):
                    assert contact.view(-1, 4)[steps - 1, torch.arange(4)].all()
                    assert not contact.view(-1, 4)[steps - 2, torch.arange(4)].any()
                if name.startswith(("mid_", "touch_")) or name in ("almost_swept", "last_push"):
                    mid_push.append((steps - 1) * 4 + torch.arange(4))
                if name == "almost_swept":
                    assert (entry - steps).tolist() == [11] * 4
                if name == "last_push":
                    assert (entry - steps).tolist() == [3] * 4
        ids = torch.cat(mid_push)
        x, c = state[ids], context[ids]
        broom, _, square, _ = mdp._actor_poses(x, c)
        with torch.enable_grad():
            a = x.new_zeros(len(x), 7, requires_grad=True)
            (grad,) = torch.autograd.grad(mdp._task_reward(x, a, x, c).sum(), a)
        assert grad.isfinite().all()
        assert ((grad[:, :2] * (square - broom)[:, :2]).sum(1) > 0).all()
        for name, fields in rows.items():
            assert sorted(fields["seed"].tolist()) == seeds
            report = validate_detailed(env, fields, name)
            assert report["accepted"].all(), (name, report)
        meta = dict(controller="imp", physics_dt=env.physics_dt, policy_dt=env.step_dt)
    bank = tmp_path / "bank.pt"
    torch.save(dict(task="sweep", categories=list(categories), states=rows, meta=meta), bank)
    starts = [8, 9, 11, 12]
    cfg = make_train_env_cfg("sweep", 4, bank, play=True, forced_category=starts, episode_seeds=seeds)
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        env.reset()
        for i, category in enumerate(starts):
            assert torch.equal(env.sim.data.qpos[i], rows[list(categories)[category - 1]]["qpos"][i])

    # Evaluation may keep its original seven-category bank.
    legacy = {name: rows[name] for name in list(categories)[:7]}
    bank = tmp_path / "legacy.pt"
    torch.save(dict(task="sweep", categories=list(legacy), states=legacy, meta=meta), bank)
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
        print("accepted", len(categories) * 4, "starts, all_swept seeds and steps", rows["all_swept"]["seed"], steps)
        assert (steps >= 10).all()
