"""Exercise cup_stack replay, imagination, expert holds and deployment on CPU.

Run uv run pytest -qs tests/test_cup_stack_rl.py. Checkpoints and the bank stay
in pytest's temporary directory. Poses are in iiwa_link_0, metres and wxyz.
"""

import json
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
from clab.cli import main
from clab.env.make import make_env
from clab.env.task import robot_touches, rotation_z
from clab.rl.adapter import KukaAdapter
from clab.rl.collect import _episode_batch
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.export import DeployedKukaPolicy
from clab.rl.kinematics import GripperKinematics, IiwaKinematics, _rotation_from_vector
from clab.rl.kuka_mdp import Fields, matrix_to_six
from clab.rl.reset_categories import categories_for
from clab.rl.reset_validation import validate_detailed
from clab.rl.tasks.cup_stack import geometry as geo
from clab.rl.tasks.cup_stack.binding import CONTACT_CAPACITY, TASK_BINDING
from clab.rl.tasks.cup_stack.mdp import CupStackMDP
from clab.tasks.cup_stack import task


@pytest.fixture(scope="module")
def mdp():
    gripper = GripperKinematics(robot_spec().compile(), prefix="")
    return CupStackMDP(gripper, Fields(TASK_BINDING.context_fields))


def _chain(mdp):
    """Stationary hover, aligned, open command and seated for each pick."""
    s, c = torch.zeros(8, mdp.state_dim), torch.zeros(8, mdp.context_dim)
    g = mdp.state.get
    q = g(s, "arm_q")
    q.copy_(s.new_tensor(HOME_POSE_DEG).deg2rad())
    g(s, "q_des").copy_(q)
    tcp, wrist = IiwaKinematics.tcp_pose(q)
    g(s, "setpoint_position").copy_(tcp)
    g(s, "setpoint_rotation").copy_(matrix_to_six(wrist))
    drivers = s.new_tensor([0.21] * 3 + [0.0, 0.29, 0.29, 0.29, 0.0])
    g(s, "gripper_q").copy_(drivers[:, None] * s.new_tensor((1, 0, 1, -1) * 2))
    for name in task.CUPS:
        g(s, name + "_rotation").copy_(matrix_to_six(rotation_z(torch.arange(8.0) * 0.4)))
    large = g(s, "large_position")
    large.copy_(tcp)
    large[:, 2] -= geo.RIM
    large[::4, 2] -= 0.08
    middle = g(s, "middle_position")
    middle.copy_(large)
    middle[:, 2] += task.NEST_DEPTH
    middle[:3, 2] = tcp[:3, 2] - 0.068
    small = g(s, "small_position")
    small.copy_(middle)
    small[:, 2] += task.NEST_DEPTH
    small[4:7, 2] = tcp[4:7, 2] - 0.062
    small[:4, 0] += 0.25
    small[:4, 2] = large[:4, 2]
    action = g(s, "previous_action")
    action[:, 6] = s.new_tensor([-1, -1, 1, 1] * 2)
    return s, c, action


def test_free_body_deltas(mdp):
    s, c, _ = _chain(mdp)
    delta = 0.2 * torch.randn(s.shape[0], mdp.delta_dim, generator=torch.Generator().manual_seed(1))
    post = mdp.integrate(s, delta, torch.zeros(len(s), 7), c)
    print("delta round trip", (mdp.targets(s, post) - delta).abs().max().item())
    torch.testing.assert_close(mdp.targets(s, post), delta, atol=1e-6, rtol=0)
    for name in task.CUPS:
        assert mdp.state.widths[name + "_rotation"] == 6
        assert mdp.delta.widths[name + "_rotation"] == 3
        for suffix in ("_rotation", "_position"):
            assert mdp.error_floor[mdp.delta.slices[name + suffix]].eq(1e-3).all()


@torch.no_grad()
def test_actor_history_and_critic():
    cfg = make_train_env_cfg("cup_stack", 4, play=True)
    assert (cfg.sim.nconmax, cfg.sim.njmax) == (384, 1536)
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        obs, _ = env.reset()
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        assert (mdp.frame_dim, mdp.obs_dim) == (78, 390)
        history = obs["actor"]
        peak = 0
        for i in range(6):
            action = (torch.arange(28).reshape(4, 7) + i).sin() * 0.2
            obs, _, term, trunc, _ = env.step(action)
            assert not (term | trunc).any()
            state, context = adapter.read()
            history = mdp.advance_obs(history, state, action, context)
            peak = max(peak, (history - obs["actor"]).abs().max().item())
            assert torch.equal(obs["critic"], mdp.critic_features(state, context, obs["actor"]))
        print("actor history max error", peak, "critic exact")
    assert peak < 1e-5


def test_both_rounds_and_gradients(mdp):
    s, c, a = _chain(mdp)
    g = mdp.state.get
    post = s.clone().requires_grad_()
    reward, done = mdp.reward(s, a, post, c)
    values = reward.detach() / (1 - SuperMimicConfig().gamma)
    print("stationary rewards", reward.tolist(), "values", values.tolist())
    assert not done.any() and 0 < values[0] and values[-1] < 10 and (values.diff() > 0).all()
    (grad,) = torch.autograd.grad(reward.sum(), post)
    assert grad.isfinite().all()
    pick = mdp._pick(s)
    assert pick.held.tolist() == [1, 1, 1, 0] * 2
    assert pick.placed.tolist() == [0, 1, 1, 0, 0, 1, 1, 1]
    assert pick.second.tolist() == [False] * 3 + [True] * 5
    for i in (0, 1, 4, 5):
        r, slope = command_slopes(mdp, s[i : i + 1], s[i : i + 1], c[i : i + 1], (-0.5, 0.5))
        diff = 0.01 if i % 4 else -0.025
        assert (r[1] - r[0]).item() == pytest.approx(diff, abs=1e-7)
        torch.testing.assert_close(slope, torch.full_like(slope, diff / 2))
    for i, name in ((0, "middle"), (4, "small")):
        assert g(grad, name + "_position")[i, 2] < 0
        empty = s[i : i + 1].clone()
        g(empty, "gripper_q").copy_(0.8 * s.new_tensor((1, 0, 1, -1) * 2))
        assert not mdp._pick(empty).held.any()
        g(empty, name + "_position")[:, 0] += 0.12
        _, slope = command_slopes(mdp, empty, empty, c[:1], (-0.5,))
        assert slope.item() == pytest.approx(0.005)
        opened = empty.clone()
        g(opened, "gripper_q").zero_()
        pair = torch.cat((empty, opened)).requires_grad_()
        score = mdp._task_reward(pair, a[2:4], pair, c[:2])
        (derivative,) = torch.autograd.grad(score.sum(), pair)
        dx = g(derivative, name + "_position")[:, 0]
        assert dx[0] < 0 and dx[0].item() == pytest.approx(dx[1].item() / 4)


def test_lift_before_crossing_and_free_fall(mdp):
    s, c, _ = _chain(mdp)
    g = mdp.state.get
    for i, name in ((2, "middle"), (6, "small")):
        low = s[i : i + 1].clone()
        g(low, name + "_position")[:, 0] += 0.001
        g(low, "large_position")[:, 0] -= 0.10
        if name == "small":
            g(low, "middle_position")[:, 0] -= 0.10
        low.requires_grad_()
        (grad,) = torch.autograd.grad(mdp._pick(low).score.sum(), low)
        assert g(grad, name + "_position")[0, 2] > 0
        falling = s[i].repeat(6, 1)
        g(falling, "gripper_q").zero_()
        z = g(falling, name + "_position")[:, 2]
        z.copy_(torch.linspace(z[0], g(s, name + "_position")[i + 1, 2], 6))
        g(falling, name + "_velocity")[:-1, 2] = -0.2
        reward, _ = mdp.reward(falling, g(falling, "previous_action"), falling, c[:6])
        assert (reward.diff() > 0).all()


@pytest.mark.parametrize(("index", "name"), [(0, "middle"), (4, "small")])
def test_loaded_descent_and_command_direction(mdp, index, name):
    s, c, a = _chain(mdp)
    g = mdp.state.get
    # A loaded cup hangs slightly low. Cross the old 8 mm lateral switch
    # while descending, without changing the pinch.
    x = s[index].repeat(3, 1)
    for receiver in task.CUPS[: task.CUPS.index(name)]:
        centre = g(x, receiver + "_position")
        centre[:, 2] += 0.04
        centre[:, 0] -= x.new_tensor([0.002, 0.0081, 0.012])
    g(x, name + "_position")[:, 2] -= 0.0014
    angle = x.new_tensor([[0.015, 0.0, 0.0]]).repeat(3, 1).requires_grad_()
    post = x.clone().requires_grad_()
    rotated = post.clone()
    g(rotated, name + "_rotation").copy_(matrix_to_six(_rotation_from_vector(angle)))
    assert mdp._pick(rotated).held.all()
    act = a[index].repeat(3, 1).requires_grad_()
    reward = mdp._task_reward(x, act, rotated, c[:3])
    ds, da, tilt = torch.autograd.grad(reward.sum(), (post, act, angle))
    assert (g(ds, name + "_position")[:, [0, 2]] < 0).all()
    assert (tilt[:, 0] < 0).all()
    assert (da[:, [0, 2]] < 0).all()
    # Avoid a diagonal descent into the outer rim. Centre first, then
    # descend nearly vertically inside the radial clearance.
    assert da[2, 2].abs() < 0.1 * da[2, 0].abs()
    assert da[0, 0].abs() < 0.1 * da[0, 2].abs()

    # A lifted cup with a predicted gap still needs a downward target.
    # No hard grasp or placement credit for the missed contact.
    g(x, name + "_position")[:, 0] += 0.009
    pick = mdp._pick(x)
    assert not (pick.held.bool() | pick.placed.bool()).any()
    lower = act.detach().clone()
    lower[:, 2] = -1
    assert (mdp._task_reward(x, lower, x, c[:3]) > mdp._task_reward(x, act, x, c[:3])).all()


@pytest.mark.parametrize(("index", "name"), [(0, "middle"), (4, "small")])
def test_aligned_closure_through_first_contact(mdp, index, name):
    s, c, _ = _chain(mdp)
    g = mdp.state.get
    contact = s[index : index + 1].clone()
    for receiver in task.CUPS[: task.CUPS.index(name)]:
        g(contact, receiver + "_position")[:, 0] += 0.2
    assert mdp._pick(contact).held.item()
    # Before the lift the unoccluded direction is up, even for a distant
    # receiver. A sideways command here would drag the cup.
    g(contact, name + "_position")[:, 2] -= 0.001
    table = g(contact, name + "_position")[:, 2]
    for i, receiver in enumerate(task.CUPS[: task.CUPS.index(name)]):
        g(contact, receiver + "_position")[:, 2] = table + i * task.NEST_DEPTH
    lift = torch.zeros(1, 7)
    lift[:, 2], lift[:, 6] = 1, -1
    across = lift.clone()
    across[:, 0], across[:, 2] = 1, 0
    assert mdp._task_reward(contact, lift, contact, c[:1]) > mdp._task_reward(
        contact, across, contact, c[:1]
    )
    pre = contact.clone()
    g(pre, "gripper_q").zero_()
    partial = contact.clone()
    g(partial, "gripper_q").mul_(0.5)
    scores = []
    for post in (pre, partial, contact):
        r, slope = command_slopes(mdp, pre, post, c[:1], (-0.5, 0.5))
        assert r[0] > r[1] and (slope < 0).all()
        scores.append(r[0])
    assert scores[0] < scores[1] < scores[2]
    # The wrist can swing just outside 3 mm during the first few
    # closing steps. Continue centring without interrupting the stroke.
    swing = partial.repeat(3, 1)
    g(swing, name + "_position")[:, 0] -= swing.new_tensor([0.0032, 0.0032, 0.009])
    g(swing, "gripper_target")[:, 0] = swing.new_tensor([0, 0.4, 0.4])
    pick = mdp._pick(swing)
    assert pick.aligned.tolist() == [False, True, False]
    assert not pick.held.any()
    # Keep the same preceding close action for both alternatives.
    stroke = swing[1].repeat(2, 1)
    a = torch.zeros(2, 7)
    a[:, 6] = a.new_tensor([-0.5, 0.5])
    a.requires_grad_()
    r = mdp._task_reward(stroke, a, stroke, c[:2])
    (slope,) = torch.autograd.grad(r.sum(), a)
    assert r[0] > r[1] and (slope[:, 6] < 0).all()

    # A modest retreat can still pinch the lip. Farther up the pads close
    # above the cup, even with a TCP less than 25 mm from the grasp.
    for axis, shift, useful in ((2, 0.006, True), (2, 0.016, False), (0, 0.018, False)):
        shifted = pre.clone()
        g(shifted, name + "_position")[:, axis] -= shift
        r, slope = command_slopes(mdp, shifted, shifted, c[:1], (-0.5, 0.5))
        assert bool(r[0] > r[1]) == useful
        assert bool((slope < 0).all()) == useful


def test_release_overshoot_and_stack_motion(mdp):
    s, c, _ = _chain(mdp)
    g = mdp.state.get
    for index, name in ((1, "middle"), (5, "small")):
        # Opening takes several ticks after the expert reaches its 2 mm
        # target. An offset of 2.45 mm still fits through the mouth.
        x = s[index].repeat(2, 1)
        for receiver in task.CUPS[: task.CUPS.index(name)]:
            g(x, receiver + "_position")[:, 0] += x.new_tensor([0.00245, 0.004])
        assert mdp._pick(x).placed.tolist() == [1, 0]
        _, slope = command_slopes(mdp, x[:1], x[:1], c[:1], (-0.5, 0.5))
        assert (slope > 0).all()

    stack = s[4].repeat(4, 1)
    g(stack, "middle_velocity")[:, 3] = 0.8
    g(stack, "middle_position")[1, 2] -= 0.002
    g(stack, "middle_position")[2, 0] += 0.006
    g(stack, "middle_position")[3, 2] -= 0.004
    pick = mdp._pick(stack)
    assert pick.second.tolist() == [True, True, False, False]
    assert pick.held[:2].all() and not pick.placed[:2].any()
    # The two lower cups can rock together during insertion.
    for name in ("large", "middle"):
        g(stack, name + "_rotation")[:1] = matrix_to_six(
            _rotation_from_vector(s.new_tensor([[0.20, 0.0, 0.0]]))
        )
    assert mdp._pick(stack[:1]).second.item()
    # The passive middle cup can move in the WM as the small one lifts.
    # Select the small cup while the base fits inside the tapered receiver,
    # but never accept a displaced stack as successful.
    moving = s[7].repeat(2, 1)
    g(moving, "middle_position")[:, 2] += 0.020
    g(moving, "middle_position")[:, 0] += moving.new_tensor([0.006, 0.012])
    assert mdp._pick(moving).second.tolist() == [True, False]
    assert not mdp._candidate(moving, c[:2]).any()


@pytest.mark.parametrize(("index", "name"), [(0, "middle"), (4, "small")])
def test_rim_contact_under_load(mdp, index, name):
    s, c, _ = _chain(mdp)
    x = s[index].repeat(4, 1)
    g = mdp.state.get
    # Swing the base 8 degrees about the pinched strip. A test against
    # the vertical through the base misses the real bilateral contact.
    turn = _rotation_from_vector(x.new_tensor([[0.0, 0.14, 0.0]]))
    centre = task.HEIGHT[name] - 0.5 * task.GRIP_DEPTH
    g(x, name + "_position")[:] += centre * (x.new_tensor([0, 0, 1]) - turn[:, :, 2])
    g(x, name + "_rotation")[:] = matrix_to_six(turn)
    g(x, "gripper_target")[:, 0] = 0.8
    g(x, "gripper_target")[1] = 0
    g(x, name + "_position")[2, 0] -= 0.015
    g(x, "gripper_q")[3] *= 2
    pick = mdp._pick(x)
    assert pick.distance[0] > 0.007
    assert pick.held.tolist() == [1, 0, 0, 0]
    assert not pick.placed.any()
    # A real eccentric grip can slide even under preload.
    delta = x.new_zeros(len(x), mdp.delta_dim)
    mdp.delta.get(delta, name + "_position")[:, 0] = 0.00035
    post = mdp.integrate(x, delta, g(x, "previous_action"), c[:4])
    torch.testing.assert_close(mdp.targets(x, post), delta, atol=1e-6, rtol=0)

    # Only the last fraction of a millimetre of the rim grazes a pad.
    # Let the jaws slide past instead of stopping them at the loaded width.
    g(x, name + "_position")[0, 2] -= 0.0117
    assert not mdp._pick(x).held[0]
    mdp.delta.get(delta, "gripper_q")[0] = g(x, "gripper_q")[0] * 0.3
    post = mdp.integrate(x, delta, g(x, "previous_action"), c[:4])
    torch.testing.assert_close(mdp.targets(x, post), delta, atol=1e-6, rtol=0)


@pytest.mark.parametrize(("index", "name"), [(0, "middle"), (4, "small")])
def test_predicted_pinch_stops_at_wall_and_releases(mdp, index, name):
    s, c, _ = _chain(mdp)
    g = mdp.state.get
    x = s[index].repeat(4, 1)
    # Predict a stroke through the wall, while centred, off axis, fully
    # open with an open command, and starting with an empty closed hand.
    joints = g(x, "gripper_q")
    closed = 2 * joints
    joints[:2] *= 0.85
    joints[2] = 0
    joints[3] = closed[3]
    g(x, name + "_position")[1, 0] += 0.035
    a = g(x, "previous_action").clone()
    a[2, 6] = 1
    delta = x.new_zeros(len(x), mdp.delta_dim)
    mdp.delta.get(delta, "gripper_q").copy_(closed - joints)
    mdp.delta.get(delta, "gripper_dq").fill_(0.5)
    post = mdp.integrate(x, delta, a, c[:4])
    lo, hi = mdp.held_band[name]
    width = mdp.gripper.opening(mdp._hand(post))
    assert lo <= width[0] <= hi and (width[1:] < lo).all()
    assert mdp._pick(post).held.tolist() == [1, 0, 0, 0]
    assert g(post, "gripper_dq")[0].eq(0).all()
    torch.testing.assert_close(g(post, "gripper_q")[1:], closed[1:])

    # Constrain drift in free flight, but preserve release, genuine
    # separation, and sliding against the rim of the receiver.
    x = s[index].repeat(4, 1)
    g(x, "gripper_target").fill_(0.8)
    for receiver in task.CUPS[: task.CUPS.index(name)]:
        g(x, receiver + "_position")[3] += x.new_tensor([0.01, 0.0, 0.04])
    assert mdp._pick(x).held.all()
    delta = x.new_zeros(len(x), mdp.delta_dim)
    shifts = x.new_tensor([0.001, 0.001, 0.015, 0.0006])
    mdp.delta.get(delta, name + "_position")[:, 0] = shifts
    a = g(x, "previous_action").clone()
    a[1, 6] = 1
    post = mdp.integrate(x, delta, a, c[:4])
    shift = g(post, name + "_position") - g(x, name + "_position")
    shifts[0] = 0.0001
    torch.testing.assert_close(shift[:, 0], shifts, atol=1e-6, rtol=0)


@pytest.mark.parametrize(("index", "name"), [(0, "middle"), (4, "small")])
def test_lift_handoff_and_pick_stability(mdp, index, name):
    s, c, _ = _chain(mdp)
    x = s[index].repeat(3, 1)
    g = mdp.state.get
    # The controller settles just short of the requested height. The
    # lateral gradient must be present on both sides of the hover plane.
    for receiver in task.CUPS[: task.CUPS.index(name)]:
        p = g(x, receiver + "_position")
        p[:, 0] += 0.15
        p[:, 2] += x.new_tensor([0.0003, -0.0003, 0.05])
    act = g(x, "previous_action").clone().requires_grad_()
    r = mdp._task_reward(x, act, x, c[:3])
    (grad,) = torch.autograd.grad(r.sum(), act)
    assert (grad[:2, 0] > 0).all() and grad[2, 0] == 0 and grad[2, 2] > 0

    # Compare the old actor's withdrawal and wrist roll with a quiet
    # aligned closure, without letting the WM move the endpoints.
    g(x, "gripper_q").zero_()
    act = act.detach()
    act[1, 2] = 0.3
    act[2, 3] = 0.3
    act.requires_grad_()
    r = mdp._task_reward(x, act, x, c[:3])
    (grad,) = torch.autograd.grad(r.sum(), act)
    assert (r[0] > r[1:]).all()
    assert grad[1, 2] < 0 and grad[2, 3] < 0 and (grad[:, 6] < 0).all()


def test_candidate_and_streak(mdp):
    s, c, a = _chain(mdp)
    g = mdp.state.get
    s, c, a = s[-1:].clone(), c[-1:], a[-1:]
    for name in task.CUPS:
        moving = s.repeat(4, 1)
        v = g(moving, name + "_velocity")
        v[0, 0], v[1, 3] = 0.011, 0.11
        v[2, 0], v[3, 3] = 0.031, 0.51
        assert not mdp._candidate(moving, c).any()
    rewards = []
    for i in range(11):
        post = mdp.integrate(s, torch.zeros(1, mdp.delta_dim), a, c)
        reward, done = mdp.reward(s, a, post, c)
        assert done.item() == (i >= 9) and g(post, "success_count").item() == i + 1
        rewards.append(reward.item())
        s = post
    assert rewards[9] - rewards[8] == pytest.approx(10)
    assert rewards[10] == pytest.approx(rewards[8])


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("smoke")
    cfg = make_train_env_cfg("cup_stack", 4)
    assert (cfg.sim.nconmax, cfg.sim.njmax) == CONTACT_CAPACITY
    assert cfg.sim.contact_sensor_maxmatch == task.TASK.nconmax
    assert cfg.terminations["object_fell"].params["entity_name"] == task.CUPS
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
        assert (env.sim.mj_data.ncon, env.sim.mj_data.nefc) == (0, 14)
        env.sim.reset()
        env.sim.step()
        assert not env.sim.wp_data.overflow.numpy().any()
        adapter = KukaAdapter(env)

        def build():
            return SuperMimicRunner(
                env=env,
                adapter=adapter,
                output=tmp_path,
                task="cup_stack",
                config=config,
                run_config=run,
                logger="none",
            )

        with closing(build()) as source:
            s, c = adapter.read()
            mdp = adapter.mdp
            for field in ("body_mass", "body_inertia", "body_ipos"):
                cups = mdp.context.get(c, field).reshape(4, 10, -1)[:, :3]
                assert cups.std(0).gt(0).all()
            friction = mdp.context.get(c, "geom_friction").reshape(4, 97, 3)[:, 12:-1]
            assert friction.shape[1] == 84 and friction[..., 0].std(0).gt(0).all()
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
            assert policy.config["frame_dim"] == 78 and policy.config.get("extra_dim", 0) == 0
            obs = restored.observations
            for _ in range(2):
                s, c = adapter.read()
                tcp, wrist = IiwaKinematics.tcp_pose(mdp.state.get(s, "arm_q"))
                raw, _ = policy.act(obs["actor"][0, -78:], tcp[0], quat_from_matrix(wrist)[0])
                torch.testing.assert_close(
                    raw, restored.agent.policy(obs["actor"][:1])[0], atol=1e-6, rtol=0
                )
                obs = env.step(torch.zeros(4, 7))[0]

    return checkpoint


def test_runner_restore_and_export(checkpoint):
    assert checkpoint.is_file()


def _expert_trace(env, categories):
    adapter = KukaAdapter(env)
    mdp = adapter.mdp
    frames = []

    def observe(env):
        # The recorder has already invoked the native predicate for this step.
        native = adapter.native_candidate.clone()
        touch = torch.stack([robot_touches(env, name) for name in task.CUPS]).any(0)
        frames.append((native, touch, adapter.read()[0]))
        return native

    rows, outcomes, retry, _ = _episode_batch(
        env, replace(task.TASK, success=observe), categories, list(range(4))
    )
    assert not retry and outcomes["success"] == 4, outcomes
    native, touch, states = (torch.stack(x) for x in zip(*frames, strict=True))
    streak = native.unfold(0, 10, 1).all(-1)
    assert streak.any(0).all()
    end = streak.int().argmax(0) + 10
    active = torch.arange(len(frames))[:, None] < end
    candidate = mdp._candidate(states.flatten(0, 1), None).view_as(native).bool()
    print(
        "active frames, positives, recalled, contacts, contact FP, extras",
        active.sum(),
        native[active].sum(),
        candidate[active & native].sum(),
        touch[active].sum(),
        candidate[active & touch].sum(),
        candidate[active & ~native].sum(),
    )
    assert touch[active].any() and candidate[active & native].all() and not candidate[touch].any()
    for name in ("middle", "small"):
        row = rows[f"release_{name}"]
        state = states[row["step"] - 1, row["seed"]]
        pick = mdp._pick(state)
        assert pick.held.all() and pick.placed.all()
        assert (pick.second == (name == "small")).all()
        print(name, "opening mm", mdp.gripper.opening(mdp._hand(state)) * 1000)
    return rows


@pytest.fixture(scope="module")
@torch.no_grad()
def bank(tmp_path_factory):
    categories = categories_for("cup_stack")
    assert list(categories) == [
        "approach_middle",
        "pre_grasp_middle",
        "over_large",
        "middle_nested",
        "pre_grasp_small",
        "over_middle",
        "release_small",
        "small_released",
        "grasped_middle",
        "grasped_small",
        "lowering_small",
        "lowering_middle",
        "release_middle",
        "lifted_middle",
        "lifted_small",
        "approach_small",
    ]
    seeds = list(range(4))
    with closing(make_env(task.TASK, num_envs=4, device="cpu")) as env:
        env.cfg.auto_reset = False
        rows = _expert_trace(env, categories)

        def steps(name):
            row = rows[name]
            return row["step"][row["seed"].argsort()]

        for cup, receiver in (("middle", "large"), ("small", "middle")):
            closed = steps(f"grasped_{cup}")
            assert (closed - steps(f"pre_grasp_{cup}") == 14).all()
            lifted = steps(f"lifted_{cup}")
            hover = steps(f"over_{receiver}")
            assert ((closed < lifted) & (lifted < hover)).all()
            lower = steps(f"lowering_{cup}")
            for span in (lower - hover, steps(f"release_{cup}") - lower):
                assert ((span > 0) & (span <= SuperMimicConfig().horizon)).all()
        assert (steps("middle_nested") < steps("approach_small")).all()
        assert (steps("approach_small") < steps("pre_grasp_small")).all()
        # The latest landing in the expert trace is one horizon after release.
        assert (steps("small_released") - steps("release_small") == 16).all()
        for name in categories:
            fields = rows[name]
            assert sorted(fields["seed"].tolist()) == seeds
            report = validate_detailed(env, fields, name)
            assert report["accepted"].all(), (name, report)
        meta = dict(controller="imp", physics_dt=env.physics_dt, policy_dt=env.step_dt, seeds=seeds)
    path = tmp_path_factory.mktemp("resets") / "bank.pt"
    torch.save(dict(task="cup_stack", categories=list(categories), states=rows, meta=meta), path)
    return path


@torch.no_grad()
def test_expert_holds_and_terminal_steps(bank):
    seeds = list(range(4))
    for category, limit in ((7, 26), (8, 16)):
        cfg = make_train_env_cfg(
            "cup_stack", 4, bank, play=True, forced_category=category, episode_seeds=seeds
        )
        with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
            env.reset()
            steps = torch.zeros(4, dtype=torch.long)
            action = torch.zeros(4, 7)
            action[:, 6] = 1
            for i in range(1, limit + 1):
                _, r, term, trunc, _ = env.step(action)
                win = env.termination_manager.get_term("success")
                assert not ((term & ~win) | trunc).any()
                assert (r[win] > 9).all()
                steps[(steps == 0) & win] = i
                if steps.all():
                    break
            print("category", category, "success steps", steps)
            assert (steps >= 10).all()
            if category == 8:
                env.reset()
                _scan_contacts(env)


def _scan_contacts(env):
    # Translate the seated, stationary stack up through both fingers. All
    # non-contact success conditions must remain true throughout the scan.
    adapter = KukaAdapter(env)
    mdp = adapter.mdp
    qpos = env.sim.data.qpos
    base = qpos[:].clone()
    cases = []
    for k in range(41):
        for name in task.CUPS:
            j = adapter.binding.joints[name][0] + 2
            qpos[:, j] = base[:, j] + k * 0.0005
        env.sim.forward()
        env.sim.sense()
        for name in task.CUPS:
            env.scene["robot_" + name].reset()
        state, context = adapter.read()
        margins = mdp.candidate_margins(state, context)
        released = margins.pop("released")
        assert all((x >= 0).all() for x in margins.values())
        touch = torch.stack([robot_touches(env, n) for n in task.CUPS]).any(0)
        cases.append((touch, released > 0))
    contacts, accepted = (torch.cat(x) for x in zip(*cases, strict=True))
    print(
        "scan contacts, FP, clear, accepted",
        contacts.sum(),
        accepted[contacts].sum(),
        (~contacts).sum(),
        accepted[~contacts].sum(),
    )
    assert contacts.any() and accepted.any() and not accepted[contacts].any()


def test_eval_policy(checkpoint, bank, tmp_path):
    output = tmp_path / "eval.json"
    main(
        [
            "eval",
            "policy",
            "--task",
            "cup_stack",
            "--checkpoint",
            str(checkpoint),
            "--bank",
            str(bank),
            "--episodes-per-category",
            "1",
            "--clab-seeds",
            "0",
            "--num-envs",
            str(1 + len(categories_for("cup_stack"))),
            "--device",
            "cpu",
            "--cuda-graph-mode",
            "auto",
            "--output",
            str(output),
        ]
    )
    report = json.loads(output.read_text())["held_out"]
    assert list(report) == ["full_task", *categories_for("cup_stack")]
    assert all(row["episodes"] == 1 and not row["nonfinite"] for row in report.values())
