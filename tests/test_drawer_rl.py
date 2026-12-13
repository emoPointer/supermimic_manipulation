"""Exercise Drawer rollout geometry, physical milestones and policy inputs on CPU.

Run with CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 and
`uv run pytest -q tests/test_drawer_rl.py`. Positions and slide travel use metres
in iiwa_link_0, rotations use radians, and a tick is 50 ms.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.cell import names
from clab.cell.control import POLICY_DT, imp_action_cfg
from clab.cell.robot import robot_spec
from clab.env.make import reset_episodes
from clab.env.task import rotation_z
from clab.expert import top_down
from clab.rl.control import TrainImpActionCfg
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.kinematics import GripperKinematics, IiwaKinematics
from clab.rl.kuka_mdp import Fields, matrix_to_six
from clab.rl.tasks.drawer import geometry
from clab.rl.tasks.drawer.mdp import DrawerMDP, advance_process
from clab.tasks import load_task
from clab.tasks.drawer import task as native


@pytest.fixture(scope="module")
def mdp():
    return DrawerMDP(
        GripperKinematics(robot_spec(actuation="torque").compile(), prefix=""),
        Fields((("fixture_position", 3), ("fixture_rotation", 6))),
        action_cfg=imp_action_cfg(input_mode="relative", dtype=torch.float32),
    )


def _states(mdp, n):
    state = torch.zeros(n, mdp.state_dim)
    context = torch.zeros(n, mdp.context_dim)
    g, h = mdp.state.get, mdp.context.get
    q = torch.tensor(names.HOME_POSE_DEG).deg2rad().expand(n, -1)
    p, rot = IiwaKinematics.tcp_pose(q)
    g(state, "arm_q").copy_(q)
    g(state, "q_des").copy_(q)
    g(state, "setpoint_position").copy_(p)
    g(state, "setpoint_rotation").copy_(matrix_to_six(rot))
    g(state, "object_rotation").copy_(matrix_to_six(torch.eye(3)))
    g(state, "slide_q").fill_(native.INITIAL_SLIDE)
    h(context, "fixture_rotation").copy_(matrix_to_six(torch.eye(3)))
    h(context, "fixture_position").copy_(p + p.new_tensor((0.4, 0.0, -0.04)))
    return state, context


def test_process_matches_every_native_milestone_and_failure():
    from clab.rl.tasks.drawer.binding import _FixedProcess

    # First lane succeeds. Three lanes lose the pod at different stages. Another
    # closes without contacting the panel, and the last starts the release streak twice.
    n = 6
    reference = native.Process(n, "cpu")
    fixed = _FixedProcess(n, "cpu")
    reference.reset(torch.arange(n), torch.full((n,), 0.023))
    fixed.reset(torch.arange(n), torch.full((n,), 0.023))
    data_ptrs = {key: column.data_ptr() for key, column in vars(fixed).items()}
    analytic = {name: value.float().clone() for name, value in vars(reference).items()}
    ticks = 0

    def advance(*, height=0.023, grasp=True, inside=False, contact=False, slide=0.13):
        nonlocal analytic, ticks
        args = dict(
            slide=torch.as_tensor(slide).expand(n),
            pod_z=torch.as_tensor(height).expand(n),
            grasped=torch.as_tensor(grasp).expand(n),
            inside=torch.as_tensor(inside).expand(n),
            contact=torch.as_tensor(contact).expand(n),
        )
        ordered = reference.update(**args)
        assert torch.equal(fixed.update(**args), ordered)
        analytic = advance_process(analytic, **{key: value.float() for key, value in args.items()})
        ticks += 1
        for name, actual in analytic.items():
            torch.testing.assert_close(
                actual.float(), getattr(reference, name).float(), atol=0, rtol=0
            )
            torch.testing.assert_close(
                getattr(fixed, name), getattr(reference, name), atol=0, rtol=0
            )
            assert getattr(fixed, name).data_ptr() == data_ptrs[name]

    for _ in range(native.GRASP_STEPS):
        advance()
    advance(height=0.075, grasp=[True, False, True, True, True, True])
    assert reference.stage.tolist() == [1, 0, 1, 1, 1, 1]
    for _ in range(native.RELEASE_STEPS - 1):
        advance(grasp=False, inside=[True, True, False, True, True, True])
    advance(grasp=[False, False, False, False, False, True], inside=True)
    assert reference.stage.tolist() == [2, 0, 1, 2, 2, 1]
    for _ in range(native.RELEASE_STEPS):
        advance(grasp=False, inside=[True, True, True, False, True, True])
    advance(grasp=False, inside=True, contact=[True, True, True, True, False, True], slide=0.125)
    advance(grasp=False, inside=True, slide=0.025)
    assert reference.stage.tolist() == [3, 0, 1, 2, 2, 3]
    assert reference.failed.tolist() == [False, True, True, True, False, False]
    assert ticks == native.GRASP_STEPS + 2 * native.RELEASE_STEPS + 3


def test_pod_opening_boundaries_and_grasp_gradient():
    local = torch.tensor(
        [
            (0.0, 0.0, 0.059),
            (0.08, 0, 0),
            (0, -0.08, 0),
            (0.0, 0.0, 0.06),
            (0.0, 0.0, 0.15),
        ]
    )
    over, inside = geometry.pod_regions(local, torch.zeros(len(local)))
    assert over.tolist() == [1, 0, 0, 1, 1]
    assert inside.tolist() == [1, 0, 0, 0, 0]

    # Four pad centres as two opposed jaws, 2 mm tall either side of their midplane.
    pads = torch.tensor(
        [(0, -0.025, 0.002), (0, -0.025, -0.002), (0, 0.025, 0.002), (0, 0.025, -0.002)]
    ).expand(5, -1, -1)
    low, high = geometry.HELD_BAND
    opening = torch.tensor(
        [high - 0.0001, high + 0.004, 0.030, 0, (low + high) / 2], requires_grad=True
    )
    pod = torch.zeros(5, 3)
    # Still between the jaws and within grasp_radius, but only one jaw reaches the pod.
    pod[-1, 1] = 0.012
    pad_rot = torch.eye(3).expand(5, 4, 3, 3)
    pad_half = torch.tensor((0.008, 0.003, 0.005)).expand(4, -1)
    grasp, between = geometry.pod_grasp(
        pod, torch.eye(3).expand(5, -1, -1), (pads, pad_rot, pad_half), opening
    )
    assert grasp.tolist() == [1, 0, 1, 0, 0]
    assert between.all()
    (grad,) = torch.autograd.grad(grasp.sum(), opening)
    assert torch.isfinite(grad).all()
    assert grad[0] < 0 and grad[1] < 0 and grad[2] == 0 and grad[3] > 0


def test_native_final_candidate_and_consecutive_hold(mdp):
    s, c = _states(mdp, 8)
    g = mdp.state.get
    slide = g(s, "slide_q")
    slide.fill_(0.02)
    slide[1] = native.CLOSED  # Native final comparison is strict.
    g(s, "slide_dq")[2] = -0.0301
    g(s, "slide_dq")[7] = -0.03  # Imagined speed limits are inclusive.
    g(s, "object_velocity")[3, 0] = 0.0301
    g(s, "object_velocity")[4, 3] = 0.501
    g(s, "object_velocity")[7, 0] = 0.03
    g(s, "object_velocity")[7, 3] = 0.5
    g(s, "object_position").copy_(mdp.context.get(c, "fixture_position"))
    g(s, "object_position")[:, 0] += slide[:, 0]
    g(s, "object_position")[:, 2] += 0.029
    g(s, "stage").fill_(3)
    g(s, "failed")[5] = 1
    g(s, "stage")[6] = 2
    assert mdp._candidate(s, c).tolist() == [1, 0, 0, 0, 0, 0, 0, 1]

    s, c = s[:1].clone(), c[:1]
    a = torch.zeros(1, 7)
    delta = torch.zeros(1, mdp.delta_dim)
    for expected in (1, 2, 0, *range(1, 11)):
        g(s, "slide_dq").fill_(0.04 if expected == 0 else 0.0)
        post = mdp.integrate(s, delta, a, c)
        reward, terminal = mdp.reward(s, a, post, c)
        assert g(post, "success_count").item() == expected
        assert terminal.item() == (expected == 10)
        if expected == 9:
            reward_nine = reward.item()
        if expected == 10:
            assert reward.item() - reward_nine == pytest.approx(10.0)
        s = post


def test_positive_knob_gap_needs_no_extra_margin_in_imagination(mdp):
    s, c = _states(mdp, 2)
    g = mdp.state.get
    g(s, "stage").fill_(3)
    g(s, "slide_q").zero_()
    fixture = mdp.context.get(c, "fixture_position")
    g(s, "object_position").copy_(fixture + s.new_tensor([0, 0, 0.029]))
    end = mdp._endpoint(s, c, IiwaKinematics.frames(g(s, "arm_q")))
    gap = s.new_tensor([0.000026, -0.0001])
    centres = fixture + s.new_tensor([native.FRONT + 0.01, 0, native.PUSH_Z])
    centres[:, 0] += gap
    boxes = centres[:, None], end.fixture_rotation[:, None], s.new_full((1, 3), 0.01)
    args = boxes, end.pod, end.pod_rotation, fixture, end.fixture_rotation, end.slide
    torch.testing.assert_close(geometry.hand_clearance(*args), gap - 0.001, atol=1e-7, rtol=0)
    torch.testing.assert_close(
        geometry.hand_clearance(*args, margin=mdp.clearance_margin), gap, atol=1e-7, rtol=0
    )
    assert mdp._final(s, replace(end, hand_boxes=boxes)).tolist() == [1, 0]


def test_pod_and_slide_deltas_are_learned_but_process_is_analytic(mdp):
    s, c = _states(mdp, 2)
    a = torch.zeros(2, 7)
    g, d = mdp.state.get, mdp.delta.get
    for field, width in (
        ("object_position", 3),
        ("object_rotation", 3),
        ("object_velocity", 6),
        ("slide_q", 1),
        ("slide_dq", 1),
    ):
        assert mdp.delta.widths[field] == width
    process_fields = vars(native.Process(1, "cpu")).keys()
    assert set(process_fields).isdisjoint(mdp.delta.widths)
    assert set(process_fields).isdisjoint(mdp.input.widths)
    delta = torch.zeros(2, mdp.delta_dim)
    d(delta, "object_rotation")[:, 0] = 0.3
    d(delta, "object_position").fill_(0.01)
    d(delta, "object_velocity").fill_(0.02)
    d(delta, "slide_q").fill_(-0.015)
    d(delta, "slide_dq").fill_(-0.1)
    features, cmd, tendon = mdp.command_inputs(s, a, c)
    assert features.shape == (2, mdp.input_dim)
    post = mdp.integrate_command(s, delta, a, cmd, tendon)
    torch.testing.assert_close(mdp.targets(s, post), delta, atol=1e-6, rtol=0)
    for field in process_fields:
        torch.testing.assert_close(g(s, field), g(post, field), rtol=0, atol=0)


def test_stage_reward_gradient_signs(mdp, record_property):
    # Rows are open-hand approach, held lift, held carry outside/opening, and contact push.
    s, c = _states(mdp, 5)
    g, h = mdp.state.get, mdp.context.get
    q = g(s, "arm_q")
    tcp, _ = IiwaKinematics.tcp_pose(q)
    hinges = g(s, "gripper_q")
    hinges[1:4] = s.new_tensor((0.37, 0.0, 0.37, -0.37) * 2)
    hand = mdp.gripper(q, hinges)
    jaw_midpoint = hand.geom_position[:, list(mdp.gripper.pad_box_indices)].mean(1)
    g(s, "object_position").copy_(jaw_midpoint)
    g(s, "object_position")[0] = tcp[0] + s.new_tensor((0.3, 0.0, 0.0))
    g(s, "pod_z0").copy_(g(s, "object_position")[:, 2:3] - 0.02)
    g(s, "confirmed")[1] = 1
    g(s, "stage")[:, 0] = s.new_tensor([0, 0, 1, 1, 2])
    # The held pod is in the drawer for row 3, and its centre is under the opening.
    h(c, "fixture_position")[3] = jaw_midpoint[3] - s.new_tensor((native.INITIAL_SLIDE, 0, 0.035))
    # Target just beyond the hand in +x: reducing the slide improves both
    # the panel reach and closed-slide progress.
    h(c, "fixture_position")[4] = tcp[4] - s.new_tensor(
        (native.INITIAL_SLIDE + native.PARTS["drawer"]["front_x"] + 0.02 - 0.04, 0, native.PUSH_Z)
    )
    g(s, "object_position")[4] = h(c, "fixture_position")[4] + s.new_tensor(
        (native.INITIAL_SLIDE, 0, 0.03)
    )
    a = torch.zeros(5, 7, requires_grad=True)
    delta = torch.zeros(5, mdp.delta_dim, requires_grad=True)
    _, command, tendon = mdp.command_inputs(s, a, c)
    obs = torch.zeros(5, mdp.obs_dim)
    post, reward, _, history = mdp.imagine_endpoint(s, a, c, obs, delta, command, tendon)
    assert torch.isfinite(post).all() and torch.isfinite(history).all()
    ddelta, draw = torch.autograd.grad(reward.sum(), (delta, a))
    assert torch.isfinite(ddelta).all() and torch.isfinite(draw).all()
    # Moving the distant pod nearer improves the reach; continuing to lift
    # a held pod improves lift progress; closing the slide improves push progress.
    dpos = mdp.delta.get(ddelta, "object_position")
    dslide = mdp.delta.get(ddelta, "slide_q")[4, 0]
    assert dpos[0, 0] < 0 and dpos[1, 2] > 0 and dslide < 0
    assert draw[1, 6] < 0 and draw[2, 6] < 0 and draw[3, 6] > 0
    record_property(
        "reach_lift_push_gradients",
        [dpos[0, 0].item(), dpos[1, 2].item(), dslide.item()],
    )
    record_property("lift_carry_release_action_gradients", draw[1:4, 6].tolist())


def test_delayed_release_penalizes_the_applied_command(mdp):
    cfg = TrainImpActionCfg(**vars(mdp.cfg), latency_steps=(1,))
    delayed = DrawerMDP(mdp.gripper, mdp.context, action_cfg=cfg)
    state, context = _states(delayed, 2)
    g = delayed.state.get
    delayed.context.get(context, "latency").fill_(1)
    hinges = g(state, "gripper_q")
    hinges[:] = state.new_tensor((0.37, 0.0, 0.37, -0.37) * 2)
    hand = delayed.gripper(g(state, "arm_q"), hinges)
    g(state, "object_position").copy_(hand.geom_position[:, list(delayed.gripper.pad_box_indices)].mean(1))
    g(state, "stage").fill_(1)
    # Both rows hold the pod outside the tray. Only row zero's queued command opens.
    pending = g(state, "previous_action")
    pending[:, 6] = state.new_tensor((1.0, -1.0))
    issued = -pending
    _, command, tendon = delayed.command_inputs(state, issued, context)
    post, reward, _, history = delayed.imagine_endpoint(
        state, issued, context, state.new_zeros(2, delayed.obs_dim),
        state.new_zeros(2, delayed.delta_dim), command, tendon,
    )
    reference, _ = delayed.reward(state, issued, post, context)
    torch.testing.assert_close(reward, reference, atol=1e-6, rtol=0)
    assert (reward[1] - reward[0]).item() == pytest.approx(0.05 * delayed.outside_release_penalty)
    latest_frame = history[:, -delayed.frame_dim:]
    torch.testing.assert_close(latest_frame[:, 9:16], issued, atol=0, rtol=0)


def test_release_reset_preserves_bank_order_and_requires_a_live_release(monkeypatch):
    from clab.rl.reset_categories import Category
    from clab.rl.tasks.drawer import binding

    categories = binding.RESET_CATEGORIES
    assert list(categories) == [
        "grasped_on_table", "grasped_in_air", "held_above_open_drawer",
        "released_in_open_drawer", "partly_closed", "approach", "pre_grasp",
        "lowering_into_open_drawer", "releasing_in_open_drawer", "closing_on_table",
    ]
    assert categories["lowering_into_open_drawer"] == Category(
        "place_lower", "held_over_opening", midpoint=True
    )
    release = categories["releasing_in_open_drawer"]
    assert release == Category("place_lower", "releasing_inside", after_steps=2)

    # The ten-step hold spans both bilateral contact and the first free samples.
    n = 7
    pod = torch.tensor([[native.INITIAL_SLIDE, 0.0, 0.036]]).repeat(n, 1)
    pod[3, 2] = 0.08
    pads = pod[:, None, :].repeat(1, 4, 1)
    pads[:, :2, 1] -= 0.02
    pads[:, 2:, 1] += 0.02
    env = SimpleNamespace(
        extras={}, num_envs=n, device="cpu",
        scene={"pod": SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pod))},
        sim=SimpleNamespace(data=SimpleNamespace(geom_xpos=pads)),
    )
    arm = SimpleNamespace(_gripper_goal=torch.zeros(n, 1), cfg=SimpleNamespace(gripper_open=0.0))
    arm._gripper_goal[6] = 0.8
    monkeypatch.setattr(binding, "arm_term", lambda env: arm)
    monkeypatch.setattr(native, "_pod_in_housing", lambda env: (pod, pod[:, 0]))
    proc = native.process(env)
    proc.stage.fill_(1)
    proc.confirmed.fill_(True)
    proc.release_count[1] = 1
    proc.failed[4] = True
    proc.stage[5] = 2
    contacts = SimpleNamespace(pad_ids=[0, 1, 2, 3], touches=torch.tensor([3, 0, 0, 3, 3, 3, 3]))
    ok = binding.category_ok(env, release, contacts, pod)
    assert ok.tolist() == [True, True, False, False, False, False, False]


def test_closing_reset_requires_partial_stroke_then_confirmed_contact(monkeypatch):
    from clab.env.make import success_steps
    from clab.rl.reset_categories import Category
    from clab.rl.tasks.drawer import binding

    closing = binding.RESET_CATEGORIES["closing_on_table"]
    assert closing == Category("pick_descend", "closing_on_table", after_steps=10)
    n = 8
    pod = torch.tensor([[0.4, 0.0, 0.023]]).repeat(n, 1)
    pads = pod[:, None].repeat(1, 4, 1)
    pads[:, :2, 1] -= 0.03
    pads[:, 2:, 1] += 0.03
    pads[4, :, 1] += 0.08
    env = SimpleNamespace(
        extras={}, num_envs=n, device="cpu", episode_length_buf=torch.zeros(n, dtype=torch.long),
        scene={"pod": SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pod))},
        sim=SimpleNamespace(data=SimpleNamespace(geom_xpos=pads)),
    )
    arm = SimpleNamespace(
        _gripper_goal=torch.full((n, 1), 0.8), _gripper_target=torch.full((n, 1), 0.4),
        cfg=SimpleNamespace(gripper_open=0.0, gripper_closed=0.8),
    )
    arm._gripper_goal[1] = 0.0
    arm._gripper_target[2] = 0.0
    arm._gripper_target[3] = 0.8
    monkeypatch.setattr(binding, "arm_term", lambda env: arm)
    monkeypatch.setattr(native, "_pod_in_housing", lambda env: (pod, pod[:, 0]))
    proc = native.process(env)
    proc.pod_z0.copy_(pod[:, 2])
    proc.failed[5] = True
    proc.grasp_count[6] = 1
    start = pod.clone()
    start[7, 0] += 0.006
    contacts = SimpleNamespace(pad_ids=[0, 1, 2, 3], touches=torch.zeros(n, dtype=torch.long))

    def valid():
        return binding.category_ok(env, closing, contacts, start)

    assert valid().tolist() == [True] + [False] * 7
    env.episode_length_buf.fill_(success_steps() - 1)
    assert valid()[0]
    env.episode_length_buf.add_(1)
    contacts.touches.fill_(3)
    assert not valid()[0]
    proc.confirmed.fill_(True)
    proc.grasp_count.fill_(native.GRASP_STEPS)
    assert valid()[0]
    contacts.touches[0] = 1
    assert not valid()[0]


def test_native_frame_and_exactly_one_predicate_call(record_property):
    from clab.rl.tasks.drawer.binding import RESET_CATEGORIES, DrawerAdapter

    cfg = make_train_env_cfg("drawer", 2, play=True, episode_seeds=[17, 53])
    real = cfg.terminations["success"].params["predicate"]
    calls = []

    def counted(env):
        calls.append(env.common_step_counter)
        return real(env)

    cfg.terminations["success"].params["predicate"] = counted
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        reset_episodes(env, [17, 53])
        adapter = DrawerAdapter(env)
        expert = load_task("drawer").expert(env)
        phases = [p.name for p in expert.phases]
        assert all(spec.phase in phases for spec in RESET_CATEGORIES.values())
        approach = RESET_CATEGORIES["approach"]
        assert phases[phases.index(approach.phase) + 1] == approach.alternate_midpoint
        assert adapter.mdp.critic_state_dim == adapter.mdp.state.slices["clock"].start

        pod, fixture = env.scene["pod"].data, env.scene["drawer"].data
        fixture_r = matrix_from_quat(fixture.root_link_quat_w)
        grasp, grasp_r = geometry.drawer_grasp_pose(pod.root_link_pos_w, fixture_r)
        native_grasp, native_yaw = native.grasp(expert.ctx)
        torch.testing.assert_close(grasp, native_grasp, atol=1e-6, rtol=0)
        torch.testing.assert_close(grasp_r, top_down(native_yaw), atol=1e-6, rtol=0)
        local, slide = native._pod_in_housing(env)
        torch.testing.assert_close(
            geometry.housing_local(pod.root_link_pos_w, fixture.root_link_pos_w, fixture_r),
            local,
            atol=1e-6,
            rtol=0,
        )
        torch.testing.assert_close(
            geometry.drawer_goal(fixture.root_link_pos_w, fixture_r, slide),
            native.goal(expert.ctx),
            atol=1e-6,
            rtol=0,
        )

        assert calls == []
        maximum = 0.0
        action = torch.zeros(2, 7)
        action[0, 0] = 0.5
        action[1, 4] = -0.3
        action[1, 6] = -1
        for _ in range(3):
            obs, *_ = env.step(action)
            state, context = adapter.read(obs)
            frame = adapter.mdp.observe(state, context)
            maximum = max(maximum, (frame - obs["actor"][:, -frame.shape[-1] :]).abs().max().item())
            assert obs["critic"].shape[-1] == adapter.mdp.critic_dim
            torch.testing.assert_close(
                adapter.mdp.critic_features(state, context, obs["actor"]),
                obs["critic"],
                atol=0,
                rtol=0,
            )
            adapter.candidate_comparison(adapter.post_step(), context)
            env.reward_manager.compute(env.step_dt)
            env.observation_manager.compute(update_history=False)
        assert len(calls) == len(set(calls)) == 3
        assert maximum <= 1e-5
        record_property("max_actor_error", maximum)
    finally:
        env.close()


def test_extreme_actions_bound_only_actor_and_critic_history(record_property):
    from clab.rl.tasks.drawer.binding import DrawerAdapter

    cfg = make_train_env_cfg("drawer", 2, play=True, episode_seeds=[17, 53])
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        reset_episodes(env, [17, 53])
        adapter = DrawerAdapter(env)
        mdp = adapter.mdp
        raw = torch.tensor([20.0, -15, 0.5, -0.25, 0, 2, 34])
        action = torch.stack((raw, -raw))
        bounded = torch.tensor([1.0, -1, 0.5, -0.25, 0, 1, 3])
        expected = torch.stack((bounded, -bounded))
        obs, *_ = env.step(action.clone())
        s, c = adapter.read(obs)
        actor = obs["actor"]
        frame_error, _ = adapter.observation_errors(s, c, actor)
        assert frame_error <= 1e-5
        record_property("extreme_frame_error", frame_error.item())
        assert torch.equal(actor[:, -mdp.frame_dim :][:, 9:16], expected)
        assert torch.equal(mdp.observe(s, c)[:, 9:16], expected)
        critic = mdp.critic_features(s, c, actor)
        assert torch.equal(critic, obs["critic"])
        assert torch.equal(critic[:, mdp.state.slices["previous_action"]], expected)
        assert torch.equal(mdp.state.get(s, "previous_action"), action)

        cost = mdp.action_bound_cost(action.requires_grad_())
        (grad,) = torch.autograd.grad(cost.sum(), action)
        excess = action.detach() - expected
        torch.testing.assert_close(cost, 0.0025 * excess.square().sum(-1))
        torch.testing.assert_close(grad, 0.005 * excess)
    finally:
        env.close()


def test_post_release_reset_has_identical_actor_and_critic_inputs():
    from clab.env.task import write_state
    from clab.rl.tasks.drawer.binding import DrawerAdapter, capture_process, restore_process

    cfg = make_train_env_cfg("drawer", 2, play=True, episode_seeds=[53, 53])
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        ids = torch.arange(2)
        reset_episodes(env, [53, 53])
        fixture = env.scene["drawer"].data
        slide = fixture.joint_pos[:, 0]
        local = torch.stack((slide, torch.zeros_like(slide), torch.full_like(slide, 0.035)), -1)
        pos = fixture.root_link_pos_w + (
            matrix_from_quat(fixture.root_link_quat_w) @ local.unsqueeze(-1)
        ).squeeze(-1)
        write_state(env, "pod", ids, pos, env.scene["pod"].data.root_link_quat_w)
        env.sim.forward()
        env.sim.sense()
        # Same physical state. World zero earns release from grasp and lift;
        # world one starts at the released bank category's process boundary.
        process = native.process(env)
        z0 = process.pod_z0.clone()
        # A banked episode can have a different pick-up height and grasp duration.
        process.stage[1] = 2
        process.close_q[1] = slide[1]
        process.grasp_count[1] = 25
        process.pod_z0[1] -= 0.013
        packed = capture_process(env, ids[1:])
        process.reset(ids[1:], z0[1:])
        restore_process(env, ids[1:], packed)
        adapter = DrawerAdapter(env)
        obs = env.observation_manager.compute(update_history=True)
        history = obs["actor"]
        yes = torch.ones(2, dtype=torch.bool)
        for tick in range(native.GRASP_STEPS + native.RELEASE_STEPS):
            lift = tick < native.GRASP_STEPS
            grasped = torch.tensor([lift, False])
            env.episode_length_buf[0] += 1
            process.update(
                slide=slide,
                pod_z=z0 + 0.05 if lift else pos[:, 2],
                inside=~grasped,
                grasped=grasped,
                contact=~yes,
            )
            obs = env.observation_manager.compute(update_history=True)
            s, c = adapter.read(obs)
            history = adapter.mdp.advance_obs(history, s, env.action_manager.action, c)
            torch.testing.assert_close(history, obs["actor"], atol=1e-5, rtol=0)
            if tick == native.GRASP_STEPS:
                assert not torch.equal(history[0], history[1])
        assert process.stage.tolist() == [2, 2]
        assert process.grasp_count[0] != process.grasp_count[1]
        for features in (
            obs["actor"],
            obs["critic"],
            history,
            adapter.mdp.observe(s, c),
            adapter.mdp.critic_features(s, c, obs["actor"]),
        ):
            torch.testing.assert_close(features[0], features[1], atol=0, rtol=0)
        # Still-active push history must survive the mask.
        process.pushed[0] = True
        obs = env.observation_manager.compute(update_history=True)
        assert not torch.equal(obs["actor"][0], obs["actor"][1])
        assert not torch.equal(obs["critic"][0], obs["critic"][1])
    finally:
        env.close()


def test_completed_stage_credit_and_panel_location(mdp):
    s, c = _states(mdp, 4)
    stage = mdp.state.get(s, "stage")
    stage[:, 0] = torch.arange(4)
    g, h = mdp.state.get, mdp.context.get
    tcp, _ = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    g(s, "pod_z0").fill_(0)
    g(s, "object_position").copy_(tcp)
    g(s, "confirmed").fill_(1)
    g(s, "slide_q").fill_(0.13)
    a = torch.zeros(4, 7)
    a[:, 6] = -1
    reward = mdp._task_reward(s, a, s, c)
    assert torch.all(reward[1:] >= reward[:-1])
    fixture = h(c, "fixture_position")
    slide = g(s, "slide_q")[:, 0]
    rot = torch.eye(3).expand(4, -1, -1)
    panel = geometry.panel_target(fixture, rot, slide, offset=0.02)
    assert torch.allclose(
        panel[:, 0] - fixture[:, 0] - slide,
        torch.full_like(slide, native.PARTS["drawer"]["front_x"] + 0.02),
    )
    point = panel.clone()
    point[1, 1] += 0.15
    point[2, 2] += 0.13
    # Rows zero and three share the same reachable TCP. Only the former
    # puts hand material on the protruding knob and is allowed to earn a push.
    hand_centres = point[:, None].clone()
    hand_centres[3, 0, 0] += 0.02
    boxes = hand_centres, rot[:, None], torch.full((1, 3), 0.01)
    assert geometry.push_contact(point, fixture, rot, slide, boxes).tolist() == [1, 0, 0, 0]


def test_partial_release_interpolates_only_the_critic(mdp):
    n = native.RELEASE_STEPS + 1
    s, c = _states(mdp, n)
    g = mdp.state.get
    g(s, "stage").fill_(1)
    g(s, "stage")[-1] = 2
    g(s, "release_count")[:, 0] = torch.arange(n)
    g(s, "close_q")[-1] = native.INITIAL_SLIDE
    frame = mdp.observe(s, c)
    obs = torch.cat((frame[:, :mdp.physical_frame_dim].repeat(1, 4), frame), -1)
    original = obs.clone()
    critic = mdp.critic_features(s, c, obs)
    assert torch.equal(obs, original)
    fraction = torch.arange(n) / native.RELEASE_STEPS
    torch.testing.assert_close(obs[:-1, -5], fraction[:-1])
    assert obs[-1, -5] == 0
    # Every intermediate count is distinguishable without a rare standalone spike.
    expected = torch.lerp(obs[0, -13:], obs[-1, -13:], fraction[:, None])
    torch.testing.assert_close(critic[:, -13:], expected)
    assert torch.equal(critic[[0, -1], -mdp.obs_dim:], obs[[0, -1]])


def test_descent_release_withdrawal_and_push_path(mdp):
    # Move the housing around a fixed hand to sample consecutive expert poses.
    # At the hover, the pod is over the footprint but still too high to release.
    s, c = _states(mdp, 8)
    g = mdp.state.get
    g(s, "stage")[:, 0] = s.new_tensor([1, 1, 1, 2, 2, 2, 2, 3])
    g(s, "slide_q")[-2:, 0] = s.new_tensor([0.07, 0.02])
    hinges = g(s, "gripper_q")
    hinges[:3] = s.new_tensor((0.37, 0, 0.37, -0.37) * 2)
    hinges[5:] = s.new_tensor((0.8, 0, 0.8, -0.81) * 2)
    q = g(s, "arm_q")
    tcp, rot = IiwaKinematics.tcp_pose(q)
    pod = g(s, "object_position")
    pads = mdp.gripper(q, hinges).geom_position[:, list(mdp.gripper.pad_box_indices)]
    pod.copy_(pads.mean(1))
    fixture = mdp.context.get(c, "fixture_position")
    fixture[:3] = pod[:3] - s.new_tensor((native.INITIAL_SLIDE + native.POD_PLACE_X, 0, 0.036))
    fixture[0, 2] -= 0.072
    front = native.PARTS["drawer"]["front_x"]
    x = s.new_tensor([-0.068, -0.068, 0.05, 0.025, 0.03])
    z = s.new_tensor([0.035, 0.113, 0.11, native.PUSH_Z, native.PUSH_Z])
    slide = g(s, "slide_q")[3:, 0]
    fixture[3:] = tcp[3:] - torch.stack((slide + front + x, torch.zeros_like(z), z), -1)
    pod[3:] = fixture[3:] + s.new_tensor((native.POD_PLACE_X, 0, 0.028))
    pod[3:, 0] += slide
    a = s.new_zeros(8, 7)
    a[:, 6] = s.new_tensor([-0.5, -0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5])
    g(s, "previous_action").copy_(a)
    reward, _ = mdp.reward(s, a, s, c)
    assert torch.all(reward[1:] > reward[:-1]), reward

    end = mdp._endpoint(s, c, IiwaKinematics.frames(q))
    end = replace(end, slide=end.slide.requires_grad_())
    tcp.requires_grad_()
    a.requires_grad_()
    shaped = mdp._shaping(s, a, s, (tcp, rot), end)
    hand, grip, ds = torch.autograd.grad(shaped.sum(), (tcp, a, end.slide))
    assert hand[0, 2] < 0 and grip[0, 6] < 0
    assert torch.all(grip[1:4, 6] > 0)
    assert hand[3, 2] > 0 and hand[4, 0] > 0
    # Extend the local gradient to the panel. The fingers must pass above its top.
    assert z[1] - x[1] * hand[4, 2] / hand[4, 0] > 0.10
    assert hand[5, 2] < 0 and hand[6, 0] < 0 < hand[7, 0]
    assert torch.all(ds[3:] < 0)


@pytest.mark.parametrize("stage", [0, 1])
def test_alignment_above_grasp_and_tray_improves_reward(mdp, stage):
    # A sideways error raises the intermediate waypoint. Counting only the
    # distance to that waypoint used to reward drifting away from the target.
    s, c = _states(mdp, 3)
    g = mdp.state.get
    g(s, "stage").fill_(stage)
    g(s, "object_position").copy_(s.new_tensor((0.45, 0, 0.10)))
    end = mdp._endpoint(s, c, IiwaKinematics.frames(g(s, "arm_q")))
    target, rot = geometry.drawer_grasp_pose(end.pod, end.fixture_rotation)
    if stage == 1:
        goal = geometry.drawer_goal(end.fixture, end.fixture_rotation, end.slide)
        target, rot = geometry.drawer_grasp_pose(goal, end.fixture_rotation)
    offset = s.new_tensor([[0, 0, 0.08], [0.01, 0, 0.08], [0.02, 0, 0.08]], requires_grad=True)
    a = s.new_zeros(3, 7)
    a[:, 6] = 1 if stage == 0 else -1
    reward = mdp._shaping(s, a, s, (target + offset, rot), end)
    (grad,) = torch.autograd.grad(reward.sum(), offset)
    assert reward[0] > reward[1] > reward[2]
    assert (grad[1:, 0] < 0).all() and (grad[:, 2] < 0).all()


def test_pregrasp_prefers_closing_before_contact(mdp):
    s, c = _states(mdp, 3)
    g = mdp.state.get
    tcp, _ = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    pod = g(s, "object_position")
    pod.copy_(tcp - s.new_tensor((0, 0, native.GRASP_Z)))
    pod[2, 2] -= 0.08
    g(s, "pod_z0").copy_(pod[:, 2:])
    a = s.new_zeros(3, 7)
    a[:, 6] = s.new_tensor([1.5, -0.5, -0.5])
    reward = mdp._task_reward(s, a.requires_grad_(), s, c)
    (grad,) = torch.autograd.grad(reward.sum(), a)
    assert reward[1] > reward[0]
    assert (grad[:2, 6] < 0).all() and grad[2, 6] > 0


def test_close_through_the_reachable_descent_despite_previous_open(mdp):
    # A retreat of just four ticks left the pod between the pads but outside
    # the old 5 mm command gate. Action-rate cost then favoured staying open.
    s, c = _states(mdp, 6)
    g = mdp.state.get
    tcp, _ = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    pod = g(s, "object_position")
    pod.copy_(tcp)
    pod[:, 2] -= native.GRASP_Z + s.new_tensor([0.0, 0.008, 0.013, 0.018, 0.026, 0.080])
    g(s, "pod_z0").copy_(pod[:, 2:])
    g(s, "previous_action")[:, 6] = 1.0
    end = mdp._endpoint(s, c, IiwaKinematics.frames(g(s, "arm_q")))
    assert end.between[:4].all() and not end.held.any()
    action = s.new_zeros(6, 7)
    action[:, 6] = 0.5
    opened = mdp.reward(s, action.requires_grad_(), s, c)[0]
    closed = mdp.reward(s, -action, s, c)[0]
    (slope,) = torch.autograd.grad(opened.sum(), action)
    assert (closed[:4] > opened[:4]).all() and (slope[:4, 6] < 0).all()
    assert (closed[4:] < opened[4:]).all() and (slope[4:, 6] > 0).all()


def test_closing_on_pod_rewards_pad_travel_only_until_loaded(mdp):
    s, c = _states(mdp, 4)
    g = mdp.state.get
    frames = IiwaKinematics.frames(g(s, "arm_q"))
    tcp = IiwaKinematics.tcp_from_frames(frames)
    pod = g(s, "object_position")
    pod.copy_(tcp[0] - s.new_tensor((0, 0, native.GRASP_Z)))
    g(s, "pod_z0").copy_(pod[:, 2:])
    end = mdp._endpoint(s, c, frames)
    assert end.between.all() and not end.held.any()
    width = s.new_tensor([0.085, 0.065, geometry.HELD_BAND[1], 0.041], requires_grad=True)
    action = s.new_zeros(4, 7)
    action[:, 6] = -1
    reward = mdp._shaping(s, action, s, tcp, replace(end, opening=width))
    (slope,) = torch.autograd.grad(reward.sum(), width)
    assert reward[0] < reward[1] < reward[2] == reward[3]
    assert (slope[:2] < 0).all() and (slope[2:] == 0).all()


def test_first_predicted_contact_keeps_the_close_gradient(mdp):
    # Pad overlap can precede bilateral contact by one tick. The previous
    # state is still empty and the hold cost only starts on the next tick.
    s, c = _states(mdp, 1)
    g = mdp.state.get
    q = g(s, "arm_q")
    frames = IiwaKinematics.frames(q)
    direction = s.new_tensor((1, 0, 1, -1) * 2)
    g(s, "gripper_q").copy_(0.33 * direction)
    g(s, "previous_action")[:, 6] = -1
    hand = mdp.gripper(q, 0.37 * direction[None])
    pod = g(s, "object_position")
    pod.copy_(hand.geom_position[:, list(mdp.gripper.pad_box_indices)].mean(1))
    g(s, "pod_z0").copy_(pod[:, 2:])
    post = s.clone()
    g(post, "gripper_q").copy_(0.37 * direction)
    assert not mdp._endpoint(s, c, frames).held.item()
    assert mdp._endpoint(post, c, frames).held.item()
    a = g(s, "previous_action").clone().requires_grad_()
    reward = mdp.reward(s, a, post, c)[0]
    (slope,) = torch.autograd.grad(reward.sum(), a)
    assert slope[0, 6] < 0


def test_drawer_approach_keeps_the_expert_wrist_branch(mdp):
    # Swapping the jaws preserves the pinch but changes the arm posture
    # handed to the carry policy. Correct even errors beyond a quarter turn.
    s, c = _states(mdp, 3)
    g = mdp.state.get
    g(s, "object_position").copy_(s.new_tensor((0.45, 0, 0.10)))
    end = mdp._endpoint(s, c, IiwaKinematics.frames(g(s, "arm_q")))
    target, rot = geometry.drawer_grasp_pose(end.pod, end.fixture_rotation)
    yaw = s.new_tensor([0, 1.8, torch.pi], requires_grad=True)
    a = s.new_zeros(3, 7)
    a[:, 6] = 1
    pose = target + s.new_tensor([0, 0, 0.08]), rotation_z(yaw) @ rot
    r = mdp._shaping(s, a, s, pose, end)
    (slope,) = torch.autograd.grad(r.sum(), yaw)
    assert r[0] > r[1] > r[2]
    assert slope.isfinite().all() and slope[1] < 0


def test_empty_hand_aims_at_pod_before_contact_and_stops_at_target(mdp):
    # The 4k actor starts aligned but commands +z with open pads. Freeze
    # the endpoint to isolate feedback available before the arm responds.
    s, c = _states(mdp, 5)
    g = mdp.state.get
    p, _ = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    pod = g(s, "object_position")
    pod.copy_(p)
    pod[:, 2] -= native.GRASP_Z + s.new_tensor([0, 0, 0, 0.01, 0.01])
    g(s, "pod_z0").copy_(pod[:, 2:])
    a = s.new_zeros(5, 7)
    a[:, 2] = s.new_tensor([0.6, 0, 0, -0.25, -0.8])
    a[:, 6] = s.new_tensor([1.05, 1.05, -1, -1, -1])
    r = mdp._task_reward(s, a.requires_grad_(), s, c)
    (grad,) = torch.autograd.grad(r.sum(), a)
    assert r[0] < r[1] < r[2]
    assert grad[0, 2] < 0 and grad[3, 2] < 0 < grad[4, 2]
    assert grad[0, 6] < -0.005


def test_unheld_pod_height_is_not_lift_progress(mdp):
    # Vary the table reference only. A knock or a WM height drift must
    # not earn lift credit when the fingers are still open.
    s, c = _states(mdp, 2)
    g = mdp.state.get
    p, _ = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    pod = g(s, "object_position")
    pod.copy_(p - s.new_tensor((0, 0, native.GRASP_Z)))
    g(s, "pod_z0").copy_(pod[:, 2:])
    g(s, "pod_z0")[1] -= 0.02
    a = s.new_zeros(2, 7)
    a[:, 6] = -1
    r = mdp._task_reward(s, a, s, c)
    torch.testing.assert_close(r[0], r[1], atol=0, rtol=0)


def test_loaded_spring_discourages_only_further_pressure(mdp):
    s, c = _states(mdp, 6)
    g = mdp.state.get
    # Isolate the pressure cost from the pre-grasp command target.
    g(s, "stage").fill_(2)
    g(s, "setpoint_position")[:, 0] += 0.006
    # Joint 1 reaches its spring cap at 30 mrad. The first four rows are at 80% load.
    g(s, "q_des")[:4, 0] += 0.024
    a = s.new_zeros(6, 7)
    a[:, 0] = s.new_tensor([1.37, 1.0, 0.5, -0.5, 0.5, -0.5])
    shaped = mdp._task_reward(s, a.requires_grad_(), s, c)
    (da,) = torch.autograd.grad(shaped.sum(), a)
    assert shaped[0] == shaped[1] < shaped[2] < shaped[3]
    assert da[0, 0] == 0 and da[2, 0] < 0
    assert torch.equal(shaped[3:], shaped[3].expand(3))
    assert torch.all(da[3:, 0] == 0)

    # Even when the grasp target is ahead, pressure must win over approach.
    g(s, "stage").zero_()
    p, _ = IiwaKinematics.tcp_pose(g(s, "arm_q"))
    g(s, "object_position").copy_(p + s.new_tensor([0.015, 0, -native.GRASP_Z]))
    shaped = mdp._task_reward(s, a, s, c)
    (da,) = torch.autograd.grad(shaped.sum(), a)
    assert shaped[0] == shaped[1] < shaped[2] < shaped[3]
    assert da[0, 0] == da[3, 0] == 0 and da[2, 0] < 0 < da[4, 0]


def test_panel_push_then_retreat_after_closing(mdp, record_property):
    # Hold the closed hand fixed and place the housing relative to the TCP.
    # Rows 0–1 straddle the stage change. Rows 2–3 retreat with 0 and 5 mm slide error.
    s, c = _states(mdp, 4)
    g = mdp.state.get
    g(s, "gripper_q").copy_(s.new_tensor((0.8, 0, 0.8, -0.81) * 2))
    g(s, "stage")[:, 0] = s.new_tensor([2, 3, 3, 3])
    g(s, "slide_q")[:, 0] = s.new_tensor([0.02, 0.02, 0.02, 0.025])
    frames = IiwaKinematics.frames(g(s, "arm_q"))
    tcp, rotation = IiwaKinematics.tcp_from_frames(frames)
    fixture = mdp.context.get(c, "fixture_position")
    front = 0.02 + native.PARTS["drawer"]["front_x"]
    fixture.copy_(tcp - s.new_tensor((front, 0, native.PUSH_Z)))
    fixture[:, 0] -= s.new_tensor([0.03, 0.03, 0.07, 0.07])
    g(s, "object_position").copy_(fixture + s.new_tensor((0.02, 0, 0.029)))
    action = s.new_zeros(4, 7)
    action[:, 6] = -1
    g(s, "previous_action").copy_(action)
    pre = s.clone()
    g(pre, "stage").fill_(2)
    end = mdp._endpoint(s, c, frames)
    reward, _, candidate = mdp.reward_and_candidate(pre, action, s, c)
    shaped = mdp._shaping(pre, action, s, (tcp.requires_grad_(), rotation), end)
    (gradient,) = torch.autograd.grad(shaped.sum(), tcp)
    record_property("panel_rewards", reward.tolist())
    record_property("panel_gradients_x", gradient[:2, 0].tolist())
    assert reward[2] > reward[1] > reward[0]
    assert gradient[0, 0] < 0 < gradient[1, 0]

    gap = geometry.hand_clearance(
        end.hand_boxes, end.pod, end.pod_rotation, fixture, end.fixture_rotation, end.slide,
        margin=0.0,
    )
    record_property("retreat_gap_mm", (gap[2:] * 1000).tolist())
    assert gap[2] > 0.02 and gap[3] > 0
    assert candidate[2:].tolist() == [1, 1]


def test_success_gradient_and_action_bounds(mdp):
    s, _ = _states(mdp, 1)
    mdp.state.get(s, "success_count").fill_(9)
    a = torch.zeros(1, 7)
    count = torch.tensor([10.0], requires_grad=True)
    reward, _ = mdp._reward_from_count(s, a, s, torch.zeros(1), count)
    (grad,) = torch.autograd.grad(reward.sum(), count)
    # Sigmoid slope at its midpoint is 1/(4*0.5), scaled only for the actor.
    torch.testing.assert_close(grad, torch.tensor([10 * 0.02 / (4 * 0.5)]))
    a[0, 1] = -1.5
    a[0, 6] = 4.0
    a.requires_grad_()
    cost = mdp.action_bound_cost(a)
    (grad,) = torch.autograd.grad(cost.sum(), a)
    torch.testing.assert_close(cost, torch.tensor([0.05 * 0.05 * (0.5**2 + 1.0)]))
    assert grad[0, 1] < 0 and grad[0, 6] > 0 and grad[0, 0] == 0


def test_bank_restores_recorded_process_by_row_and_live_pose(tmp_path):
    from clab.rl.resets import snapshot
    from clab.rl.tasks.drawer.binding import capture_process

    ids = torch.arange(2)
    # The native sampler must also initialize the real Process when it uses
    # the unseeded layout pool, since it randomizes a separate scratch scene.
    source = ManagerBasedRlEnv(make_train_env_cfg("drawer", 2, play=True), device="cpu")
    try:
        source.reset()
        proc = native.process(source)
        torch.testing.assert_close(proc.pod_z0, source.scene["pod"].data.root_link_pos_w[:, 2])
        proc.stage.fill_(2)
        proc.grasp_count[:] = torch.tensor([13, 19])
        proc.release_count.fill_(native.RELEASE_STEPS)
        proc.confirmed.fill_(True)
        proc.close_q[:] = torch.tensor([0.127, 0.124])
        rows = snapshot(source, ids)
        torch.testing.assert_close(rows["drawer_process"], capture_process(source, ids))
        category = "released_in_open_drawer"
        path = tmp_path / "bank.pt"
        torch.save(
            dict(
                task="drawer",
                categories=[category],
                states={category: rows},
                meta=dict(controller="imp", physics_dt=source.physics_dt, policy_dt=source.step_dt),
            ),
            path,
        )
    finally:
        source.close()

    cfg = make_train_env_cfg(
        "drawer", 2, play=True, bank=path, forced_category=[0, 1], episode_seeds=[14, 15]
    )
    restored = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        restored.reset()
        proc = native.process(restored)
        assert proc.stage.tolist() == [0, 2]
        actual = capture_process(restored, ids)
        torch.testing.assert_close(actual[1], rows["drawer_process"][1], atol=0, rtol=0)
        assert proc.pod_z0[0] == restored.scene["pod"].data.root_link_pos_w[0, 2]
        cfg = restored.event_manager.get_term_cfg("reset_from_bank")
        cfg.params["category"] = [1, 0]
        restored.reset(env_ids=ids.flip(0))
        assert proc.stage.tolist() == [2, 0]
        actual = capture_process(restored, ids)
        torch.testing.assert_close(actual[0], rows["drawer_process"][0], atol=0, rtol=0)
        assert proc.pod_z0[1] == restored.scene["pod"].data.root_link_pos_w[1, 2]
    finally:
        restored.close()


def test_training_noise_and_critic_rebuild(record_property):
    from clab.rl.tasks.drawer.binding import DrawerAdapter

    cfg = make_train_env_cfg("drawer", 3, play=False, seed=31, episode_seeds=[17, 31, 53])
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        env.reset()
        adapter = DrawerAdapter(env)
        obs, *_ = env.step(torch.zeros(3, 7))
        s, c = adapter.read(obs)
        actor = obs["actor"]
        frame_error, excess_noise = adapter.observation_errors(s, c, actor)
        frame = adapter.mdp.observe(s, c)
        observed_error = (actor[:, -adapter.mdp.frame_dim :] - frame).abs()
        assert frame_error <= 1e-5 and excess_noise <= 1e-7
        assert observed_error.max() > 1e-5
        assert observed_error[:, -geometry.PROCESS_OBS_DIM :].amax() == 0.0
        torch.testing.assert_close(
            adapter.mdp.critic_features(s, c, actor), obs["critic"], rtol=0, atol=0
        )
        record_property("training_clean_error", frame_error.item())
        record_property("training_noise_excess", excess_noise.item())
    finally:
        env.close()


def test_push_contact_matches_native_mujoco_at_four_standoffs():
    """The opened jaws can straddle the knob at a TCP where the closed hand touches it."""
    import mujoco
    import numpy as np

    spec = robot_spec(actuation="torque")
    spec.attach(native.fixture_cfg().spec_fn(), prefix="fixture/", frame=spec.worldbody.add_frame())
    spec.option.gravity = (0, 0, 0)
    model = spec.compile()
    data = mujoco.MjData(model)
    kinematics = GripperKinematics(model, prefix="")
    arm = np.deg2rad(names.HOME_POSE_DEG)
    ids = [model.joint(name).id for name in names.ARM_JOINTS]
    finger_q = model.jnt_qposadr[list(kinematics.joint_ids)]
    tray = model.body("fixture/drawer").id
    tray_geoms = set(np.flatnonzero(model.geom_bodyid == tray))
    hand_geoms = set(kinematics.geom_ids)
    for driver, expected in ((0.0, [1, 0, 0, 0]), (0.8, [1, 1, 0, 0])):
        # Close in free space first so each probe has the settled four-bar linkage.
        data.mocap_pos[0] = (2, 2, 0)
        data.ctrl[model.actuator(names.GRIPPER_ACTUATOR).id] = driver
        for _ in range(1100):
            data.qpos[model.jnt_qposadr[ids]] = arm
            data.qvel[model.jnt_dofadr[ids]] = 0
            mujoco.mj_step(model, data)
        data.qpos[model.jnt_qposadr[ids]] = arm
        data.qpos[model.joint("fixture/slide").qposadr] = 0.02
        mujoco.mj_forward(model, data)
        tcp = torch.tensor(data.site(names.TCP_SITE).xpos.copy(), dtype=torch.float32)[None]
        hinges = torch.tensor(data.qpos[finger_q], dtype=torch.float32)[None]
        hand = kinematics(torch.tensor(arm, dtype=torch.float32)[None], hinges)
        for offset, want in zip((0.01, 0.02, 0.03, 0.04), expected, strict=True):
            x = 0.02 + native.PARTS["drawer"]["front_x"] + offset
            housing = tcp - tcp.new_tensor((x, 0, native.PUSH_Z))
            data.mocap_pos[0] = housing[0].numpy()
            mujoco.mj_forward(model, data)
            touched = any(
                tray_geoms.intersection(c.geom) and hand_geoms.intersection(c.geom)
                for c in data.contact
            )
            proxy = geometry.push_contact(
                tcp, housing, torch.eye(3)[None], tcp.new_tensor([0.02]), hand.collision_boxes()
            )
            assert touched == want and proxy.item() == touched


def test_reset_hold_advances_native_process_once_per_step(monkeypatch):
    from clab.env.make import make_env
    from clab.rl.reset_validation import validate_detailed
    from clab.rl.resets import snapshot

    env = make_env(native.TASK, num_envs=1, device="cpu")
    try:
        reset_episodes(env, [47])
        proc = native.process(env)
        # A saved release witness with the pod outside the tray must fail on the first step.
        proc.stage.fill_(2)
        rows = snapshot(env, torch.arange(1))
        update = proc.update
        steps = []

        def observe(**measurements):
            steps.append(env.episode_length_buf.item())
            return update(**measurements)

        monkeypatch.setattr(proc, "update", observe)
        result = validate_detailed(env, rows, "released_in_open_drawer")
        assert steps == list(range(1, 11))
        assert proc.failed.item() and result["condition_failed"].item()
    finally:
        env.close()


def test_stage_crossing_and_release_reward(mdp):
    from test_reward_gradients import check_placement_rewards, command_slopes

    from clab.algorithms.supermimic.config import SuperMimicConfig

    state, c = _states(mdp, 1)
    g, h = mdp.state.get, mdp.context.get
    q, hinges = g(state, "arm_q"), g(state, "gripper_q")
    hinges.copy_(state.new_tensor((0.37, 0, 0.37, -0.37) * 2))
    hand = mdp.gripper(q, hinges)
    pod = g(state, "object_position")
    pod.copy_(hand.geom_position[:, list(mdp.gripper.pad_box_indices)].mean(1))
    g(state, "pod_z0").copy_(pod[:, 2:] - native.MIN_POD_LIFT)
    g(state, "confirmed").fill_(1)
    approach_c = c.clone()
    h(approach_c, "fixture_position").copy_(
        pod - state.new_tensor((native.INITIAL_SLIDE + native.POD_PLACE_X, 0, 0.09))
    )
    seated_c = c.clone()
    seat_height = native.DRAWER_FLOOR + native.POD_HALF + 0.006
    h(seated_c, "fixture_position").copy_(
        pod - state.new_tensor((native.INITIAL_SLIDE + native.POD_PLACE_X, 0, seat_height))
    )
    lifted = state.clone()
    g(lifted, "stage").fill_(1)
    released = lifted.clone()
    g(released, "stage").fill_(2)
    g(released, "gripper_q").zero_()
    pushed = released.clone()
    g(pushed, "pushed").fill_(1)
    g(pushed, "slide_q").fill_(native.CLOSED)
    g(pushed, "object_position")[:, 0] += native.CLOSED - native.INITIAL_SLIDE
    closed = pushed.clone()
    g(closed, "stage").fill_(3)

    action = state.new_zeros(1, 7)
    action[:, 6] = -0.5
    g(state, "previous_action").copy_(action)

    # Move the pinched pod from 61 to 59 mm across the strict 60 mm seat boundary.
    below_c = seated_c.clone()
    h(below_c, "fixture_position")[:, 2] += seat_height - 0.059
    above = lifted.clone()
    g(above, "object_position")[:, 2] += 0.002
    poses = torch.cat((above, lifted, released))
    end = mdp._endpoint(poses, below_c, IiwaKinematics.frames(g(poses, "arm_q")))
    assert end.held.tolist() == [1, 1, 0]
    assert end.inside.tolist() == [0, 1, 1]
    # A 49.7 mm aperture can still carry a tilted pod. Once seated, it
    # should already count towards the six consecutive release samples.
    opening = poses[:2].clone()
    g(opening, "gripper_q").copy_(state.new_tensor((0.36, 0, 0.36, -0.36) * 2))
    frames = IiwaKinematics.frames(g(opening, "arm_q"))
    at_rim = mdp._endpoint(opening, below_c, frames)
    assert (at_rim.opening > geometry.POD_WIDTH).all()
    assert (at_rim.opening < geometry.HELD_BAND[1]).all()
    assert at_rim.held.tolist() == [1, 0]
    check_placement_rewards(mdp, above, lifted, released, below_c, below_c, below_c)

    # The endpoint earns placement immediately. The command cost starts one tick later.
    entry = mdp._task_reward(above, action, lifted, below_c)
    held = mdp._task_reward(lifted, action, lifted, below_c)
    assert (entry - held).item() == pytest.approx(POLICY_DT * mdp.inside_hold_cost)
    waiting = released.clone()
    g(waiting, "stage").fill_(1)
    assert mdp._task_reward(waiting, -action, released, below_c) > mdp._task_reward(
        waiting, -action, waiting, below_c
    )
    shut = closed.clone()
    g(shut, "slide_q").zero_()
    g(shut, "object_position")[:, 0] -= native.CLOSED
    g(shut, "previous_action").copy_(-action)
    full, done = mdp.reward(shut, -action, shut, seated_c)
    v_full = full.item() / (1 - SuperMimicConfig().gamma)
    assert not done.any() and 0 < v_full < 10
    print(f"drawer V_full={v_full:.9g}")

    before_lift, _ = mdp.reward(state, action, state, approach_c)
    hover, _ = mdp.reward(state, action, lifted, approach_c)
    before_release, _ = mdp.reward(lifted, -action, lifted, seated_c)
    release, _ = mdp.reward(lifted, -action, released, seated_c)
    before_close, _ = mdp.reward(pushed, -action, pushed, seated_c)
    close, _ = mdp.reward(pushed, -action, closed, seated_c)
    _, early_slope = command_slopes(mdp, state, state, approach_c, (-0.5, 0.5))
    _, hold_slope = command_slopes(mdp, lifted, lifted, seated_c, (-0.5, 0.5))

    # The post-action fingers begin inside the loaded band. Verify that opening
    # can improve reward here before a discrete release count can advance.
    hand_step = torch.zeros((), requires_grad=True)
    loosening = lifted.clone()
    g(loosening, "gripper_q").copy_(hinges - hand_step * state.new_tensor((1, 0, 1, -1) * 2))
    dense = mdp._task_reward(lifted, -action, loosening, seated_c)
    (d_open,) = torch.autograd.grad(dense.sum(), hand_step)

    gain = (release - hover).item()
    value = hover.item() / (1 - SuperMimicConfig().gamma)
    assert hover >= before_lift and release >= before_release and close >= before_close
    assert gain >= 0.008 and 0 < value <= 4.5 and d_open > 0
    assert early_slope.tolist() == pytest.approx([-0.0125] * 2)
    assert hold_slope.tolist() == pytest.approx([0.005] * 2)
    print(f"drawer 0->1={before_lift.item():.12g}/{hover.item():.12g} "
          f"1->2={before_release.item():.12g}/{release.item():.12g} "
          f"2->3={before_close.item():.12g}/{close.item():.12g} "
          f"gain={gain:.12g} V_hover={value:.12g} "
          f"dR/d_open={d_open.item():.12g} grip={early_slope[0].item():.12g}/{hold_slope[0].item():.12g}")


def test_held_and_aligned_drawer_reach(mdp):
    s, c = _states(mdp, 1)
    g = mdp.state.get
    q, hinges = g(s, "arm_q"), g(s, "gripper_q")
    hinges.copy_(s.new_tensor((0.37, 0, 0.37, -0.37) * 2))
    hand = mdp.gripper(q, hinges)
    pod = g(s, "object_position")
    pod.copy_(hand.geom_position[:, list(mdp.gripper.pad_box_indices)].mean(1))
    g(s, "pod_z0").copy_(pod[:, 2:])
    end = mdp._endpoint(s, c, IiwaKinematics.frames(q))
    assert end.held.item() == 1 and end.between.item()
    grasp, rot = geometry.drawer_grasp_pose(end.pod, end.fixture_rotation)
    a = s.new_tensor([[0, 0, 0, 0, 0, 0, -0.5]])

    # Stage zero has no lift credit in this pose. The pre-state close command is free.
    def reach(tcp, endpoint):
        return mdp._shaping(s, a, s, tcp, endpoint) / (s.new_tensor(0.2) * POLICY_DT)

    offset = s.new_tensor([0.003, 0, 0.004], requires_grad=True)
    yaw = s.new_tensor([0.04], requires_grad=True)
    value = reach((grasp + offset, rotation_z(yaw) @ rot), end)
    torch.testing.assert_close(value, torch.ones_like(value), atol=0, rtol=0)
    dz, dyaw = torch.autograd.grad(value.sum(), (offset, yaw))
    assert (dz == 0).all() and (dyaw == 0).all()

    near_z = s.new_tensor(0.002, requires_grad=True)
    aligned = grasp + near_z * s.new_tensor((0, 0, 1)), rot
    for width in (geometry.HELD_BAND[1] + 0.001, geometry.HELD_BAND[1] - 0.003):
        opening = s.new_tensor([width], requires_grad=True)
        empty = replace(end, opening=opening, held=torch.zeros_like(end.held))
        ready = reach(aligned, empty)
        expected = 0.5 + 0.25 * (
            2 - torch.tanh(s.new_tensor(0.002 / 0.10))
            - torch.tanh(s.new_tensor(0.002 / mdp.far_reaching_scale))
        )
        torch.testing.assert_close(ready, expected.expand_as(ready))
        (slope,) = torch.autograd.grad(
            ready.sum(), opening, allow_unused=True, materialize_grads=True
        )
        assert slope.item() == 0
        closed_beside = replace(empty, opening=torch.zeros_like(opening), between=~end.between)
        torch.testing.assert_close(reach(aligned, closed_beside), ready * 0.25)
