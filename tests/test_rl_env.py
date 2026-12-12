"""Exercise the KUKA policy-step boundary on CPU with native seeded layouts.

Run `uv run pytest tests/test_rl_env.py`. Two to four worlds cover FP32 soft
stops, FP64 hard stops, per-world dynamics and terminal accounting. Joint units
are radians, and positions are metres in iiwa_link_0. No bank files are needed.
"""

from types import SimpleNamespace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.cell.names import HOME_POSE_DEG
from clab.control.actions import arm_term
from clab.env.make import reset_episodes
from clab.eval.dynamics import DERIVED, FIELDS, EvalDynamics, movable_bodies, sample
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.kinematics import IiwaKinematics
from clab.rl.randomization import training_ranges
from clab.rl.terms import actor_observation


@pytest.fixture(params=[False, True], ids=["training", "evaluation"])
def cell(request, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = make_train_env_cfg("box_in_bin", 4, play=request.param, seed=13)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        reset_episodes(env, [0, 1, 2, 3])
        yield env
    finally:
        env.close()


@pytest.mark.parametrize(
    ("task", "state_dim", "context_dim", "delta_dim"),
    [
        ("banana", 91, 217, 63),
        ("shelf_place", 91, 265, 63),
        ("knob_turn", 78, 157, 53),
        ("door_open", 78, 187, 53),
    ],
)
@torch.inference_mode()
def test_easy_task_training_binding(task, state_dim, context_dim, delta_dim):
    """Exercise the registered measurement, physics capture and imagination on a real step."""
    from clab.rl.adapter import KukaAdapter

    env = ManagerBasedRlEnv(make_train_env_cfg(task, 2, seed=17), device="cpu")
    try:
        env.reset()
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        state, context = adapter.read()
        action = torch.tensor([[0.25, 0, 0, 0.1, 0, 0, -1], [0, 0.2, 0, 0, 0, 0, 1]])
        observed, reward, terminated, truncated, _ = env.step(action)
        post = adapter.post_step()
        assert not (terminated | truncated).any() and reward.isfinite().all()
        assert (mdp.state_dim, mdp.context_dim, mdp.delta_dim) == (state_dim, context_dim, delta_dim)
        assert observed["critic"].shape == (2, state_dim - 1 + context_dim + 255)
        assert adapter.validate_observation(post, context, observed["actor"]) <= 1e-5
        rebuilt = mdp.integrate(state, mdp.targets(state, post), action, context)
        torch.testing.assert_close(rebuilt, post, atol=1e-5, rtol=0)
    finally:
        env.close()


@pytest.mark.parametrize("play", [False, True], ids=["training", "play"])
def test_shelf_startup_contact_capacity(play):
    """Check the separated startup pose and the sensor budget under a known overlap."""
    import mujoco
    from mjlab.scene import Scene

    from clab.tasks import load_task

    cfg = make_train_env_cfg("shelf_place", play=play)
    assert cfg.sim.contact_sensor_maxmatch == load_task("shelf_place").nconmax
    model = Scene(cfg.scene, device="cpu").compile()
    cfg.sim.mujoco.apply(model)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0
    assert data.nefc <= cfg.sim.njmax

    # Recreate the old overlapping origins to exercise the sensor's high match count.
    bowl_pos = model.joint("bowl/bowl_free").qposadr[0]
    data.qpos[bowl_pos:bowl_pos + 3] = 0
    data.mocap_pos[model.body("shelf/shelf").mocapid[0]] = 0
    mujoco.mj_forward(model, data)

    # Contact sensors with the MuJoCo 'found' bit report their match count first.
    contact = model.sensor_type == mujoco.mjtSensor.mjSENS_CONTACT
    found = (model.sensor_intprm[:, 0] & 1) != 0
    peak_matches = data.sensordata[model.sensor_adr[contact & found]].max()
    assert 64 < peak_matches <= cfg.sim.contact_sensor_maxmatch


def test_training_boundary(cell):
    env = cell
    arm = arm_term(env)
    play = arm.cfg.stop_mode == "terminate"
    observations = env.get_observations()
    assert arm.controller.dtype == (torch.float64 if play else torch.float32)
    assert observations["actor"].shape == (4, 255)
    assert observations["critic"].shape[-1] == 505
    assert torch.equal(observations["critic"][:, -255:], observations["actor"])
    clean = actor_observation(env, "box_in_bin")
    newest = observations["actor"][:, -51:]
    if play:
        assert torch.equal(newest, clean)
    else:
        bounds = env.cfg.observations["actor"].terms["frame"].noise.n_max
        assert not torch.equal(newest, clean)
        assert ((newest - clean).abs() <= torch.tensor(bounds) + 2e-7).all()

    model, plant = env.sim.mj_model, env.sim.model
    body = model.body("box/box").id
    nominal = float(model.body_mass[body])
    if play:
        assert (plant.body_mass[:, body] == nominal).all()
    else:
        cfg = training_ranges()
        params = [sample(cfg, 13 + i, movable_bodies(model)) for i in range(4)]
        mass = torch.tensor([p["objects"]["box/box"]["mass"] for p in params])
        torch.testing.assert_close(plant.body_mass[:, body], mass * nominal)
        offset = torch.tensor([p["objects"]["box/box"]["com"] for p in params])
        torch.testing.assert_close(
            plant.body_ipos[:, body], offset + torch.tensor(model.body_ipos[body]).float()
        )
        assert all(p["latency_steps"] == 0 for p in params)

    # Stop and isolate one world while the others continue at the home pose.
    q, qd = arm.joint_state()
    q[1, 1] = torch.deg2rad(q.new_tensor(32.69))
    env.scene["robot"].write_joint_state_to_sim(q, qd, arm.arm_ids)
    arm.reset()
    arm.apply_actions()
    assert arm.would_stop.tolist() == [False, True, False, False]
    assert arm.would_stop_guard.tolist() == [False, True, False, False]
    assert not arm.would_stop_contact.any()
    assert not arm.would_stop_infeasible.any()
    assert arm.stopped.tolist() == [False, play, False, False]
    assert arm.guard.frozen.tolist() == [False, play, False, False]
    wall, _ = arm.guard.update(q, qd)
    assert (wall[1].norm() == 0).item() == play
    torch.testing.assert_close(
        arm.controller.posture,
        torch.tensor(HOME_POSE_DEG).to(arm.cfg.dtype).deg2rad().expand_as(arm.controller.posture),
    )


@pytest.mark.parametrize(
    ("task_name", "capacity"),
    [("square", (64, 224)), ("mug_hang", (160, 512)), ("drawer", (64, 224))],
)
def test_wp5_startup_contact_capacity(task_name, capacity):
    """Check the training budget at qpos0 before reset and preserve native play budgets."""
    import mujoco
    from mjlab.scene import Scene

    from clab.tasks import load_task

    task = load_task(task_name)
    play = make_train_env_cfg(task_name, 1, play=True)
    assert (play.sim.nconmax, play.sim.njmax) == (task.nconmax, task.njmax)
    cfg = make_train_env_cfg(task_name, 1)
    assert (cfg.sim.nconmax, cfg.sim.njmax) == capacity
    if task_name == "mug_hang":
        assert cfg.sim.contact_sensor_maxmatch == task.nconmax
    model = Scene(cfg.scene, device="cpu").compile()
    cfg.sim.mujoco.apply(model)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon <= cfg.sim.nconmax
    assert data.nefc <= cfg.sim.njmax


@pytest.mark.parametrize("task_name", ["shelf_place", "banana", "mug_hang"])
def test_startup_capacity_preserves_native_layouts(task_name):
    """Exercise the cold graph warmup step, then compare seeded layouts to the native scene."""
    from test_kuka_mdp import _relative_env_cfg

    from clab.tasks import load_task

    seeds = [0, 17, 47, 53]
    task = load_task(task_name)
    native = _relative_env_cfg(task, len(seeds))
    sized = make_train_env_cfg(task_name, len(seeds), episode_seeds=seeds)
    states = []
    for cfg in (native, sized):
        env = ManagerBasedRlEnv(cfg, device="cpu")
        try:
            if cfg is sized:
                assert env.sim.mj_data.ncon == 0 and env.sim.mj_data.nefc < cfg.sim.njmax
                env.sim.reset()
                env.sim.step()
                assert env.sim.wp_data.ncollision.numpy().item() <= env.sim.wp_data.naconmax
                assert env.sim.wp_data.nacon.numpy().item() == 0
                assert env.sim.wp_data.nefc.numpy().max() < cfg.sim.njmax
                assert not env.sim.wp_data.overflow.numpy().any()
            reset_episodes(env, seeds)
            plant = env.sim.data
            states.append(
                tuple(x[:].clone() for x in (plant.qpos, plant.mocap_pos, plant.mocap_quat))
            )
        finally:
            env.close()
    torch.testing.assert_close(states[1], states[0], atol=0, rtol=0)


def test_completed_episode_accounting(cell):
    env = cell
    arm = arm_term(env)
    hold = env.termination_manager.get_term_cfg("success")
    calls = []

    def native_candidate(env):
        calls.append(env.common_step_counter)
        return torch.tensor([True, True, True, False], device=env.device)

    hold.params["predicate"] = native_candidate
    hold.func.counter[:2] = 9
    arm.would_stop_guard[1] = True
    arm.would_stop_contact[1] = True
    arm.controller.posture[2, 0] = float("nan")
    env.episode_length_buf[3] = env.max_episode_length - 1
    _, reward, terminated, truncated, extras = env.step(torch.zeros(4, 7))
    assert calls == [1]
    assert torch.isfinite(reward).all()
    assert terminated.tolist() == [True, True, True, False]
    assert truncated.tolist() == [False, False, False, True]
    assert env.termination_manager.get_term("nonfinite").tolist() == [False, False, True, False]
    assert env.termination_manager.get_term("impedance_stopped")[1].item() == (
        arm.cfg.stop_mode == "terminate"
    )
    expected_successes = 1 if arm.cfg.stop_mode == "terminate" else 2
    assert env.termination_manager.get_term("success").sum() == expected_successes
    log = extras["log"]
    assert log["Episode_Metrics/type_0_episodes"] == 4
    assert log["Episode_Metrics/type_0_successes"] == expected_successes
    assert log["Episode_Metrics/type_0_would_stops"] == 1
    assert log["Episode_Metrics/type_0_guard_stops"] == 1
    assert log["Episode_Metrics/type_0_contact_stops"] == 1
    assert log["Episode_Metrics/type_0_infeasible_stops"] == 0
    assert log["Train/would_stop_contact_rate"] == 0.25
    for cause in ("guard", "contact"):
        assert extras["stop_causes"][cause].tolist() == [False, True, False, False]
        assert not getattr(arm, "would_stop_" + cause).any()
    assert log["Episode_Metrics/type_0_return_sum"] == pytest.approx(reward.sum().item())
    assert not hold.func.counter.any()
    assert not arm.would_stop.any()
    assert not arm.stopped.any()


def test_startup_dynamics_matches_evd2(monkeypatch, tmp_path):
    """Compare all randomized fields and the mass-dependent constants for four worlds."""
    monkeypatch.chdir(tmp_path)
    cfg = make_train_env_cfg("box_in_bin", 4, seed=13)
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        fields = FIELDS + DERIVED
        actual = {key: getattr(env.sim.model, key)[:].clone() for key in fields}
        dynamics = EvalDynamics(env, training_ranges())
        # EVD2 unconditionally synchronizes CUDA between device writes. CPU writes are synchronous.
        with monkeypatch.context() as reference:
            reference.setattr(torch.cuda, "synchronize", lambda device: None)
            dynamics.apply([dynamics.sample(seed) for seed in range(13, 17)])
        for key, value in actual.items():
            torch.testing.assert_close(
                value, getattr(env.sim.model, key)[:], rtol=0, atol=0, msg=key
            )
        assert not dynamics.latency.any()
    finally:
        env.close()


def test_real_wm_moments_exclude_invalid_and_held_out_worlds(tmp_path, monkeypatch):
    """Overflow at timeout and a masked nonfinite IK stop must both invalidate terminal rows."""
    from clab.algorithms.supermimic.config import SuperMimicConfig
    from clab.algorithms.supermimic.runner import RunConfig, SuperMimicRunner
    from clab.rl.adapter import KukaAdapter

    monkeypatch.chdir(tmp_path)
    env = ManagerBasedRlEnv(make_train_env_cfg("box_in_bin", 4, seed=17), device="cpu")
    try:
        run = RunConfig(
            compile_world_model=False, compile_policy_update=False, validation_fraction=0.25,
            warmup_steps=8, buffer_steps=8, diagnostic_interval=1,
        )
        config = SuperMimicConfig(wm_hidden=(16,), policy_hidden=(16,), critic_hidden=(8,))
        runner = SuperMimicRunner(
            env=env, adapter=KukaAdapter(env), config=config, run_config=run,
            output=tmp_path, task="box_in_bin", logger="none",
        )
        runner.collect(1)
        wm = runner.agent.wm
        assert wm.in_norm.count == wm.out_norm.count == 3
        replay = runner.buffer.data
        # World 3 remains in replay for validation. The first three worlds set the WM mean.
        features = runner.mdp.inputs(*(replay[key][0, :3] for key in ("s", "a", "context")))
        torch.testing.assert_close(wm.in_norm.mean, features.mean(0))

        env.episode_length_buf[1] = env.max_episode_length - 1
        env.sim.data.overflow[1] = 2
        arm_term(env).controller.posture[2, 0] = float("nan")
        runner.collect(1)
        assert replay["truncated"][1, 1]
        assert replay["terminated"][1, 2]
        assert env.termination_manager.get_term("nonfinite")[2]
        assert runner.adapter.post_step()[2].isfinite().all()
        assert env.sim.data.overflow[1] == 0 and runner.adapter.step_overflow[1] == 2
        assert replay["valid"][1].tolist() == [True, False, False, True]
        assert runner.physics_overflow_world_steps == 1 and runner.diverged_transitions == 1
        assert runner.reward_comparison_count == 6
        assert wm.in_norm.count == wm.out_norm.count == 4
        assert runner.agent.policy.obs_norm.count == 8

        # An entirely invalid training slice leaves both moments unchanged.
        arm_term(env).nonfinite[:3] = True
        runner.collect(1)
        assert replay["valid"][2].tolist() == [False, False, False, True]
        assert wm.in_norm.count == wm.out_norm.count == 4
        assert runner.agent.policy.obs_norm.count == 12

        env.sim.data.overflow[:2] = 2
        with pytest.raises(RuntimeError, match="Physics capacity overflow in 2 worlds"):
            runner.collect(3)
        assert runner.sim_steps == 6
        assert runner.agent.world_model_updates == 0
        runner.close()
    finally:
        env.close()


def test_contact_braking_and_nonfinite_are_per_world(cell):
    arm = arm_term(cell)
    c = arm.controller
    # Three independent events in the same host packet.
    c.q_cmd[1, 0] += c.cap[0] / c.K[0] + 0.001
    c.contact_s[1] = arm.cfg.imp.contact_timeout_s - arm.cfg.host_dt
    c.q_des[2, 0] += 0.05
    c.q_cmd[2, 0] = c.q_des[2, 0]
    c.q_cmd[3] += 2 * c.cap / c.K
    c.qdot_des[3] = 0.10
    c.command_velocity[3] = -0.02
    c.posture[3, 0] = float("nan")
    arm.apply_actions()
    assert c.infeasible.tolist() == [False, False, True, False]
    assert (c.contact_s >= arm.cfg.imp.contact_timeout_s).tolist() == [False, True, False, False]
    assert arm.would_stop_contact.tolist() == [False, True, False, False]
    assert arm.would_stop_infeasible.tolist() == [False, False, True, False]
    assert not arm.would_stop_guard.any()
    hard = arm.cfg.stop_mode == "terminate"
    assert arm.stopped.tolist() == [False, hard, hard, True]
    assert arm.would_stop.tolist() == [False, True, True, False]
    assert not c.qdot_des[3].any() and not c.command_velocity[3].any()
    assert c.q_cmd.isfinite().all()
    # Latched failures survive subsequent good packets and another world's reset.
    c.posture[3] = c.posture[0]
    c.q_des[2, 0] = c.q_cmd[2, 0] = arm.joint_state()[0][2, 0]
    for _ in range(arm._host_substeps):
        arm.apply_actions()
    assert not arm.contact_stopped().any()
    arm.reset(torch.tensor([1]))
    assert arm.would_stop.tolist() == [False, False, True, False]
    assert arm.stopped.tolist() == [False, False, hard, True]
    assert not arm.would_stop_contact.any()
    assert arm.would_stop_infeasible.tolist() == [False, False, True, False]


@pytest.mark.gpu
def test_captured_jacobian_svd_matches_native():
    """All three reduced factors, including their signs/strides, match ATen after replay."""
    from clab.cell.control import imp_action_cfg
    from clab.control.impedance import ImpedanceController
    from clab.cuda_graphs import CapturedJacobianSVD

    stream = torch.cuda.Stream()
    worlds = 32
    with torch.cuda.stream(stream):
        ctrl = ImpedanceController(imp_action_cfg(dtype=torch.float32), worlds, stream.device)
        rng = torch.Generator(device=stream.device).manual_seed(42)
        q = torch.randn((worlds, 7), device=stream.device, generator=rng)
        q[0].zero_()  # Straight arm at the kinematic singularity.
        frames = ctrl.arm.frames(q)
        tip, _ = ctrl.arm.tip_pose(frames)
        jac = ctrl.scale[None, :, None] * ctrl.arm.jacobian(frames, tip)
        svd = CapturedJacobianSVD(worlds, stream)
        static = jac.clone()
        svd(static)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = svd(static)
        for matrix in (jac, jac * 0):
            static.copy_(matrix)
            graph.replay()
            native = torch.linalg.svd(matrix, full_matrices=False)
            for actual, expected in zip(captured, native, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)
        stream.synchronize()
        svd.close()


@pytest.mark.gpu
def test_substep_replay_shares_one_warp_workspace():
    """A warm policy step, including an autoreset, should reuse the captured physics pages."""
    import ctypes

    import warp as wp

    from clab.simulation import configure_cuda_graph

    driver = ctypes.CDLL("libcuda.so.1")

    def graph_bytes():
        torch.cuda.synchronize()
        value = ctypes.c_uint64()
        # CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT, per process and device.
        assert driver.cuDeviceGetGraphMemAttribute(0, 0, ctypes.byref(value)) == 0
        return value.value

    env = ManagerBasedRlEnv(make_train_env_cfg("box_in_bin", 4, play=True), device="cuda:0")
    try:
        configure_cuda_graph(env, "substeps")
        graph = env._clab_substep_graph
        assert graph.stream.cuda_stream == wp.get_stream(env.sim.wp_device).cuda_stream
        env.reset()
        env.episode_length_buf[0] = env.max_episode_length - 1
        after_reset = graph_bytes()
        _, reward, _, truncated, _ = env.step(torch.zeros(4, 7, device=env.device))
        assert truncated[0]
        assert torch.isfinite(reward).all()
        assert graph_bytes() <= after_reset
    finally:
        env.close()


def test_runner_weights_stop_rates_and_returns_by_completed_episodes():
    from types import SimpleNamespace

    from clab.algorithms.supermimic.runner import SuperMimicRunner

    empty = (0,) * 7
    batch_a = torch.tensor([(2, 1, 1, 1, 1, 0, 7.0), empty, empty])
    batch_b = torch.tensor([empty, (1, 0, 1, 0, 0, 1, 2.0), empty])
    rates = SuperMimicRunner._log_values(SimpleNamespace(episode_records=[batch_a, batch_b]), {})
    assert rates["Episode_Metrics/type_0_mean_return"] == 3.5
    assert rates["Train/would_stop_rate"] == 2 / 3
    assert rates["Train/would_stop_guard_rate"] == rates["Train/would_stop_contact_rate"] == 1 / 3
    assert rates["Episode_Metrics/type_1_would_stop_infeasible_rate"] == 1
    assert not any("type_2" in key for key in rates)


def test_masked_manager_reset_matches_sparse(tmp_path, monkeypatch):
    """Run a mixed terminal step twice, replacing only the sparse mjlab reset with its graph body."""
    from types import SimpleNamespace

    import mujoco
    import numpy as np
    from torch.utils._python_dispatch import TorchDispatchMode

    from clab.env.make import EPISODE_SEEDS
    from clab.rl.resets import snapshot
    from clab.simulation import _MaskedReset

    worlds = 8
    ids = torch.arange(worlds)
    seeds = 3 * ids + 1
    categories = (ids % 3 != 0).long()
    ending = torch.tensor([0, 1, 2, 4, 6])
    path = tmp_path / "bank.pt"
    source = ManagerBasedRlEnv(make_train_env_cfg("box_in_bin", worlds, play=True), device="cpu")
    try:
        reset_episodes(source, seeds.tolist())
        native = snapshot(source, ids)
        rows = {name: field.clone() for name, field in native.items()}
        rows["qpos"][:, source.scene["robot"].indexing.joint_q_adr[1]] += (ids + 1) * 0.006
        rows["gripper_goal"].fill_(0.8)
        rows["gripper_target"].fill_(0.63)
        torch.save(
            dict(
                task="box_in_bin",
                categories=["grasped"],
                states={"grasped": rows},
                meta=dict(controller="imp", physics_dt=source.physics_dt, policy_dt=source.step_dt),
            ),
            path,
        )
    finally:
        source.close()

    class SyncReads(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func not in (
                torch.ops.aten._local_scalar_dense.default,
                torch.ops.aten.nonzero.default,
            )
            return func(*args, **(kwargs or {}))

    envs = [
        ManagerBasedRlEnv(make_train_env_cfg("box_in_bin", worlds, bank=path), device="cpu")
        for _ in range(2)
    ]
    try:
        sparse, masked = envs
        arm_term(masked).capture_solver = lambda jac: torch.linalg.svd(jac, full_matrices=False)
        event_cfg = masked.event_manager.get_term_cfg("reset_from_bank")
        event = event_cfg.func
        for env in envs:
            env.reset(seed=31)
            hold = env.termination_manager.get_term_cfg("success")
            hold.params["predicate"] = lambda _env: ids == 1
            hold.func.counter[1] = hold.func.required_steps - 1
            env.episode_length_buf[[0, 2, 4, 6]] = env.max_episode_length - 1
            arm_term(env).would_stop_guard[2] = True
            arm_term(env).would_stop_contact[4] = True
            env.sim.data.overflow[4] = 2
        event.prepare_masked_pool(event_cfg.params["task"], 7)
        # The sparse manager selects bank rows by seed and runs the native sampler
        # for category zero. Feed the graph the corresponding finite prefix in reset order.
        sparse.event_manager.get_term_cfg("reset_from_bank").params["category"] = categories
        sparse.extras[EPISODE_SEEDS] = seeds
        prefix = event.masked_pool.rows
        banked = categories[ending].bool()
        bank_rows = seeds[ending] % worlds
        prefix["category"][: len(ending)] = categories[ending]
        prefix["source"][: len(ending)] = torch.where(banked, bank_rows, -1)
        for key in ("qpos", "mocap_pos", "mocap_quat", "gripper_goal", "gripper_target"):
            selected = native[key][ending].clone()
            selected[banked] = rows[key][bank_rows[banked]]
            prefix[key][: len(ending)] = selected

        def apply_masked(reset_ids):
            masked.sim.reset(reset_ids)
            state = SimpleNamespace(env=masked, event=event, mask=masked.reset_buf)
            with SyncReads():
                masked.extras["log"].update(_MaskedReset.apply(state))
            for sensor in masked.scene.sensors.values():
                sensor._invalidate_cache()

        action = torch.linspace(-1, 1, worlds * 7).view(worlds, 7)
        steps = []
        with monkeypatch.context() as graph:
            graph.setattr(masked, "_reset_idx", apply_masked)
            graph.setattr(masked.recorder_manager, "record_pre_reset", lambda _ids: None)
            for env in envs:
                torch.manual_seed(93)
                steps.append(env.step(action))
        baseline, actual = steps
        torch.testing.assert_close(actual[:4], baseline[:4], rtol=0, atol=0)
        for name, value in baseline[4]["log"].items():
            torch.testing.assert_close(
                torch.as_tensor(actual[4]["log"][name]), torch.as_tensor(value)
            )
        torch.testing.assert_close(actual[4]["stop_causes"], baseline[4]["stop_causes"])
        assert masked.reset_buf.tolist() == [True, True, True, False, True, False, True, False]
        torch.testing.assert_close(event.category[ending], categories[ending])
        torch.testing.assert_close(event.source_row[ending], torch.where(banked, bank_rows, -1))
        assert masked._kuka_transition.overflow[4] == 2 and masked.sim.data.overflow[4] == 0
        for field in ("state", "native_candidate", "overflow"):
            torch.testing.assert_close(
                getattr(masked._kuka_transition, field),
                getattr(sparse._kuka_transition, field),
                rtol=0,
                atol=0,
            )
        torch.testing.assert_close(
            masked.reward_manager._episode_sums, sparse.reward_manager._episode_sums
        )
        torch.testing.assert_close(
            masked.metrics_manager._step_count, sparse.metrics_manager._step_count
        )
        torch.testing.assert_close(masked.episode_length_buf, sparse.episode_length_buf)
        arm = arm_term(masked)
        q, _ = arm.joint_state()
        p, r = arm.controller.tcp_pose(q)
        reset = masked.reset_buf
        torch.testing.assert_close(arm.policy_tcp_pose(), IiwaKinematics.tcp_pose(q))
        torch.testing.assert_close(arm.controller.setpoint_position[reset], p[reset])
        torch.testing.assert_close(arm.controller.setpoint_rotation[reset], r[reset])
        # Reconstruct cabinet damping from the full nominal mass matrices of the *restored* poses.
        model = masked.sim.mj_model
        data = mujoco.MjData(model)
        mass = np.empty((model.nv, model.nv))
        for row in ids[reset]:
            data.qpos[:] = masked.sim.data.qpos[row].numpy()
            mujoco.mj_forward(model, data)
            mujoco.mj_fullM(model, data, mass)
            expected = (
                2 * (arm.controller.K * arm.controller.tensor(mass.diagonal()[arm.dofs])).sqrt()
            )
            expected[6] = 17.0
            torch.testing.assert_close(arm.cabinet.D[row], expected, rtol=0, atol=0)
        history = masked.obs_buf["actor"].reshape(worlds, 5, -1)
        assert torch.equal(history[reset], history[reset, :1].expand(-1, 5, -1))
        # An explicit partial reset can change the plant without advancing the policy clock.
        row = ids[3:4]
        masked.sim.data.qpos[row, arm._arm_qadr[1]] += 0.2
        arm.invalidate_policy_frames()
        previous = arm.policy_geometry()[1].clone()
        event_cfg.params["category"] = 0
        masked.reset(env_ids=row)
        q, _ = arm.joint_state()
        torch.testing.assert_close(arm.policy_tcp_pose(), IiwaKinematics.tcp_pose(q))
        assert (arm.policy_geometry()[1][row] - previous[row]).norm() > 0.01
    finally:
        for env in envs:
            env.close()


@pytest.mark.gpu
def test_captured_endpoint_matches_eager_signals(monkeypatch, tmp_path):
    """Compare graph outputs to the same integrated plant before a mixed autoreset."""
    from clab.control.actions import ImpCartesianAction
    from clab.rl.resets import snapshot
    from clab.simulation import configure_cuda_graph

    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
    # This recorded arm pose puts the principal rotation vector on a half-turn
    # branch. The native and learner TF32 chains can give opposite signs here.
    bank = tmp_path / "bank.pt"
    source = ManagerBasedRlEnv(make_train_env_cfg("box_in_bin", 1, play=True), device="cpu")
    try:
        reset_episodes(source, [0])
        rows = snapshot(source, torch.tensor([0]))
        rows["qpos"][:, arm_term(source)._arm_qadr] = torch.tensor(
            [
                -0.2353740185,
                0.7208640575,
                -0.0576215275,
                -1.5765463114,
                0.0509428307,
                0.8456726074,
                -0.2013231963,
            ]
        )
        torch.save(
            dict(
                task="box_in_bin",
                categories=["pre_grasp"],
                states={"pre_grasp": rows},
                meta=dict(controller="imp", physics_dt=source.physics_dt, policy_dt=source.step_dt),
            ),
            bank,
        )
    finally:
        source.close()
    env = ManagerBasedRlEnv(make_train_env_cfg("box_in_bin", 4, bank=bank), device="cuda:0")
    try:
        arm = arm_term(env)
        hold = env.termination_manager.get_term_cfg("success")
        predicate = hold.params["predicate"]
        candidate = torch.zeros(4, dtype=torch.bool, device=env.device)
        force = torch.tensor([False, True, True, False], device=env.device)

        def sampled_candidate(cell):
            # Preserve the one native evaluation and inspect its output on the same endpoint.
            candidate.copy_(predicate(cell) | force)
            return candidate

        hold.params["predicate"] = sampled_candidate
        configure_cuda_graph(env, "substeps")
        assert env.common_step_counter == 0
        assert env._kuka_measurements.step < 0
        event_cfg = env.event_manager.get_term_cfg("reset_from_bank")
        event_cfg.params["category"] = 0
        env.reset()
        event_cfg.params["category"] = None
        # The ending worlds all restore the bank pose, and the survivor keeps
        # its integrated pose. The captured FIFO reads these persistent tensors.
        event = event_cfg.func
        prefix = event.masked_pool.rows
        for key, field in event.bank.items():
            prefix[key][:3] = field[0]
        prefix["category"][:3] = 1
        prefix["source"][:3] = 0
        arm.policy_geometry()  # Exercise a cached eager pose predating the first graph replay.
        hold.func.counter[1] = hold.func.required_steps - 1
        env.episode_length_buf[[0, 3]] = env.max_episode_length - 1
        arm.would_stop_guard[3] = True
        endpoint = env._clab_endpoint
        replay = endpoint.replay
        expected = {}

        def compare_endpoint():
            previous = hold.func.counter.clone()
            done, reward = replay()
            q = arm.joint_state()[0]
            live_frames = IiwaKinematics.frames(q)
            frames, p, rotation = arm.policy_geometry()
            torch.testing.assert_close(frames, live_frames, rtol=0, atol=0)
            torch.testing.assert_close(
                (p, rotation), IiwaKinematics.tcp_from_frames(live_frames), rtol=0, atol=0
            )
            torch.testing.assert_close(
                arm.policy_tcp_pose()[1], IiwaKinematics.tcp_pose(q)[1], rtol=0, atol=0
            )
            counter = torch.where(candidate & ~arm.stopped, previous + 1, 0)
            success = counter >= hold.func.required_steps
            timeout = (env.episode_length_buf >= env.max_episode_length) & ~success & ~arm.stopped
            torch.testing.assert_close(hold.func.counter, counter)
            torch.testing.assert_close(done, success | timeout | arm.stopped)
            torch.testing.assert_close(env.termination_manager.get_term("success"), success)
            torch.testing.assert_close(env.termination_manager.time_outs, timeout)
            # Re-evaluate the pure reward terms only; keep manager episode sums and the hold untouched.
            total = torch.zeros_like(reward)
            env._kuka_measurements.step = -1
            for name in env.reward_manager.active_terms:
                cfg = env.reward_manager.get_term_cfg(name)
                value = cfg.func(env, **cfg.params)
                total += torch.nan_to_num(
                    value * cfg.weight * env.step_dt, nan=0.0, posinf=0.0, neginf=0.0
                )
            torch.testing.assert_close(reward, total, rtol=0, atol=1e-6)
            expected.update(
                counter=counter,
                success=success,
                timeout=timeout,
                done=done.clone(),
                reward=total,
                warnings=arm.would_stop.clone(),
            )
            return done, reward

        monkeypatch.setattr(endpoint, "replay", compare_endpoint)
        action = torch.linspace(-1, 1, 28, device=env.device).view(4, 7)
        _, reward, terminated, timed_out, extras = env.step(action)
        torch.testing.assert_close(reward, expected["reward"], rtol=0, atol=1e-6)
        torch.testing.assert_close(terminated, expected["success"])
        torch.testing.assert_close(timed_out, expected["timeout"])
        assert expected["done"].tolist() == [True, True, False, True]
        torch.testing.assert_close(
            hold.func.counter, expected["counter"].masked_fill(expected["done"], 0)
        )
        assert hold.func.counter[2] == 1
        log = extras["log"]
        for field, value in (
            ("episodes", expected["done"].sum()),
            ("successes", expected["success"].sum()),
            ("would_stops", (expected["warnings"] & expected["done"]).sum()),
            ("return_sum", expected["reward"][expected["done"]].sum()),
        ):
            torch.testing.assert_close(log[f"Episode_Metrics/type_0_{field}"], value)
        q = arm.joint_state()[0]
        torch.testing.assert_close(
            arm.policy_tcp_pose(), IiwaKinematics.tcp_pose(q), rtol=0, atol=0
        )
        done = expected["done"]
        assert event.category.tolist() == [1, 1, 0, 1]
        native_p, native_r = arm.controller.tcp_pose(q)
        torch.testing.assert_close(arm.controller.setpoint_position[done], native_p[done])
        torch.testing.assert_close(arm.controller.setpoint_rotation[done], native_r[done])
        arm.process_actions(action)
        target = (arm.controller.target_position.clone(), arm.controller.target_rotation.clone())
        ImpCartesianAction.process_actions(arm, action)
        torch.testing.assert_close(
            target, (arm.controller.target_position, arm.controller.target_rotation), rtol=0, atol=0
        )
    finally:
        env.close()


@pytest.mark.parametrize(("task", "entity"), [
    ("box_in_bin", "box"), ("banana", "banana"), ("shelf_place", "bowl"),
    ("square", "nut"), ("mug_hang", "mug"), ("drawer", "pod"),
    ("knob_turn", None), ("door_open", None),
])
def test_object_fall_timeout(task, entity):
    assert "object_fell" not in make_train_env_cfg(task, 2, play=True).terminations
    terms = make_train_env_cfg(task, 2).terminations
    if entity is None:
        assert "object_fell" not in terms
        return
    term = terms["object_fell"]
    assert term.time_out
    pos = torch.tensor([[0, 0, -0.30], [0, 0, 0.05], [0, 0, -0.25]])
    env = SimpleNamespace(scene={entity: SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos))})
    assert term.func(env, **term.params).tolist() == [True, False, False]
