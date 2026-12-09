"""Exercise the KUKA policy-step boundary on CPU with native seeded layouts.

Run `uv run pytest tests/test_rl_env.py`. Two to four worlds cover FP32 soft
stops, FP64 hard stops, per-world dynamics and terminal accounting. Joint units
are radians, and positions are metres in iiwa_link_0. No bank files are needed.
"""

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv

from clab.cell.names import HOME_POSE_DEG
from clab.control.actions import arm_term
from clab.env.make import reset_episodes
from clab.eval.dynamics import DERIVED, FIELDS, EvalDynamics, movable_bodies, sample
from clab.rl.env_cfg import make_train_env_cfg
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
        assert observed["critic"].shape == (2, state_dim + context_dim + 195)
        assert adapter.validate_observation(post, context, observed["actor"]) <= 1e-5
        rebuilt = mdp.integrate(state, mdp.targets(state, post), action, context)
        torch.testing.assert_close(rebuilt, post, atol=1e-5, rtol=0)
    finally:
        env.close()


@pytest.mark.parametrize("play", [False, True], ids=["training", "play"])
def test_shelf_startup_contact_capacity(play):
    """The unplaced shelf scene must fit every sensor's matches during graph warmup."""
    import mujoco
    from mjlab.scene import Scene

    cfg = make_train_env_cfg("shelf_place", play=play)
    model = Scene(cfg.scene, device="cpu").compile()
    data = mujoco.MjData(model)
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
    assert observations["actor"].shape == (4, 195)
    assert observations["critic"].shape[-1] == 446
    assert torch.equal(observations["critic"][:, -195:], observations["actor"])
    clean = actor_observation(env, "box_in_bin")
    newest = observations["actor"][:, -39:]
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

    fields = ("episodes", "successes", "would_stops", "guard_stops", "contact_stops",
              "infeasible_stops", "return_sum")

    def record(rows):
        return {f"Episode_Metrics/type_{i}_{k}": torch.tensor(v)
                for i, values in enumerate(rows) for k, v in zip(fields, values, strict=True)}

    empty = (0,) * 7
    batch_a = record([(2, 1, 1, 1, 1, 0, 7.0), empty, empty])
    batch_b = record([empty, (1, 0, 1, 0, 0, 1, 2.0), empty])
    rates = SuperMimicRunner._category_metrics(SimpleNamespace(episode_records=[batch_a, batch_b]))
    assert rates["Episode_Metrics/type_0_mean_return"] == 3.5
    assert rates["Train/would_stop_rate"] == 2 / 3
    assert rates["Train/would_stop_guard_rate"] == rates["Train/would_stop_contact_rate"] == 1 / 3
    assert rates["Episode_Metrics/type_1_would_stop_infeasible_rate"] == 1
    assert not any("type_2" in key for key in rates)
