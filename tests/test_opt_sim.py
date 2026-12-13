"""CPU parity of the FP32 collection controller and policy-step manager graphs.

Run `uv run pytest -qs tests/test_opt_sim.py`. Native CPU physics supplies the
measured plant in metres and radians in iiwa_link_0. These checks exercise the
tensor arithmetic and persistent collection state without starting CUDA.
"""

from contextlib import ExitStack, closing, nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import matrix_from_quat
from torch.fx.experimental.proxy_tensor import make_fx

from clab import simulation as sim
from clab.control.actions import ImpCartesianAction, arm_term
from clab.env.make import EPISODE_SEEDS, reset_episodes
from clab.env.task import write_state
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.resets import snapshot
from clab.rl.tasks.drawer.binding import capture_process
from clab.tasks.drawer import task as drawer
from clab.tasks.sweep.task import CORNERS


@pytest.fixture(autouse=True)
def _cpu_only():
    assert not torch.cuda.is_initialized()
    yield
    assert not torch.cuda.is_initialized()


def test_endpoint_nested_constants():
    cache = sim._EndpointConstants()
    like = torch.empty(0)
    centres = [[0.01, 0.02], [-0.01, -0.02]]
    with cache:
        first = like.new_tensor(centres)
        assert like.new_tensor(((0.01, 0.02), [-0.01, -0.02])) is first
        centres[0][0] = 0.03
        assert like.new_tensor(centres) is not first
    torch.testing.assert_close(first, torch.tensor([[0.01, 0.02], [-0.01, -0.02]]))
    assert len(cache.tensors) == 2


def test_endpoint_cpu_constants():
    calls = []

    class MockTransfer(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.to:
                calls.append(args[0])
                return args[0].clone()
            return func(*args, **(kwargs or {}))

    cache = sim._EndpointConstants()
    device = torch.device("cuda:0")
    with MockTransfer(), cache:
        first = CORNERS.to(device)
        assert CORNERS.to(device=device, dtype=CORNERS.dtype) is first
        assert len(calls) == 1
        assert CORNERS.to(device, torch.float64) is not first
        assert CORNERS.to(device, copy=True) is not first
        assert CORNERS.to(device, None, False, True) is not first
        grad = CORNERS.clone().requires_grad_()
        assert grad.to(device) is not grad.to(device)
        assert len(calls) == 6
    assert cache.tensors[id(CORNERS), device, CORNERS.dtype][0] is CORNERS
    with cache:
        assert CORNERS.to("cpu") is CORNERS
        assert CORNERS.to(torch.float64).dtype == torch.float64
    assert len(cache.tensors) == 2


@pytest.mark.parametrize("task", ["box_in_bin", "door_open", "drawer"])
@torch.no_grad()
def test_controller_against_upstream(task, monkeypatch, record_property):
    """Compare both controllers on the same upstream plant sample at every 1 ms tick."""
    env = ManagerBasedRlEnv(make_train_env_cfg(task, 2, seed=31), device="cpu")
    try:
        reset_episodes(env, [17, 53])
        arm = arm_term(env)
        # The native action normally stops the entire batch on infeasibility.
        # Read that flag at each tick to compare it with training's latched warning.
        native = ImpCartesianAction(replace(arm.cfg, contact_stop=False), env)
        causes = torch.zeros(3, 2, dtype=torch.bool)
        maxima = {}

        def compare(name, actual, expected):
            # One wall is unbounded. Equal signed infinities contribute zero.
            delta = torch.where(actual == expected, 0, (actual - expected).abs()).max().item()
            assert delta <= 1e-5, (name, delta)
            maxima[name] = max(maxima.get(name, 0.0), delta)

        apply = arm.apply_actions

        def compare_tick():
            native.apply_actions()
            plant = env.sim.data.qfrc_applied
            torque = plant[:, native._dofs].clone()
            # The shadow action writes to this same plant; prove the training
            # action issues both commands itself before physics consumes them.
            plant[:, arm._dofs] = torch.nan
            tendon = arm._entity.data.tendon_len_target
            tendon[:, arm.tendon_ids] = torch.nan
            apply()
            compare("tendon_target", tendon[:, arm.tendon_ids], native._gripper_target)
            compare("torque", plant[:, arm._dofs], torque)
            for key in ("q_des", "q_cmd", "setpoint_position", "setpoint_rotation"):
                compare(key, getattr(arm.controller, key), getattr(native.controller, key))
            compare("guard_margins", arm.guard_margins, native.guard_margins)
            compare("gripper_target", arm._gripper_target, native._gripper_target)
            causes[0] |= native.guard.frozen
            causes[1] |= native.controller.contact_s >= arm.cfg.imp.contact_timeout_s
            causes[2] |= native.controller.infeasible
            flags = torch.stack(
                (arm.would_stop_guard, arm.would_stop_contact, arm.would_stop_infeasible)
            )
            assert torch.equal(flags, causes)
            assert torch.equal(arm.would_stop, causes.any(0))
            assert not (arm.nonfinite | arm.stopped).any()

        monkeypatch.setattr(arm, "apply_actions", compare_tick)
        actions = torch.randn(4, 2, 7, generator=torch.Generator().manual_seed(29))
        for action in actions:
            native.process_actions(action)
            _, _, terminated, truncated, _ = env.step(action)
            assert not (terminated | truncated).any()
        print(task, "controller_max_abs", maxima)
        record_property("controller_max_abs", max(maxima.values()))
    finally:
        env.close()


def _cpu_capture(env, fn):
    """Trace actual ATen kernels; keep the returned and published graph buffers at fixed addresses."""
    targets = []
    result = []

    def record():
        value = fn()
        result.append(value)
        if value is not None:
            targets.append(value)
        # Native graphs leave the metric snapshot and FK intermediates at their
        # capture addresses. Expose these Python-held values to the CPU trace.
        transition = env._kuka_transition
        targets.extend((transition.state, transition.native_candidate, transition.overflow))
        targets.extend(arm_term(env)._policy_frames)
        return tuple(targets)

    kernels = make_fx(record)()

    def replay():
        for target, output in zip(targets, kernels(), strict=True):
            if target.data_ptr() != output.data_ptr():
                target.copy_(output)

    return SimpleNamespace(replay=replay), result[0]


def _cpu_physics(env):
    for _ in range(env.cfg.decimation):
        env._sim_step_counter += 1
        env.action_manager.apply_action()
        env.scene.write_data_to_sim()
        env.sim.step()
        env.scene.update(dt=env.physics_dt)
        env.metrics_manager.compute_substep()


def _cpu_masked_reset(env):
    state = env._clab_masked_reset
    state.mask.copy_(env.reset_buf)
    env.sim.reset(state.mask.nonzero().flatten())
    env.extras["log"].update(sim._MaskedReset.apply(state))
    for sensor in env.scene.sensors.values():
        sensor._invalidate_cache()


@pytest.mark.parametrize(
    "task",
    [
        "box_in_bin",
        "banana",
        "shelf_place",
        "square",
        "mug_hang",
        "knob_turn",
        "door_open",
        "drawer",
        "sweep",
    ],
)
@torch.no_grad()
def test_captured_manager_operations(task, monkeypatch):
    """Exercise graph routing, persistent endpoints, noise and a five-frame wrap at autoreset."""
    latency = (1,) if task == "knob_turn" else (0,)
    with ExitStack() as stack:
        eager, graphed = [
            stack.enter_context(
                closing(
                    ManagerBasedRlEnv(
                        make_train_env_cfg(task, 2, seed=31, latency_steps=latency), device="cpu"
                    )
                )
            )
            for _ in range(2)
        ]
        event_cfg = graphed.event_manager.get_term_cfg("reset_from_bank")
        event = event_cfg.func
        event.prepare_masked_pool(event_cfg.params["task"], 31)
        stream = SimpleNamespace(wait_stream=lambda _: None)
        graphed._clab_substep_graph = SimpleNamespace(stream=stream)
        monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
        monkeypatch.setattr(sim, "_capture_graph", lambda stream, fn: _cpu_capture(graphed, fn))
        stamps = []
        compute = graphed.termination_manager.compute

        def record_stamp():
            stamps.append(graphed.common_step_counter)
            return compute()

        counter = graphed.common_step_counter
        monkeypatch.setattr(graphed.termination_manager, "compute", record_stamp)
        endpoint = graphed._clab_endpoint = sim._EndpointSignals(graphed)
        assert stamps == [-2, -3, -4] and graphed.common_step_counter == counter
        assert endpoint.transition_outputs is not None
        graphed._clab_policy_io = sim._PolicyStepIO(graphed, stream, endpoint.constants)
        graphed._clab_masked_reset = SimpleNamespace(
            env=graphed, event=event, mask=torch.zeros(2, dtype=torch.bool), recorder_graph=None
        )
        monkeypatch.setattr(sim, "_replay_substeps", _cpu_physics)
        monkeypatch.setattr(sim, "_autoreset_masked", _cpu_masked_reset)

        for env in (eager, graphed):
            reset_episodes(env, [17, 53])
        # Give the fixed-shape FIFO the same category-zero layout eager's seeded
        # reset will give row zero, without disturbing the surviving row.
        source = snapshot(eager, torch.tensor([0]))
        for key, target in event.masked_pool.rows.items():
            if key in source:
                target[:1].copy_(source[key])
        del graphed.extras[EPISODE_SEEDS]

        previous = None
        retained = None
        for step, action in enumerate(
            torch.randn(7, 2, 7, generator=torch.Generator().manual_seed(42))
        ):
            if step == 3:
                for env in (eager, graphed):
                    env.episode_length_buf[0] = env.max_episode_length - 1
                    env.sim.data.overflow[0] = 2
            if step == 2 and task == "drawer":
                for env in (eager, graphed):
                    # Stage 1 in the tray advances the consecutive release counter
                    # exactly once per completed policy step until the timeout.
                    fixture = env.scene["drawer"].data
                    slide = fixture.joint_pos[0, 0]
                    local = torch.tensor([slide, 0.0, 0.035])
                    p = (
                        fixture.root_link_pos_w[:1]
                        + matrix_from_quat(fixture.root_link_quat_w[:1]) @ local
                    )
                    write_state(
                        env, "pod", torch.tensor([0]), p, env.scene["pod"].data.root_link_quat_w[:1]
                    )
                    drawer.process(env).stage[0] = 1
            rng = torch.get_rng_state()
            expected = eager.step(action)
            after = torch.get_rng_state()
            torch.set_rng_state(rng)
            actual = sim._step_with_substep_graph(graphed, action)
            assert torch.equal(after, torch.get_rng_state())
            torch.testing.assert_close(actual[:4], expected[:4], atol=0, rtol=0)
            for key in ("action", "prev_action", "prev_prev_action"):
                torch.testing.assert_close(
                    getattr(graphed.action_manager, key),
                    getattr(eager.action_manager, key),
                    atol=0,
                    rtol=0,
                )
            for key in ("state", "native_candidate", "overflow"):
                torch.testing.assert_close(
                    getattr(graphed._kuka_transition, key),
                    getattr(eager._kuka_transition, key),
                    atol=0,
                    rtol=0,
                )
            assert graphed._kuka_transition.step == step + 1
            torch.testing.assert_close(
                graphed.metrics_manager._step_count,
                eager.metrics_manager._step_count,
                atol=0,
                rtol=0,
            )
            if task == "drawer":
                rows = torch.arange(2)
                torch.testing.assert_close(
                    capture_process(graphed, rows), capture_process(eager, rows), atol=0, rtol=0
                )
                if step in (2, 3):
                    count = graphed._kuka_mdp_capture.layout.get(
                        graphed._kuka_transition.state, "release_count"
                    )
                    assert count[0].item() == step - 1
                    assert drawer.process(graphed).release_count[0].item() == (step == 2)
            if retained is not None:
                for tensor, saved in retained:
                    assert torch.equal(tensor, saved)
            if step == 3:
                assert actual[3].tolist() == [True, False]
                assert graphed._kuka_transition.overflow[0] == 2
                retained = [
                    (value, value.clone())
                    for value in (
                        graphed._kuka_transition.state,
                        graphed._kuka_transition.native_candidate,
                        graphed._kuka_transition.overflow,
                    )
                ]
            actor = actual[0]["actor"]
            if task == "drawer":
                actor = actor[:, :-13]
            history = actor.reshape(2, 5, -1)
            if previous is not None:
                torch.testing.assert_close(history[1, :-1], previous[1, 1:], atol=0, rtol=0)
                if step == 3:
                    assert torch.equal(history[0], history[0, -1:].expand_as(history[0]))
            previous = history.clone()
