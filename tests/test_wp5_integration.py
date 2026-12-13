"""Exercise the registered KUKA environments, latency and exported actors on CPU.

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run pytest -qs tests/test_wp5_integration.py

Two-world rollouts use native category-zero layouts, SI units and iiwa_link_0.
The FP32 deployment checks write small untrained actors to pytest's temp directory.
"""

import argparse
import subprocess
import sys
from contextlib import closing

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_from_matrix

from clab.algorithms.supermimic.inference import load_policy
from clab.algorithms.supermimic.networks import ACTOR_INPUT_NORMALIZATION, Policy, WorldModel
from clab.cli import evaluate, main, resets, train
from clab.control.actions import arm_term
from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.export import DeployedKukaPolicy
from clab.rl.reset_categories import Category, categories_for
from clab.rl.tasks.drawer.binding import DrawerAdapter
from clab.rl.terms import actor_observation

EASY = ("box_in_bin", "banana", "shelf_place", "knob_turn", "door_open")
NEW = ("square", "mug_hang", "drawer")
TASKS = EASY + NEW


def test_reset_cli_and_bank_categories(capsys):
    with pytest.raises(SystemExit) as result:
        main(["resets", "collect", "--help"])
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    parser = argparse.ArgumentParser()
    resets.add_arguments(parser)
    for task in TASKS:
        assert task in help_text
        args = parser.parse_args(["--task", task, "--per-category", "1", "--out", "bank.pt"])
        assert args.task == task
        categories = categories_for(task)
        assert len(categories) == {"drawer": 10, "square": 6}.get(task, 5)
        assert list(categories).index("approach") == list(categories).index("pre_grasp") - 1
        assert categories["approach"] == Category(
            "pick_approach", "approach", alternate_midpoint="pick_descend"
        )
        assert all(category.phase for category in categories.values())


@pytest.mark.parametrize(("flag", "expected"), [("0,1", (0, 1)), ("1", (1,))])
def test_control_latency_cli(flag, expected):
    for module, required in ((train, []), (evaluate, ["--checkpoint", "model.pt", "--bank", "bank.pt"])):
        parser = argparse.ArgumentParser()
        module.add_arguments(parser)
        args = parser.parse_args(["--task", "drawer", "--control-latency", flag, *required])
        assert args.control_latency == expected


def _check_imagination(mdp, state, context, history, latency):
    """An issued action reaches the TCP setpoint exactly one tick later on delayed rows."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = WorldModel(mdp, hidden=(8,)).requires_grad_(False)
        # A small nonzero head exercises gradients through the predicted plant increments.
        torch.nn.init.normal_(model.net[-1].weight, std=1e-4)
    first = torch.full((len(state), 7), 0.01, requires_grad=True)
    for step, issued in enumerate((first, -torch.ones_like(first))):
        features, setpoint, tendon = mdp.command_inputs(state, issued, context)
        delta = model.predict_delta(features)
        endpoint, reward, _, history = mdp.imagine_endpoint(
            state, issued, context, history, delta, setpoint, tendon
        )
        torch.testing.assert_close(model.step(state, issued, context), endpoint, atol=1e-6, rtol=0)
        assert history.shape == (len(state), mdp.obs_dim)
        assert torch.isfinite(history).all() and torch.isfinite(reward).all()
        gradient, = torch.autograd.grad(reward.sum(), first, retain_graph=True)
        assert torch.isfinite(gradient).all()
        position = mdp.state.get(endpoint, "setpoint_position")
        gradient, = torch.autograd.grad(position.sum(), first, retain_graph=True)
        assert torch.isfinite(gradient).all()
        if step == 0:
            assert torch.count_nonzero(gradient[latency]) == 0
            assert (gradient[~latency, :3].abs() > 0).all()
        else:
            assert (gradient[latency, :3].abs() > 0).all()
        state = endpoint
    return gradient[latency, :3].abs().max().item()


@pytest.mark.parametrize(("task", "play", "latency_steps"), [
    *((task, False, (0, 1)) for task in TASKS),
    *((task, True, (1,)) for task in TASKS),
    *((task, True, (0, 1)) for task in NEW),
    *((task, play, (0,)) for task in NEW for play in (False, True)),
])
def test_environment_and_imagination(task, play, latency_steps):
    cfg = make_train_env_cfg(task, 2, play=play, latency_steps=latency_steps, episode_seeds=[3, 11])
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        obs, _ = env.reset()
        adapter = DrawerAdapter(env) if task == "drawer" else KukaAdapter(env)
        mdp = adapter.mdp
        state, context = adapter.read(obs)
        assert env.observation_manager.group_obs_dim["critic"] == (mdp.critic_dim,)
        critic = mdp.critic_features(state, context, obs["actor"])
        torch.testing.assert_close(obs["critic"], critic, rtol=0, atol=0)
        edited = state.clone()
        mdp.state.get(edited, "clock").add_(90)
        torch.testing.assert_close(mdp.critic_features(edited, context, obs["actor"]), critic, rtol=0, atol=0)
        if task != "drawer":
            mdp.state.get(edited, "success_count").add_(1)
            change = mdp.critic_features(edited, context, obs["actor"]) - critic
            assert change.ne(0).sum(dim=-1).tolist() == [1, 1]
            assert change.sum(dim=-1).tolist() == [1.0, 1.0]
        print(f"{task} play={play} latency={latency_steps} critic_width={mdp.critic_dim} "
              "env_critic_delta_max=0 clock_delta_max=0")
        error = adapter.validate_observation(state, context, obs["actor"])
        if 1 in latency_steps:
            latency = mdp.context.get(context, "latency")[:, 0].bool()
            assert set(latency.tolist()) == set(latency_steps)
            torch.testing.assert_close(latency, arm_term(env).latency)
            gradient = _check_imagination(mdp, state, context, obs["actor"], latency)
            print(f"{task} play={play} latency={latency_steps} delayed_tcp_grad_max={gradient:.9g}")

        action = torch.linspace(-0.25, 0.25, 14).reshape(2, 7)
        for issued in (action, -action):
            history = obs["actor"]
            obs, reward, terminated, truncated, _ = env.step(issued)
            assert torch.isfinite(reward).all() and not (terminated | truncated).any()
            assert not adapter.step_overflow.any()
            state, context = adapter.read(obs)
            torch.testing.assert_close(mdp.critic_features(state, context, obs["actor"]), obs["critic"], rtol=0, atol=0)
            error = max(error, adapter.validate_observation(state, context, obs["actor"]))
            if play:
                rebuilt = mdp.advance_obs(history, state, issued, context)
                error = max(error, (rebuilt - obs["actor"]).abs().max().item())
        assert error <= 1e-5
        print(f"{task} play={play} latency={latency_steps} actor_rebuild_max={error:.9g}")


@pytest.mark.parametrize("task", TASKS)
def test_exported_policy_matches_live_actor(task, tmp_path):
    cfg = make_train_env_cfg(task, 1, play=True, latency_steps=(1,), episode_seeds=[17])
    with closing(ManagerBasedRlEnv(cfg, device="cpu")) as env:
        obs, _ = env.reset()
        frame_dim = {"drawer": 53, "mug_hang": 54}.get(task, 51)
        extra_dim = 13 if task == "drawer" else 0
        obs_dim = 5 * frame_dim + extra_dim
        assert obs["actor"].shape == (1, obs_dim)
        checkpoint, bundle = tmp_path / "model.pt", tmp_path / "actor.pt"
        actor = Policy(obs_dim, 7, (16,), amp="none")
        generator = torch.Generator().manual_seed(7)
        actor.obs_norm.update(torch.randn(8, obs_dim, generator=generator))
        torch.save({
            "algorithm": "supermimic", "task": task, "agent": {"policy": actor.state_dict()},
            "actor_input_normalization": ACTOR_INPUT_NORMALIZATION,
            "config": {"policy_hidden": (16,), "amp": "none"},
        }, checkpoint)
        main(["export", "policy", "--checkpoint", str(checkpoint), "--output", str(bundle)])
        deployed, native = DeployedKukaPolicy(bundle), load_policy(env, checkpoint, task_name=task)
        assert (deployed.config["frame_dim"], deployed.config["history_length"]) == (frame_dim, 5)
        if extra_dim:
            assert deployed.config["extra_dim"] == extra_dim
        else:
            assert "extra_dim" not in deployed.config
        peak = 0.0
        for tick in range(6):
            measured = actor_observation(env, task)[0]
            frame = measured[:frame_dim]
            position, rotation = arm_term(env).tcp_pose()
            args = frame, position[0], quat_from_matrix(rotation)[0]
            reference_obs = obs
            if extra_dim:
                extra = measured[frame_dim:]
                if tick == 5:
                    # Make all process channels distinct to detect stale or permuted fields.
                    extra = torch.linspace(0.0, 1.0, extra_dim)
                    reference_obs = {"actor": torch.cat((obs["actor"][:, :-extra_dim], extra[None]), -1)}
                raw, _ = deployed.act(*args, extra)
            else:
                raw, _ = deployed.act(*args)
            torch.testing.assert_close(deployed.history.flatten(), obs["actor"][0, :5 * frame_dim],
                                       atol=0, rtol=0)
            reference = native(reference_obs)[0]
            torch.testing.assert_close(raw, reference, atol=1e-6, rtol=0)
            peak = max(peak, (raw - reference).abs().max().item())
            obs, _, terminated, truncated, _ = env.step(raw[None])
            assert not (terminated | truncated).any()
        print(f"{task} obs_dim={obs_dim} export_action_max={peak:.9g}")
    if task == "drawer":
        code = """
import sys
sys.modules.update(dict.fromkeys(("mjlab", "mujoco", "mujoco_warp", "warp", "rsl_rl")))
from clab.rl.export import DeployedKukaPolicy
p = DeployedKukaPolicy(sys.argv[1])
raw, _ = p.act([0.] * 53, [0.5, 0., 0.2], [1., 0., 0., 0.], list(range(13)))
assert raw.shape == (7,) and raw.isfinite().all()
"""
        subprocess.run([sys.executable, "-c", code, str(bundle)], check=True)


@pytest.mark.parametrize(("task_name", "high", "top", "top_y", "top_close"), [
    ("square", 0.012, 0.018, 0.0, 0.030),
    ("mug_hang", 0.018, 0.024, -0.001, 0.0),
    ("drawer", 0.030, 0.042, 0.0, 0.030),
])
@torch.no_grad()
def test_wp5_grasp_at_mujoco_contacts(task_name, high, top, top_y, top_close):
    """Load the compiled colliders and compare held with actual pad contact directions."""
    import mujoco
    from test_drawer_rl import _states
    from test_mug_hang_rl import held_states
    from test_square_rl import _held_state

    from clab.env.make import make_env, reset_episodes
    from clab.rl.kinematics import IiwaKinematics
    from clab.tasks import load_task

    task = load_task(task_name)
    with closing(make_env(task, num_envs=1, device="cpu")) as env:
        reset_episodes(env, [0])
        env.cfg.auto_reset = False
        adapter = KukaAdapter(env)
        mdp = adapter.mdp
        g = mdp.state.get
        _, context = adapter.read()
        if task_name == "square":
            state = _held_state(mdp, 1)
        elif task_name == "mug_hang":
            state, _ = held_states(mdp)
        else:
            state, _ = _states(mdp, 1)
            g(state, "gripper_q").copy_(state.new_tensor((0.37, 0, 0.37, -0.37) * 2))
            hand = mdp.gripper(g(state, "arm_q"), g(state, "gripper_q"))
            centres = hand.geom_position[:, list(mdp.gripper.pad_box_indices)]
            g(state, "object_position").copy_(centres.mean(1))

        model = env.sim.mj_model
        data = mujoco.MjData(model)
        data.qpos[:] = env.sim.data.qpos[0].numpy()
        robot = env.scene["robot"]
        obj = env.scene[task.objects[0]]
        moving = set(obj.indexing.geom_ids.tolist())
        sides = {
            mdp.gripper.geom_ids[geom_id]: i // 2
            for i, geom_id in enumerate(mdp.gripper.pad_box_indices)
        }
        arm = robot.indexing.joint_q_adr[:7].tolist()
        fingers = [int(model.joint("robot/" + name).qposadr[0]) for name in mdp.gripper.joint_names]
        free = obj.indexing.free_joint_q_adr.tolist()
        data.qpos[arm] = g(state, "arm_q")[0].numpy()
        position = g(state, "object_position")[0].clone()
        driver = g(state, "gripper_q")[0].clone()
        closing_direction = state.new_tensor((1, 0, 1, -1) * 2)
        # Contact tests at a loaded gap. The high pinch reaches the same side
        # walls closer to the pad tips; the press has a near-vertical normal.
        high_close = 0.030 if task_name == "drawer" else 0.004
        cases = (
            ("normal", (0, 0, 0), 0.004, 1),
            ("high", (0, 0, -high), high_close, 1),
            ("empty", (0.15, 0, 0), 0.004, 0),
            ("top", (0, top_y, -top), top_close, 0),
            ("released", (0, 0, 0), None, 0),
        )
        for name, displacement, closure, expected in cases:
            p = position + position.new_tensor(displacement)
            q = torch.zeros_like(driver) if closure is None else driver + closure * closing_direction
            g(state, "object_position")[0].copy_(p)
            g(state, "gripper_q")[0].copy_(q)
            data.qpos[fingers] = q.numpy()
            data.qpos[free] = [*p.tolist(), 1, 0, 0, 0]
            mujoco.mj_forward(model, data)
            touching, top_contact = set(), set()
            for contact in data.contact:
                a, b = contact.geom
                if contact.dist > 0 or (a in moving) == (b in moving):
                    continue
                finger = b if a in moving else a
                if finger in sides:
                    touching.add(sides[finger])
                    if abs(contact.frame[2]) > 0.7:
                        top_contact.add(sides[finger])
            if expected:
                assert touching == {0, 1} and not top_contact
            elif name == "top":
                assert top_contact and top_contact == touching
            else:
                assert not touching
            if task_name == "drawer":
                frames = IiwaKinematics.frames(g(state, "arm_q"))
                end = mdp._endpoint(state, context, frames)
                held, opening = end.held, end.opening
            else:
                held, opening = mdp._grasp(state, mdp._pose(state, context))
            assert held.item() == expected
            print(f"{task_name} {name}: held={held.item():g} gap_mm={opening.item() * 1000:.5f} "
                  f"pad_sides={len(touching)} top_sides={len(top_contact)}")
    assert torch.cuda.is_initialized() is False
