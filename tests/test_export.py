"""Compare the portable KUKA actor against native CPU rollouts and impedance commands.

    uv run pytest -qs tests/test_export.py

Miniature SuperMimic checkpoints and exported bundles stay in pytest's temp
directory. Positions are in metres in iiwa_link_0, and angular commands are radians.
"""

import json
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import matrix_from_quat, quat_from_matrix

from clab.algorithms.supermimic.config import SuperMimicConfig
from clab.algorithms.supermimic.inference import load_policy
from clab.algorithms.supermimic.networks import ACTOR_INPUT_NORMALIZATION
from clab.algorithms.supermimic.runner import RunConfig, SuperMimicRunner
from clab.cell.control import imp_action_cfg
from clab.cli import main
from clab.control.actions import ImpCartesianAction, arm_term
from clab.control.impedance import ImpedanceController
from clab.rl.adapter import KukaAdapter
from clab.rl.env_cfg import make_train_env_cfg
from clab.rl.export import DeployedKukaPolicy, relative_to_absolute_target
from clab.rl.terms import actor_observation


@pytest.fixture(scope="module", params=[("box_in_bin", "none"), ("knob_turn", "bf16")])
def exported(request, tmp_path_factory):
    task, amp = request.param
    directory = tmp_path_factory.mktemp(task)
    env = ManagerBasedRlEnv(make_train_env_cfg(task, 1, seed=17, play=True), device="cpu")
    try:
        runner = SuperMimicRunner(
            env=env, adapter=KukaAdapter(env), output=directory, task=task, logger="none",
            config=SuperMimicConfig(wm_hidden=(8,), policy_hidden=(32, 16), critic_hidden=(8,),
                                    amp=amp, optimizer="adam"),
            run_config=RunConfig(buffer_steps=8, warmup_steps=8, compile_world_model=False,
                                 compile_policy_update=False),
        )
        try:
            runner.collect(2)
            with patch.object(torch.cuda, "is_available", return_value=False):
                checkpoint = runner.save()
        finally:
            runner.close()
        bundle = directory / "actor.pt"
        main(["export", "policy", "--checkpoint", str(checkpoint), "--output", str(bundle)])
        yield env, task, checkpoint, bundle
    finally:
        env.close()


def test_export_matches_fp32_actor_and_native_history(exported):
    env, task, checkpoint, bundle = exported
    native = load_policy(env, checkpoint, task_name=task)
    deployed = DeployedKukaPolicy(bundle)
    saved = torch.load(bundle, map_location="cpu", weights_only=True)
    assert set(saved) == {"actor", "config", "metadata"}
    assert json.loads(json.dumps(saved["config"])) == {
        "policy_hidden": [32, 16], "obs_dim": 255, "frame_dim": 51,
        "history_length": 5, "action_dim": 7, "amp": "none",
    }
    arm = arm_term(env)
    assert json.loads(json.dumps(saved["metadata"])) == {
        "task": task, "controller": "imp", "input_mode": arm.cfg.input_mode,
        "rotation_representation": "6d_columns_0_1",
        "pos_scale": arm.cfg.position_scale, "rot_scale": arm.cfg.orientation_scale,
        "policy_dt": env.step_dt, "gripper_open": arm.cfg.gripper_open,
        "gripper_closed": arm.cfg.gripper_closed, "base_frame": "iiwa_link_0",
        "quat_order": "wxyz", "actor_input_normalization": ACTOR_INPUT_NORMALIZATION,
        "training_amp": native.actor.amp,
    }
    torch.testing.assert_close(saved["actor"], native.actor.state_dict(), atol=0, rtol=0)
    assert native.actor.obs_norm.count > 0

    peak = checkpoint_precision_gap = 0.0
    for length in (8, 2):
        obs, _ = env.reset()
        deployed.reset()
        for _ in range(length):
            pos, rot = arm.tcp_pose()
            frame = actor_observation(env, task)[0]
            with torch.autocast("cpu", dtype=torch.bfloat16):
                raw, target = deployed.act(frame.numpy(), pos[0], quat_from_matrix(rot)[0])
            torch.testing.assert_close(deployed.history.flatten(), obs["actor"][0], atol=0, rtol=0)
            # Inference uses the checkpoint's training precision by default. Set the
            # reference MLP to deployment precision when the source trained in BF16.
            native.actor.amp = saved["metadata"]["training_amp"]
            original = native(obs)[0]
            native.actor.amp = "none"
            reference = native(obs)[0]
            torch.testing.assert_close(raw, reference, atol=1e-6, rtol=0)
            peak = max(peak, (raw - reference).abs().max().item())
            checkpoint_precision_gap = max(checkpoint_precision_gap, (raw - original).abs().max().item())
            assert raw.dtype == torch.float32 and raw.shape == (7,) and not raw.requires_grad
            assert target.target_pos.shape == (3,) and target.target_quat_wxyz.shape == (4,)
            obs, _, terminated, truncated, _ = env.step(raw[None])
            assert not (terminated | truncated).any()
    print(f"{task}: max FP32 action error {peak:.9g}, checkpoint precision gap {checkpoint_precision_gap:.9g}")


def test_relative_target_matches_native_impedance():
    cfg = imp_action_cfg(input_mode="relative")
    count = 64
    rng = torch.Generator().manual_seed(26)
    pos = torch.randn(count, 3, generator=rng, dtype=cfg.dtype)
    quat = torch.randn(count, 4, generator=rng, dtype=cfg.dtype)
    quat[:4, 0] = 0  # Exact half turns about non-axis-aligned directions.
    quat = torch.nn.functional.normalize(quat)
    actions = 4 * torch.randn(count, 7, generator=rng)
    actions[0] = 0
    actions[1] = 1e-10
    actions[2] = -1e5
    actions[3] = 1e5
    # Supply arbitrary measured TCP poses directly, including outside the reachable
    # FK set. The real action processor and controller store the resulting targets.
    controller = ImpedanceController(cfg, count, "cpu")
    controller.tcp_pose = lambda _: (pos, matrix_from_quat(quat))
    arm = SimpleNamespace(cfg=cfg, controller=controller, joint_state=lambda: (None, None),
                          _raw_actions=torch.zeros_like(actions), _gripper_goal=torch.zeros(count, 1))
    ImpCartesianAction.process_actions(arm, actions)
    target = relative_to_absolute_target(actions, pos, quat)
    rotation = matrix_from_quat(target.target_quat_wxyz)
    reference_quat = quat_from_matrix(controller.target_rotation)
    same_sign = (reference_quat * target.target_quat_wxyz).sum(-1, keepdim=True) >= 0
    reference_quat = torch.where(same_sign, reference_quat, -reference_quat)
    torch.testing.assert_close(target.target_pos, controller.target_position, atol=1e-6, rtol=0)
    torch.testing.assert_close(rotation, controller.target_rotation, atol=1e-6, rtol=0)
    torch.testing.assert_close(target.target_quat_wxyz, reference_quat, atol=1e-6, rtol=0)
    torch.testing.assert_close(target.gripper_target_rad, arm._gripper_goal[:, 0], atol=1e-6, rtol=0)
    assert torch.equal(target.gripper_binary < 0, arm._gripper_goal[:, 0] == cfg.gripper_closed)
    print(f"position max abs {(target.target_pos - controller.target_position).abs().max():.9g} m, "
          f"rotation matrix max abs {(rotation - controller.target_rotation).abs().max():.9g}, "
          f"quaternion max abs {(target.target_quat_wxyz - reference_quat).abs().max():.9g}, "
          f"gripper max abs {(target.gripper_target_rad - arm._gripper_goal[:, 0]).abs().max():.9g} rad")


def test_simulator_free_subprocess(exported):
    _, _, _, bundle = exported
    script = """
import sys
class BlockSimulation:
    def find_spec(self, fullname, *args):
        if fullname.split(".")[0] in {"mjlab", "mujoco", "rsl_rl"}:
            raise AssertionError("deployment imported " + fullname)
sys.meta_path.insert(0, BlockSimulation())
from clab.rl.export import DeployedKukaPolicy
p = DeployedKukaPolicy(sys.argv[1])
p.reset()
a, target = p.act([0.] * p.config["frame_dim"], [.5, 0., .2], [1., 0., 0., 0.])
assert a.shape == (7,) and a.isfinite().all() and target.target_quat_wxyz.isfinite().all()
"""
    subprocess.run([sys.executable, "-c", script, str(bundle)], check=True)
