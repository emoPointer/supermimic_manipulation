"""Compare the replayed ramp with both live impedance controller precisions.

From proto/ in the CLab-kuka environment, run
`PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -s -q
--rootdir=. test_setpoint_precision.py`. Requires CUDA and the cell assets.
Each case runs 64 worlds for 200 policy steps and checks the captured endpoint
in iiwa_link_0 (metres, radians, seconds). MuJoCo and pytest may write local logs
and caches. The checked-in WP-B training prototype drives the float32 case.
"""

import pytest
import torch
from capture import KukaAdapter
from kuka_mdp import matrix_to_six
from mjlab.envs import ManagerBasedRlEnv
from test_kuka_mdp import _check_mixed, _mixed_trace, _relative_env_cfg
from train_control import TrainImpActionCfg

from clab.tasks import load_task


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["training", "evaluation"])
@torch.inference_mode()
def test_live_setpoint_precision(dtype, monkeypatch, tmp_path):
    task = load_task("box_in_bin")
    cfg = _relative_env_cfg(task)
    if dtype == torch.float32:
        cfg.actions["arm"] = TrainImpActionCfg(**vars(cfg.actions["arm"]), dtype=dtype)
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    try:
        adapter = KukaAdapter(env)
        controller = env.action_manager.get_term("arm").controller
        assert controller.setpoint_rotation.dtype == adapter.mdp.controller_dtype == dtype
        trace = _mixed_trace(env, task, adapter)
        mdp = adapter.mdp
        print(f"{dtype} controller and rollout ramp, 64 worlds × 200 steps")
        _check_mixed(mdp, trace)
        # The network's global TF32 option and larger replay batches can both
        # change the CUDA matmul algorithm for the controller's 3 × 3 products.
        state, action, post = (field.flatten(0, 1) for field in trace[:3])
        original = torch.backends.cuda.matmul.allow_tf32
        try:
            for tf32 in (False, True):
                torch.backends.cuda.matmul.allow_tf32 = tf32
                old, new, tendon = mdp._command(state, action)
                assert old.position.dtype == new.velocity.dtype == dtype
                errors = {}
                for name, predicted in (
                    ("setpoint_position", new.position),
                    ("setpoint_rotation", matrix_to_six(new.rotation)),
                    ("setpoint_velocity", new.velocity),
                    ("gripper_target", tendon),
                ):
                    measured = mdp.state.get(post, name)
                    errors[name] = (predicted.to(measured.dtype) - measured).abs().amax().item()
                print(f"{dtype} × {len(state)} rows, TF32={tf32}, endpoint errors {errors}")
                assert max(errors.values()) <= 1e-5
            if dtype == torch.float32:
                # The eager controller rounds after every product. Triton's
                # default FMA contraction changes the tiny residual near arrival.
                from torch._inductor import config

                monkeypatch.setenv("TRITON_DEFAULT_FP_FUSION", "0")
                monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "inductor"))

                def command(state, action):
                    _, endpoint, tendon = mdp._command(state, action)
                    return torch.cat(
                        (
                            endpoint.position,
                            matrix_to_six(endpoint.rotation),
                            endpoint.velocity,
                            tendon,
                        ),
                        -1,
                    )

                with config.patch(compile_threads=1):
                    compiled = torch.compile(command, fullgraph=True, dynamic=False)
                    output = torch.cat(
                        [
                            compiled(s, a)
                            for s, a in zip(state.split(256), action.split(256), strict=True)
                        ]
                    )
                start = mdp.state.slices["setpoint_position"].start
                stop = mdp.state.slices["gripper_target"].stop
                error = (output - post[:, start:stop]).abs().amax(0)
                maxima = [chunk.max().item() for chunk in error.split((3, 6, 6, 1))]
                print("FP32 fullgraph position/rotation/velocity/tendon max errors", maxima)
                assert max(maxima) <= 1e-5
        finally:
            torch.backends.cuda.matmul.allow_tf32 = original
    finally:
        env.close()
