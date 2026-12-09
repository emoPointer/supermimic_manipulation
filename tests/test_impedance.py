"""Step the optional training precision at the cell's native control and physics periods.

    pytest tests/test_impedance.py

Uses CPU tensors, radians and base-frame metres. The simulator is outside this test.
"""

import torch

from clab.cell.control import imp_action_cfg
from clab.cell.names import HOME_POSE_DEG
from clab.control.impedance import Cabinet, ImpedanceController, WorkspaceGuard


def test_float32_impedance_step():
    cfg = imp_action_cfg(dtype=torch.float32)
    controller = ImpedanceController(cfg, 2, "cpu")
    guard = WorkspaceGuard(controller, cfg.guard_points, cfg.flange_offset)
    cabinet = Cabinet(controller, cfg.spring_lag, cfg.host_dt, cfg.physics_dt)
    q = torch.tensor(HOME_POSE_DEG, dtype=cfg.dtype).deg2rad().repeat(2, 1)
    controller.reset(slice(None), q)
    cabinet.reset(slice(None), q, torch.ones_like(q))

    position, rotation = controller.tcp_pose(q)
    controller.set_target(position + 0.01, rotation)
    command = controller.step(q, cfg.host_dt)
    wall, margins = guard.update(q, torch.zeros_like(q))
    cabinet.push()
    torque = cabinet.torque(q, torch.zeros_like(q), 0)

    for tensor in (command, wall, torque):
        assert tensor.shape == q.shape and tensor.dtype == torch.float32
        assert torch.isfinite(tensor).all()
    assert margins.shape == (2, len(guard.labels)) and margins.dtype == torch.float32
    # The preset's unbounded TCP x_max gives a positive infinite clearance at home.
    assert (margins > 0).all()
