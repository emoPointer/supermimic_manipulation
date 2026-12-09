"""Check the differentiable hinge transition and shared door collision axes in iiwa_link_0.

Run `uv run pytest tests/test_articulated_imagination.py` on CPU. Poses use metres,
joint coordinates use radians and the success counter counts policy steps.
"""

import pytest
import torch

from clab.cell import names
from clab.cell.control import imp_action_cfg
from clab.cell.robot import robot_spec
from clab.control.arm import rotation_from_vector
from clab.rl.kinematics import GripperKinematics, IiwaKinematics
from clab.rl.kuka_mdp import Fields, matrix_to_six
from clab.rl.task_geometry import pad_gaps_at_pose, part_boxes
from clab.rl.tasks import TASK_BINDINGS


@pytest.mark.parametrize("parts", [("carcass", "display"), ("door", "handle")])
def test_door_shared_axes_gradients(parts):
    """Axes are shared by the actual assembly. Tied witnesses retain their original derivatives."""
    components = [part_boxes("door_open", name) for name in parts]
    centre, half, local = (torch.cat(x).double() for x in zip(*components, strict=True))
    torch.testing.assert_close(local, torch.eye(3).double().expand_as(local), atol=0, rtol=0)
    # Copy an obstacle at the same location, including its refinement, to exercise amin ties.
    boxes = tuple(torch.cat((x, x[:1])) for x in (centre, half, local))
    rng = torch.Generator().manual_seed(132)
    rows, probes = 9, 3
    p = torch.randn(rows, probes, 3, generator=rng, dtype=torch.float64) * 0.08
    pad_rot = rotation_from_vector(torch.randn(p.shape, generator=rng, dtype=p.dtype))
    extents = torch.tensor([[0.025, 0.009, 0.020]], dtype=p.dtype).expand(probes, 3)
    body_p = torch.randn(rows, 3, generator=rng, dtype=p.dtype) * 0.02
    body_rot = rotation_from_vector(torch.randn(rows, 3, generator=rng, dtype=p.dtype))
    mesh_gap = torch.randn(rows, probes, len(centre), generator=rng, dtype=p.dtype) * 0.02
    mesh_gap = torch.cat((mesh_gap, mesh_gap[..., :1]), -1)

    values, derivatives = [], []
    for aligned in (False, True):
        inputs = tuple(x.detach().requires_grad_() for x in (p, pad_rot, body_p, body_rot, mesh_gap))
        pos, R, origin, basis, mesh = inputs
        gap = pad_gaps_at_pose((pos, R, extents), (origin, basis), boxes, mesh, aligned=aligned)
        values.append(gap)
        derivatives.append(torch.autograd.grad(gap.sum(), inputs))
    torch.testing.assert_close(*values, atol=1e-12, rtol=0)
    for actual, expected in zip(*derivatives, strict=True):
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("task", ["knob_turn", "door_open"])
def test_shared_hinge_endpoint_and_hold(task, monkeypatch):
    """Fit ignores the streak. On imagination the same release advances it and drives the reward."""
    torch.manual_seed(282)
    binding = TASK_BINDINGS[task]
    mdp = binding.mdp(
        GripperKinematics(robot_spec(actuation="torque").compile(), prefix=""),
        Fields(binding.context_fields),
        action_cfg=imp_action_cfg(input_mode="relative", dtype=torch.float32),
    )
    rows = 4
    s = torch.zeros(rows, mdp.state_dim)
    c = torch.zeros(rows, mdp.context_dim)
    q = torch.tensor(names.HOME_POSE_DEG).deg2rad()
    p, rotation = IiwaKinematics.tcp_pose(q.expand(rows, -1))
    g, h = mdp.state.get, mdp.context.get
    g(s, "arm_q").copy_(q)
    g(s, "q_des").copy_(q)
    g(s, "setpoint_position").copy_(p)
    g(s, "setpoint_rotation").copy_(matrix_to_six(rotation))
    h(c, "fixture_position").copy_(s.new_tensor((0.72, 0.0, 0.0)))
    h(c, "fixture_rotation").copy_(matrix_to_six(torch.eye(3)))
    g(s, "hinge_q").fill_(torch.pi if task == "knob_turn" else torch.pi / 4)
    g(s, "hinge_dq")[0] = 0.5
    g(s, "success_count").fill_(mdp.required_steps - 1)
    action = torch.randn(rows, mdp.action_dim)
    delta = torch.zeros(rows, mdp.delta_dim)
    obs = mdp.observe(s, c).repeat(1, 5)
    _, command, tendon = mdp.command_inputs(s, action, c)
    fit = mdp.integrate_command(s, delta, action, command, tendon)
    torch.testing.assert_close(g(fit, "success_count"), g(s, "success_count"), atol=0, rtol=0)
    separate = mdp.integrate(s, delta, action, c)
    reward, done = mdp.reward(s, action, separate, c)
    calls = []
    original = mdp.release_margin

    def record_release(*args):
        result = original(*args)
        calls.append(result)
        return result

    monkeypatch.setattr(mdp, "release_margin", record_release)
    joint, r, terminal, next_obs = mdp.imagine_endpoint(s, action, c, obs, delta, command, tendon)
    assert len(calls) == 1
    for x, y in zip(
        (joint, r, terminal, next_obs),
        (separate, reward, done, mdp.advance_obs(obs, separate, action, c)),
        strict=True,
    ):
        torch.testing.assert_close(x, y, atol=0, rtol=0)
    assert terminal.tolist() == [0, 1, 1, 1]
    assert g(joint, "success_count").flatten().tolist() == [0, 10, 10, 10]
