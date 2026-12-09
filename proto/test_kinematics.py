"""Compare analytic rollout inputs with the native impedance controller and MuJoCo.

From proto/ with the CLab KUKA environment active, run
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -s --rootdir=. test_kinematics.py`.
Use `python test_kinematics.py` for the 16,384-row GPU timing. Requires CUDA and
the cell assets. Tests may write pytest caches and a MuJoCo log in the working
directory. Units are SI and rotations are in iiwa_link_0.
"""

import math
from unittest.mock import patch

import kinematics as kin
import numpy as np
import pytest
import torch
from clab.cell import names
from clab.cell.control import imp_action_cfg
from clab.control.actions import arm_term
from clab.control.arm import _quaternion_rotation, skew
from clab.control.impedance import ImpCfg, ImpedanceController, WorkspaceGuard, rotvec
from clab.env import make

from clab.tasks import load_task


@pytest.fixture(scope="module")
def plant_env():
    env = make.make_env(load_task("box_in_bin"), num_envs=16, device="cuda", controller="imp")
    try:
        make.reset_batch(env, 17)
        yield env
    finally:
        env.close()


def test_relative_target_clip_gradient():
    cfg = imp_action_cfg()
    scale = (cfg.position_scale, cfg.orientation_scale)
    q = torch.tensor(names.HOME_POSE_DEG, dtype=torch.float64).deg2rad().expand(2, 1, 7)
    action = torch.tensor(
        [[[-1, 0.3, 1.1, 1, 0.3, -1.2, -0.5]], [[1, -1.1, -0.3, -1, 1.1, 0, 0.5]]],
        dtype=q.dtype,
        requires_grad=True,
    )
    p, R = kin.relative_target(q, action, scale)
    p0, R0 = kin.IiwaKinematics().tcp_pose(q)
    clipped = action.detach()[..., :6].clamp(-1, 1).requires_grad_()
    p_ref = p0 + scale[0] * clipped[..., :3]
    R_ref = torch.linalg.matrix_exp(skew(scale[1] * clipped[..., 3:])) @ R0
    torch.testing.assert_close(p, p_ref, atol=1e-12, rtol=0)
    torch.testing.assert_close(R, R_ref, atol=1e-12, rtol=0)
    w = R.new_tensor([[0.4, 0.2, 0.1], [0.1, -0.2, 0.1], [-0.1, 0.8, 0.3]])
    (grad,) = torch.autograd.grad(p.sum() + (R * w).sum(), action)
    (ref,) = torch.autograd.grad(p_ref.sum() + (R_ref * w).sum(), clipped)
    torch.testing.assert_close(grad[..., :6], ref * (action[..., :6].abs() <= 1))
    assert (grad[..., 6] == 0).all()


def test_spring_load_gradient():
    cfg = ImpCfg()
    q = torch.zeros((2, 3, 7)).requires_grad_()
    q_des = torch.linspace(-0.04, 0.04, 7).expand_as(q).requires_grad_()
    qdot_des = torch.full_like(q, 0.2).requires_grad_()
    with torch.inference_mode():
        kin.spring_load(q, q_des, qdot_des)
    load = kin.spring_load(q, q_des, qdot_des)
    slope = (q_des + cfg.lead_s * qdot_des - q).sign() * q.new_tensor(cfg.spring_k)
    slope = slope / q.new_tensor(cfg.spring_torque_limit)
    for actual, expected in zip(
        torch.autograd.grad(load.sum(), (q, q_des, qdot_des)),
        (-slope, slope, cfg.lead_s * slope),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected)


def test_relative_controller_trajectory():
    cfg = imp_action_cfg(input_mode="relative")
    # Reuse make_env's complete scene, events, physics and native stop handling.
    with patch.object(make, "imp_action_cfg", return_value=cfg):
        env = make.make_env(load_task("box_in_bin"), num_envs=64, device="cuda", controller="imp")
    try:
        _compare_trajectory(env)
    finally:
        env.close()


def _compare_trajectory(env):
    make.reset_batch(env, 17)
    arm = arm_term(env)
    cfg, c = arm.cfg, arm.controller
    scale = (cfg.position_scale, cfg.orientation_scale)
    rng = torch.Generator(env.device).manual_seed(219)
    state = kin.SetpointState(
        c.setpoint_position.clone(), c.setpoint_rotation.clone(), c.setpoint_velocity.clone()
    )
    home_p, home_R = c.tcp_pose(arm.joint_state()[0])
    centre = home_p + home_p.new_tensor((0.035, 0, 0.015))
    errors = home_p.new_zeros(9)
    coverage = torch.zeros(5, dtype=torch.int64, device=env.device)

    def at_limit(x, limit):
        return ((x.norm(dim=-1) - limit).abs() < 1e-10).sum()

    for step in range(200):
        q = arm.joint_state()[0].double()
        p, R = c.tcp_pose(q)
        action = torch.rand((env.num_envs, 7), device=env.device, generator=rng) * 2 - 1
        if step < 9:
            # A noisy, sustained x-/yaw+ stroke crosses the x clamp and fills both speed ramps.
            action[:, 0] = -1.1 + 0.1 * action[:, 0]
            action[:, 1:5] *= 0.08
            action[:, 5] = 1.1 + 0.1 * action[:, 5]
        else:
            # Recenter the random walk inside the native guard over the remaining 9.55 s.
            action[:, :3] = 0.50 * action[:, :3] + (centre - p) / 0.04
            action[:, 3:6] = 0.40 * action[:, 3:6] + rotvec(home_R @ R.mT) / 0.15
        target_p, target_R = kin.relative_target(q, action.double(), scale)
        state = kin.propagate_setpoint(state, target_p, target_R, cfg)
        gripper_target = kin.gripper_target_step(arm._gripper_target, action[:, 6:7])
        env.step(action)
        q_next = arm.joint_state()[0].double()
        actual_load = kin.spring_load(q_next, c.q_des, c.qdot_des)
        differences = (
            target_p - c.target_position,
            target_R - c.target_rotation,
            state.position - c.setpoint_position,
            state.rotation - c.setpoint_rotation,
            state.velocity - c.setpoint_velocity,
            state.acceleration - c.setpoint_acceleration,
            kin._spring_command(c.q_des, c.qdot_des) - c.q_cmd,
            actual_load - (c.q_cmd - q_next).abs() * c.K / c.cap,
            gripper_target - arm._gripper_target,
        )
        errors = torch.maximum(errors, torch.stack([d.abs().amax() for d in differences]))

        coverage += torch.stack(
            (
                (c.clamp_target(c.target_position) != c.target_position).any(-1).sum(),
                at_limit(c.setpoint_velocity[:, :3], cfg.setpoint_speed),
                at_limit(c.setpoint_velocity[:, 3:], cfg.setpoint_ang_speed),
                at_limit(c.setpoint_acceleration[:, :3], cfg.setpoint_accel),
                at_limit(c.setpoint_acceleration[:, 3:], cfg.setpoint_ang_accel),
            )
        )
    print(
        f"trajectory 200 x {env.num_envs} max absolute error [target p,R; setpoint p,R,v,a; q_cmd,load; f32 tendon] {errors.tolist()}"
    )
    print(
        f"world-steps at limits [workspace, linear/angular speed, linear/angular acceleration] {coverage.tolist()}"
    )
    assert torch.all(coverage > 0)
    assert torch.all(errors[[0, 1, 6, 7]] <= 1e-12)
    assert torch.all(errors[2:6] <= 1e-9)
    # The native float32 tendon buffer rounds after each of the 50 physics ticks.
    assert errors[8] <= cfg.gripper_closed * 50 * torch.finfo(torch.float32).eps


def _pose_errors(p, R, p_ref, R_ref):
    position = (p.reshape_as(p_ref) - p_ref).norm(dim=-1)
    rel = R.reshape_as(R_ref).double() @ R_ref.double().mT
    skew = rel - rel.mT
    # atan2 stays well-conditioned at the sub-microradian differences measured here.
    sin2 = torch.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), -1).norm(dim=-1)
    angle = torch.atan2(sin2, rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)
    return position, angle


def test_arm_against_controller_and_plant(plant_env):
    env = plant_env
    term = env.action_manager.get_term("arm")
    robot = env.scene["robot"]
    generator = torch.Generator(device=env.device).manual_seed(180)
    limits = torch.tensor(names.ARM_POSITION_LIMIT_DEG, device=env.device).deg2rad()
    q = (torch.rand((env.num_envs, 7), device=env.device, generator=generator) * 2 - 1) * limits
    robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=term.arm_ids)
    env.sim.forward()

    arm = kin.IiwaKinematics()
    ref_p, ref_R = term.controller.tcp_pose(q.double())
    p, R = arm.tcp_pose(q.double().reshape(2, -1, 7))
    tcp_p_err = (p.reshape_as(ref_p) - ref_p).abs().max().item()
    tcp_R_err = (R.reshape_as(ref_R) - ref_R).abs().max().item()
    assert max(tcp_p_err, tcp_R_err) <= 1e-12

    f = arm.frames(q)
    fp, fR = arm.flange_from_frames(f)
    pred_p = torch.cat((f.origin, fp[:, None]), 1)
    pred_R = torch.cat((f.rotation, fR[:, None]), 1)
    body_ids, _ = robot.find_bodies(
        (*names.LINK_BODIES[1:], names.FLANGE_BODY), preserve_order=True
    )
    pos = robot.data.body_link_pos_w[:, body_ids]
    quat = robot.data.body_link_quat_w[:, body_ids].double()
    R_ref = _quaternion_rotation(quat / quat.norm(dim=-1, keepdim=True))
    pos_err, angle = _pose_errors(pred_p, pred_R, pos, R_ref)
    print(
        f"TCP/controller f64 max abs p={tcp_p_err:.3e} R={tcp_R_err:.3e}; "
        f"plant f32 links max p={pos_err[:, :-1].max().item():.3e} m "
        f"R={angle[:, :-1].max().item():.3e} rad; "
        f"flange p={pos_err[:, -1].max().item():.3e} m R={angle[:, -1].max().item():.3e} rad"
    )
    assert pos_err.max().item() <= 1e-5 and angle.max().item() <= 1e-5


def test_guard_margins(plant_env):
    env = plant_env
    term = env.action_manager.get_term("arm")
    generator = torch.Generator(device=env.device).manual_seed(403)
    home = torch.tensor(names.HOME_POSE_DEG, device=env.device).deg2rad()
    lim = torch.tensor(names.ARM_POSITION_LIMIT_DEG, device=env.device).deg2rad()
    low, high = torch.maximum(home - 0.5, -lim), torch.minimum(home + 0.5, lim)
    q = low + (high - low) * torch.rand((64, 7), device=env.device, generator=generator)
    guard = WorkspaceGuard(term.controller, term.cfg.guard_points, term.cfg.flange_offset)
    ref = torch.cat(
        [guard.update(batch, torch.zeros_like(batch))[1] for batch in q.split(env.num_envs)]
    )
    reachable = (ref >= 0).all(-1)
    assert reachable.sum().item() >= 16
    q.requires_grad_()
    measured = kin.guard_margins(q.reshape(2, -1, 7))
    assert measured.labels == tuple(guard.labels)
    workspace_cols = [
        i for i, label in enumerate(guard.labels) if label not in ("TCP floor", "fingers floor")
    ]
    torch.testing.assert_close(
        measured.workspace, measured.margins[..., workspace_cols], atol=0, rtol=0
    )
    margins, bands = measured
    margins = margins.reshape_as(ref)
    # The x upper bound is open in the real impedance preset.
    assert torch.equal(margins.isposinf(), ref.isposinf())
    finite = ref.isfinite()
    error = (margins[finite].double() - ref[finite]).abs().max().item()
    band_error = (bands.double() - guard._constants["band"]).abs().max().item()
    assert max(error, band_error) <= 1e-5
    assert torch.autograd.grad(margins[finite].sum(), q)[0].isfinite().all()

    # A directional derivative of each margin tests the limb and finger hull gradients separately.
    q64 = q.detach().double().requires_grad_()
    direction = torch.randn(q64.shape, device=env.device, dtype=q64.dtype, generator=generator)
    epsilon = 1e-7
    cols = finite[0]
    p = kin.guard_margins(q64.detach() + epsilon * direction)[0][:, cols]
    m = kin.guard_margins(q64.detach() - epsilon * direction)[0][:, cols]
    numeric = (p - m) / (2 * epsilon)
    values, _ = kin.guard_margins(q64)
    deriv = []
    for col in values[:, cols].unbind(-1):
        gradient = torch.autograd.grad(col.sum(), q64, retain_graph=True)[0]
        deriv.append((gradient * direction).sum(-1))
    grad_error = (torch.stack(deriv, -1) - numeric).abs().max().item()
    print(
        f"guard {reachable.sum().item()}/64 inside all native margins, {measured.workspace.shape[-1]}/15 workspace columns, "
        f"f32 max margin={error:.3e} m band={band_error:.3e} m; "
        f"f64 max directional derivative error={grad_error:.3e}"
    )
    assert grad_error < 1e-6


def test_inference_warmup_then_imagination():
    # Evaluation may instantiate the shared FK and guard constants before the actor trains.
    # FK must also respect explicit float32 inputs when float64 is the default.
    default_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        q = torch.tensor(names.HOME_POSE_DEG, dtype=torch.float32).deg2rad()
        with torch.inference_mode():
            kin.guard_margins(q)
        q.requires_grad_()
        margins, _ = kin.guard_margins(q)
        assert margins.dtype == q.dtype
        assert torch.autograd.grad(margins[margins.isfinite()].sum(), q)[0].isfinite().all()
    finally:
        torch.set_default_dtype(default_dtype)


@pytest.mark.parametrize(
    ("raw", "velocity"),
    [
        # A small move from rest reaches its target within one policy step.
        ((7e-5, -4e-5, 3e-5, 5e-5, 6e-5, -2e-5, 0.2), (0.0,) * 6),
        # A moving setpoint has both a remaining position error and a nonzero final velocity.
        (
            (0.26, -0.13, 0.07, 0.21, 0.16, -0.22, 0.4),
            (0.0662, -0.0331, 0.0178, 0.2495, 0.1901, -0.2614),
        ),
    ],
    ids=["arrival", "in_transit"],
)
def test_setpoint_action_gradcheck(raw, velocity):
    cfg = imp_action_cfg()
    scale = (cfg.position_scale, cfg.orientation_scale)
    q = torch.tensor(names.HOME_POSE_DEG, dtype=torch.float64).deg2rad()
    zero = q.new_zeros(7)
    p, R = kin.relative_target(q, zero, scale)
    initial = kin.SetpointState(p, R, q.new_tensor(velocity))

    def track(action):
        p_target, R_target = kin.relative_target(q, action, scale)
        s = kin.propagate_setpoint(initial, p_target, R_target, cfg)
        return s.position, s.rotation, s.velocity

    action = q.new_tensor(raw).requires_grad_()
    assert torch.autograd.gradcheck(track, (action,), eps=1e-7, atol=2e-6, rtol=1e-4)
    print("float64 action gradcheck: 7 inputs, 18 setpoint outputs, 10 cycles")


def test_setpoint_zero_and_saturated_gradients():
    cfg = imp_action_cfg()
    scale = (cfg.position_scale, cfg.orientation_scale)
    q = torch.tensor(names.HOME_POSE_DEG).deg2rad().expand(2, 3, 7)
    zero = torch.zeros_like(q)
    p, R = kin.relative_target(q, zero, scale)
    action = zero.clone()
    action[0, 1] = q.new_tensor((0.1, 0.5, -0.2, 0.3, -0.6, 0.01, 1))
    action[1] = q.new_tensor((-1.2, 1.3, 2.1, -2.4, 1.6, -1.4, 0))
    action.requires_grad_()
    target_p, target_R = kin.relative_target(q, action, scale)
    state = kin.propagate_setpoint(kin.SetpointState(p, R, zero[..., :6]), target_p, target_R, cfg)
    loss = (
        state.position.sum()
        + state.rotation.sum()
        + state.velocity.sum()
        + state.acceleration.sum()
    )
    (gradient,) = torch.autograd.grad(loss, action)
    assert torch.isfinite(gradient).all()
    assert torch.count_nonzero(gradient[0, 1, :6]) == 6
    assert torch.count_nonzero(gradient[0, 0]) == 0
    assert torch.count_nonzero(gradient[1]) == 0
    print(
        f"float32 setpoint action gradients: {gradient.isfinite().sum().item()}/{gradient.numel()} finite"
    )


def test_rotation_branches_and_clamp():
    dtype = torch.float64
    axis = torch.tensor([0.1, -0.2, -0.9], dtype=dtype)
    axis = axis / axis.norm()
    angles = torch.tensor([0.0, 1e-8, 0.9, math.pi - 5e-5, math.pi], dtype=dtype)
    rotations = kin._rotation_from_vector((angles[:, None] * axis).requires_grad_())
    got = kin._rotvec(rotations)
    rotation_error = (got - rotvec(rotations)).abs().max().item()
    assert rotation_error < 1e-12
    (grad,) = torch.autograd.grad(got.sum(), rotations)
    assert torch.isfinite(grad).all()

    zero = torch.zeros(3, requires_grad=True)
    R = kin._rotation_from_vector(zero)
    (dx,) = torch.autograd.grad(R[2, 1] + R[0, 2] + R[1, 0], zero)
    torch.testing.assert_close(dx, torch.ones_like(dx), rtol=0, atol=0)

    cfg = imp_action_cfg()
    c = ImpedanceController(cfg, 4, "cpu")
    targets = torch.tensor(
        [[-0.1, 0.0, -0.2], [2, 0.8, 1], [0.55, -0.9, 0.1], [0.5, 0.1, 0.2]], dtype=dtype
    )
    clamp_error = (kin._clamp_target(targets, cfg) - c.clamp_target(targets)).abs().max().item()
    assert clamp_error < 1e-14
    print(
        f"rotvec 5 branches/samples max={rotation_error:.3e} rad, workspace clamp max={clamp_error:.3e} m"
    )


def test_gripper_against_plant(plant_env):
    from scipy.optimize import lsq_linear

    env = plant_env
    model, sim = env.sim.mj_model, env.sim.data
    gripper = kin.GripperKinematics(model)
    n = env.num_envs
    rng = np.random.default_rng(417)
    q = torch.tensor(rng.uniform(-1, 1, (n, 7)), device=env.device, dtype=torch.float32)
    ranges = model.jnt_range[list(gripper.joint_ids)]
    hinges = torch.tensor(rng.uniform(*ranges.T, size=(n, 8)), device=env.device, dtype=q.dtype)
    hinges[0] = 0
    # The two faces cross in this stressed configuration. The remaining worlds articulate independently.
    hinges[1] = hinges.new_tensor([0.8, -0.8, 0.8, 0.8] * 2)
    robot = env.scene["robot"]
    arm_ids = env.action_manager.get_term("arm").arm_ids
    robot.write_joint_position_to_sim(q, arm_ids)
    joint_ids, _ = robot.find_joints(gripper.joint_names, preserve_order=True)
    robot.write_joint_position_to_sim(hinges, torch.tensor(joint_ids, device=env.device))
    env.sim.forward()

    q, hinges = q.reshape(2, -1, 7).requires_grad_(), hinges.reshape(2, -1, 8).requires_grad_()
    # Real rollouts can populate the constants cache before differentiable imagination.
    with torch.inference_mode():
        gripper(q, hinges)
    geo = gripper(q, hinges)
    body_ids, geom_ids = list(gripper.body_ids), list(gripper.geom_ids)
    assert len(body_ids) == 14 and len(geom_ids) == 12 and len(gripper.pad_box_indices) == 4

    bp, br = (
        e.max().item()
        for e in _pose_errors(
            geo.body_position, geo.body_rotation, sim.xpos[:, body_ids], sim.xmat[:, body_ids]
        )
    )
    gp, gr = (
        e.max().item()
        for e in _pose_errors(
            geo.geom_position,
            geo.geom_rotation,
            sim.geom_xpos[:, geom_ids],
            sim.geom_xmat[:, geom_ids],
        )
    )
    np.testing.assert_array_equal(
        geo.geom_half_size.cpu(), model.geom_size[geom_ids].astype(np.float32)
    )
    assert max(bp, br, gp, gr) < 1e-5
    angle = gripper.driver_angle(hinges).reshape(n)
    tendon = model.tendon("robot/" + names.GRIPPER_TENDON).id
    driver_err = (angle - sim.ten_length[:, tendon]).abs().max().item()
    assert driver_err < 1e-6

    # Independent constrained least squares on MuJoCo's segments, including asymmetric tilts.
    pads = [geom_ids[i] for i in gripper.pad_box_indices]
    box_p = sim.geom_xpos[:, pads].cpu().numpy().astype(np.float64)
    box_R = sim.geom_xmat[:, pads].cpu().numpy().astype(np.float64)
    half = model.geom_size[pads]
    ends = (
        box_p
        - half[:, 1, None] * box_R[..., 1]
        + np.array([1, -1, 1, -1])[:, None] * half[:, 2, None] * box_R[..., 2]
    )
    reference = []
    for a, b, c, d in ends:
        fit = lsq_linear(np.stack((b - a, c - d), axis=-1), c - a, bounds=(0, 1), method="bvls")
        reference.append(np.linalg.norm(fit.fun))
    opening = gripper.opening(geo)
    err = (opening.reshape(-1) - opening.new_tensor(reference)).abs().max().item()
    assert err < 1e-5
    assert abs(opening.flatten()[0].item() - 0.0854) < 1e-6
    assert opening.flatten()[1].item() == 0
    assert all(
        g.isfinite().all()
        for g in torch.autograd.grad(opening.sum() + geo.geom_position.sum(), (q, hinges))
    )
    print(
        f"gripper f32, {n} worlds: {len(body_ids)} body frames p={bp:.3e} m R={br:.3e} rad; "
        f"{len(geom_ids)} collision geoms p={gp:.3e} m R={gr:.3e} rad; "
        f"opening={err:.3e} m driver/tendon={driver_err:.3e} rad"
    )


def test_gripper_target_step():
    cfg = imp_action_cfg()
    target = torch.tensor(
        [[0.0, 0.02, 0.4], [0.76, 0.79, 0.8]], dtype=torch.float64, requires_grad=True
    )
    command = torch.tensor(
        [[-1.0, 0.0, -0.01], [0.0, -0.7, 0.1]], dtype=target.dtype, requires_grad=True
    )
    temperature = 0.3
    out = kin.gripper_target_step(target, command, temperature=temperature)
    goal = torch.where(
        command < 0, target.new_tensor(cfg.gripper_closed), target.new_tensor(cfg.gripper_open)
    )
    ref = target.detach().clone()
    for _ in range(round(cfg.policy_dt / cfg.physics_dt)):
        ref = ref + (goal - ref).clamp(
            -cfg.gripper_speed * cfg.physics_dt, cfg.gripper_speed * cfg.physics_dt
        )
    err = (out - ref).abs().max().item()
    assert err < 1e-12
    closing = (target + cfg.policy_dt * cfg.gripper_speed).clamp_max(cfg.gripper_closed)
    opening = (target - cfg.policy_dt * cfg.gripper_speed).clamp_min(cfg.gripper_open)
    prob = torch.sigmoid(-command / temperature)
    expected = -(closing - opening) * prob * (1 - prob) / temperature
    (actual,) = torch.autograd.grad(out.sum(), command)
    grad_err = (actual - expected).abs().max().item()
    assert grad_err < 1e-12
    assert (actual < 0).all()
    print(
        f"gripper 50-substep ramp max f64 error={err:.3e} rad; sigmoid derivative error={grad_err:.3e}"
    )


def benchmark():
    """Measure one eager float32 policy interval, excluding model construction and CUDA warmup."""
    from statistics import median

    from clab.cell.robot import robot_spec

    rows = 16_384
    cfg = imp_action_cfg()
    arm = kin.IiwaKinematics()
    gripper = kin.GripperKinematics(robot_spec(actuation="torque").compile(), prefix="")
    generator = torch.Generator("cuda").manual_seed(4107)
    home = torch.tensor(names.HOME_POSE_DEG, device="cuda", dtype=torch.float32).deg2rad()
    q = (home + 0.05 * torch.randn((rows, 7), device="cuda", generator=generator)).requires_grad_()
    hinges = torch.rand((rows, 8), device="cuda", generator=generator).requires_grad_()
    action = torch.randn((rows, 7), device="cuda", generator=generator).requires_grad_()
    p, R = arm.tcp_pose(q.detach())
    state = kin.SetpointState(
        p.requires_grad_(), R.requires_grad_(), torch.zeros_like(action[:, :6]).requires_grad_()
    )
    inputs = (q, hinges, action, state.position, state.rotation, state.velocity)

    def run():
        p, R = kin.relative_target(q, action, (cfg.position_scale, cfg.orientation_scale))
        advanced = kin.propagate_setpoint(state, p, R, cfg)
        # Both branches use supplied plant angles, as they do in imagination.
        frames = arm.frames(q)
        geo = gripper.from_flange(*arm.flange_from_frames(frames), hinges)
        guard = kin.guard_margins(q)
        loss = (
            advanced.position.sum()
            + advanced.rotation.sum()
            + advanced.velocity.sum()
            + geo.geom_position.sum()
            + geo.geom_rotation.sum()
            + gripper.opening(geo).sum()
            + (1 - guard.workspace / 0.03).relu().square().sum()
        )
        return torch.autograd.grad(loss, inputs)

    for _ in range(3):
        grads = run()
        assert all(g.isfinite().all() for g in grads)
        del grads
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(10):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        run()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    print(
        f"{torch.cuda.get_device_name()}: {rows} rows, FP32 eager forward+backward, "
        f"3 warmups, 10 timed repetitions; median {median(times):.2f} ms "
        f"(min {min(times):.2f}, max {max(times):.2f}), "
        f"peak PyTorch allocation {torch.cuda.max_memory_allocated() / 2**20:.1f} MiB"
    )


if __name__ == "__main__":
    benchmark()
