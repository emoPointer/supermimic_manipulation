"""Controller presets of the cell: timing, simulation settings, the OSC and the impedance action configs.

Owns the timing constants (`PHYSICS_DT` 1 ms, `HOST_DT` 5 ms controller cycle, `POLICY_DT` 50 ms, `DECIMATION`),
`sim_cfg`, `osc_action_cfg` and `imp_action_cfg` / `imp_robot_cfg`. Data collection and evaluation use the
impedance preset ("imp", the port of the real client's FRI joint impedance mode; make_env's default). The
control laws themselves are clab.control; the measured plant numbers are cell.dynamics.

    from clab.cell.control import POLICY_DT, imp_action_cfg
    action = imp_action_cfg(input_mode="absolute")

Timing follows the real stack: 5 ms FRI cycle for the controller, 20 Hz policy. Gains and limits are the real
client's (its osc_config.py), still PLACEHOLDERS there until step responses on the robot; the joint-limit wall and
the near arc of the workspace are added here for the J4 reach problem (docs/real_robot.md). Seconds, metres,
radians, N m.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from mjlab.sim import SimulationCfg

    from clab.control.actions import OscCartesianActionCfg
    from clab.control.arm import ArmLinkCfg
    from clab.control.osc import OscCfg

PHYSICS_DT = 0.001
HOST_DT = 0.005  # FRI cycle of the cabinet
POLICY_DT = 0.05
DECIMATION = 50
GRAVITY = (0.0, 0.0, -9.81)
GRIPPER_SPEED = 0.8  # driver joint [rad/s]: full stroke in 1 s. PLACEHOLDER, not measured on the real gripper


def sim_cfg(*, nconmax: int = 128, njmax: int = 512) -> SimulationCfg:
    """Contact settings of the other CLab scenes; raise nconmax/njmax for scenes with many props."""
    from mjlab.sim import MujocoCfg, SimulationCfg

    return SimulationCfg(
        nconmax=nconmax,
        njmax=njmax,
        mujoco=MujocoCfg(
            timestep=PHYSICS_DT,
            integrator="implicitfast",
            cone="elliptic",
            impratio=5.0,
            iterations=16,
            ls_iterations=20,
            gravity=GRAVITY,
        ),
    )


def control_links() -> tuple[ArmLinkCfg, ...]:
    """The identified arm (tool lumped into link 7) as the controller's model."""
    from clab.cell.dynamics import load_dynamics
    from clab.control.arm import ArmLinkCfg

    return tuple(
        ArmLinkCfg(
            position=tuple(link["position"]),
            quaternion=(1.0, 0.0, 0.0, 0.0),
            axis=tuple(link["axis"]),
            com=tuple(link["com"]),
            mass=link["mass"],
            inertia=tuple(link["inertia"]),
        )
        for link in load_dynamics()["control_links"]
    )


def osc_cfg() -> OscCfg:
    from clab.cell.names import ARM_EFFORT_LIMIT, ARM_POSITION_LIMIT_DEG
    from clab.cell.workspace import TCP_WORKSPACE
    from clab.control.osc import OscCfg

    limit = np.radians(ARM_POSITION_LIMIT_DEG)
    return OscCfg(
        kp_position=160.0,  # 2 Hz, critically damped
        kd_position=25.0,
        kp_rotation=160.0,
        kd_rotation=25.0,
        max_position_error=0.03,
        max_rotation_error=0.25,
        # rotation impedance floor [Nm/rad, Nm s/rad]: Lambda about the tool axis is tiny
        kp_floor=(0.0, 0.0, 0.0, 3.0, 3.0, 3.0),
        kd_floor=(0.0, 0.0, 0.0, 0.1, 0.1, 0.1),
        lambda_inverse_min=1e-2,
        kq_null=(16.0,) * 7,
        dq_null=(8.0,) * 7,
        limit_push_margin=np.radians(15.0),
        limit_push_gain=30.0,
        limit_wall_margin=np.radians(7.0),
        limit_wall_gain=300.0,
        limit_wall_damping=20.0,
        torque_limit=tuple(0.25 * e for e in ARM_EFFORT_LIMIT),
        velocity_soft=tuple(np.radians((30.0, 30.0, 30.0, 40.0, 40.0, 50.0, 50.0)).tolist()),
        velocity_damping=(20.0, 20.0, 10.0, 10.0, 5.0, 3.0, 3.0),
        lower=tuple((-limit).tolist()),
        upper=tuple(limit.tolist()),
        setpoint_speed=0.10,
        setpoint_angular_speed=0.5,
        setpoint_acceleration=0.5,
        setpoint_angular_acceleration=2.5,
        workspace=TCP_WORKSPACE,
    )


def osc_action_cfg(
    *, input_mode: str = "relative", posture=None, **overrides
) -> OscCartesianActionCfg:
    """Seven actions: base-frame TCP delta (position, rotation vector), binary gripper. Relative inputs
    are scaled 0.02 m / 0.1 rad per unit, four times what the setpoint moves in one policy step at
    its speed limits. `posture` [rad] is the null-space reference, default the joint angles at reset;
    `overrides` replace other OscCartesianActionCfg fields."""
    from clab.cell import names as D
    from clab.cell.dynamics import ARM_ARMATURE, load_dynamics
    from clab.control.actions import OscCartesianActionCfg

    flange = np.array(D.FLANGE_IN_LINK_7)
    tool = load_dynamics()["tool_payload"]
    cfg = OscCartesianActionCfg(
        entity_name="robot",
        arm_joints=D.ARM_JOINTS,
        gripper_tendon=D.GRIPPER_TENDON,
        links=control_links(),
        armature=ARM_ARMATURE,
        tcp=tuple((flange + D.TCP_IN_FLANGE).tolist()),
        tool_mass=tool["mass"],
        tool_com=tuple((flange + tool["com_flange"]).tolist()),
        gravity=GRAVITY,
        osc=osc_cfg(),
        host_dt=HOST_DT,
        physics_dt=PHYSICS_DT,
        policy_dt=POLICY_DT,
        position_scale=0.02,
        orientation_scale=0.1,
        gripper_open=D.GRIPPER_OPEN,
        gripper_closed=D.GRIPPER_CLOSED,
        gripper_speed=GRIPPER_SPEED,
        posture=None if posture is None else tuple(float(v) for v in posture),
        input_mode=input_mode,
    )
    return replace(cfg, **overrides) if overrides else cfg


def imp_action_cfg(*, input_mode: str = "relative", **overrides):
    """Real imp_config_noff preset; absolute TCP metres/rotvec radians or OSC-scaled deltas.

    This path deliberately omits OSC's additional near-reach arc. Tests compare
    every impedance/Setpoint parameter against the resolved real configuration.
    Pair this action with imp_robot_cfg so the plant has only viscous damping.
    """
    from clab.cell import names as D
    from clab.cell.dynamics import SPRING_LAG_S, load_dynamics
    from clab.cell.workspace import GUARD_POINTS
    from clab.control.actions import ImpCartesianActionCfg
    from clab.control.impedance import ImpCfg

    tool = load_dynamics()["tool_payload"]
    cfg = ImpCartesianActionCfg(
        entity_name="robot",
        arm_joints=D.ARM_JOINTS,
        gripper_tendon=D.GRIPPER_TENDON,
        links=control_links(),
        tcp=tuple(np.add(D.FLANGE_IN_LINK_7, D.TCP_IN_FLANGE)),
        tool_mass=tool["mass"],
        tool_com=tuple(np.add(D.FLANGE_IN_LINK_7, tool["com_flange"])),
        gravity=GRAVITY,
        joint_limits_deg=D.ARM_POSITION_LIMIT_DEG,
        torque_limit=tuple(0.25 * x for x in D.ARM_EFFORT_LIMIT),
        spring_lag=SPRING_LAG_S,
        imp=ImpCfg(),
        guard_points=str(GUARD_POINTS),
        flange_offset=D.FLANGE_IN_LINK_7,
        input_mode=input_mode,
        gripper_open=D.GRIPPER_OPEN,
        gripper_closed=D.GRIPPER_CLOSED,
        gripper_speed=GRIPPER_SPEED,
    )
    return replace(cfg, **overrides) if overrides else cfg


def imp_robot_cfg(cfg):
    """Use explicit cabinet lag instead of the OSC plant's approximate lag damping."""
    from clab.cell.dynamics import ARM_VISCOUS
    from clab.cell.names import ARM_JOINTS

    def spec_fn():
        spec = cfg.spec_fn()
        for name, viscous in zip(ARM_JOINTS, ARM_VISCOUS, strict=True):
            spec.joint(name).damping = (viscous, 0.0, 0.0)
        return spec

    return replace(cfg, spec_fn=spec_fn)
