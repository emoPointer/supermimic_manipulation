"""Differentiable KUKA arm, gripper, guard and impedance setpoint kinematics.

The world model supplies arm and eight hinge angles in radians. Functions operate
on arbitrary leading dimensions in float32 or float64. Positions are metres in
iiwa_link_0, rotations are local-to-base matrices, velocities use seconds.

    p, R = relative_target(q, action, (cfg.position_scale, cfg.orientation_scale))
    next_state = propagate_setpoint(state, p, R, cfg)
    guard = guard_margins(q)
    workspace_cost = (1 - guard.workspace / 0.03).relu().square().sum(-1)

The analytic ramp consumes one fresh relative command per policy step. The plant,
joint IK integrator and cabinet dynamics advance separately.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, NamedTuple

import mujoco
import numpy as np
import torch

from clab.cell import names
from clab.cell.control import GRIPPER_SPEED, POLICY_DT, control_links, imp_action_cfg
from clab.control.arm import ArmFrames, _quaternion_rotation, rotation_from_vector, skew
from clab.control.impedance import ImpCfg

if TYPE_CHECKING:
    from clab.control.actions import ImpCartesianActionCfg


@dataclass(frozen=True)
class _ArmGeometry:
    offset: torch.Tensor
    mount: torch.Tensor
    axis: torch.Tensor
    skew: torch.Tensor
    tip: torch.Tensor


@cache
@torch.compiler.assume_constant_result
@torch.inference_mode(False)
def _arm_model(device: torch.device, dtype: torch.dtype) -> _ArmGeometry:
    links = control_links()

    def tensor(values):
        return torch.tensor(values, device=device, dtype=dtype)

    mount = _quaternion_rotation(tensor([link.quaternion for link in links]))
    axis = tensor([link.axis for link in links])
    cross = skew(axis)
    return _ArmGeometry(
        tensor([link.position for link in links]),
        mount,
        axis,
        cross,
        tensor(np.add(names.FLANGE_IN_LINK_7, names.TCP_IN_FLANGE)),
    )


def _mm3(left, right):
    """Three-column dot products that keep the float32 controller's rounding at large batch sizes."""
    if left.dtype == torch.float64:
        return left @ right
    return (
        left[..., :, 0, None] * right[..., None, 0, :]
        + left[..., :, 1, None] * right[..., None, 1, :]
        + left[..., :, 2, None] * right[..., None, 2, :]
    )


def _mv3(matrix, vector):
    if matrix.dtype == torch.float64:
        return matrix @ vector
    return matrix[..., 0] * vector[0] + matrix[..., 1] * vector[1] + matrix[..., 2] * vector[2]


class IiwaKinematics:
    """Arm link 1..7, flange and TCP poses in iiwa_link_0 from joint angles in radians."""

    @staticmethod
    def frames(q: torch.Tensor) -> ArmFrames:
        """Return rotation, origin and axis per link with q's leading dimensions."""
        model = _arm_model(q.device, q.dtype)
        eye = torch.eye(3, device=q.device, dtype=q.dtype)
        # Match the impedance arm's multiplication order. Reassociating the
        # mounts changes float32 targets precisely when the ramp snaps to them.
        joint = (
            eye
            + q.sin()[..., None, None] * model.skew
            + _mm3((1 - q.cos())[..., None, None] * model.skew, model.skew)
        )
        R = eye.expand(*q.shape[:-1], 3, 3)
        p = q.new_zeros((*q.shape[:-1], 3))
        rotations, origins, axes = [], [], []
        for k in range(7):
            p = p + _mv3(R, model.offset[k])
            R = _mm3(R, model.mount[k])
            axes.append(_mv3(R, model.axis[k]))
            R = _mm3(R, joint[..., k, :, :])
            rotations.append(R)
            origins.append(p)
        return ArmFrames(
            torch.stack(rotations, -3), torch.stack(origins, -2), torch.stack(axes, -2)
        )

    @staticmethod
    def tcp_from_frames(f: ArmFrames) -> tuple[torch.Tensor, torch.Tensor]:
        R = f.rotation[..., -1, :, :]
        tip = _arm_model(R.device, R.dtype).tip
        return f.origin[..., -1, :] + _mv3(R, tip), R

    @staticmethod
    def flange_from_frames(f: ArmFrames) -> tuple[torch.Tensor, torch.Tensor]:
        R = f.rotation[..., -1, :, :]
        # The media flange is offset along link 7's z axis with identical orientation.
        return f.origin[..., -1, :] + names.FLANGE_IN_LINK_7[2] * R[..., 2], R

    @classmethod
    def tcp_pose(cls, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return cls.tcp_from_frames(cls.frames(q))

    @classmethod
    def flange_pose(cls, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return cls.flange_from_frames(cls.frames(q))


@cache
@torch.compiler.assume_constant_result
@torch.inference_mode(False)
def _guard_geometry(device: torch.device, dtype: torch.dtype):
    cfg = imp_action_cfg()
    hulls = []
    with np.load(cfg.guard_points) as data:
        for link in range(2, 8):
            hulls.append((link - 1, torch.tensor(data[f"link_{link}"], device=device, dtype=dtype)))
        for name in ("flange", "tool", "fingers"):
            points = data[name] + np.asarray(cfg.flange_offset)
            hulls.append((6, torch.tensor(points, device=device, dtype=dtype)))
    bands = torch.tensor(
        [cfg.band_xy] * 4
        + [cfg.finger_band, cfg.band_xy]
        + [cfg.band_floor] * 8
        + [cfg.finger_band],
        device=device,
        dtype=dtype,
    )
    return cfg, hulls, bands


class GuardMargins(NamedTuple):
    """Signed margins (..., 15) and soft-wall bands (15,) in metres, in WorkspaceGuard order."""

    margins: torch.Tensor
    bands: torch.Tensor
    labels = (
        "TCP x_min",
        "TCP x_max",
        "TCP y_min",
        "TCP y_max",
        "TCP floor",
        "TCP reach",
        *(f"link_{i} floor" for i in range(2, 8)),
        "flange floor",
        "tool floor",
        "fingers floor",
    )

    @property
    def workspace(self) -> torch.Tensor:
        """The 13 training margins for TCP x/y/reach and link, flange and tool floors."""
        return workspace_margins(self.margins)


def workspace_margins(margins: torch.Tensor) -> torch.Tensor:
    """Select TCP x/y/reach and link/flange/tool floors from the 15 native margins."""
    return torch.cat((margins[..., :4], margins[..., 5:14]), -1)


def guard_margins(q: torch.Tensor, frames: ArmFrames | None = None) -> GuardMargins:
    """Evaluate all native margins. The upper TCP x margin is +inf in the impedance preset."""
    cfg, hulls, bands = _guard_geometry(q.device, q.dtype)
    f = IiwaKinematics.frames(q) if frames is None else frames
    p, _ = IiwaKinematics.tcp_from_frames(f)
    x, y, z = p.unbind(-1)
    margins = [
        x - cfg.workspace_x[0],
        cfg.workspace_x[1] - x,
        y - cfg.workspace_y[0],
        cfg.workspace_y[1] - y,
        z - cfg.finger_floor_z,
        cfg.workspace_r - torch.linalg.vector_norm(p[..., :2], dim=-1),
    ]
    for i, (link, points) in enumerate(hulls):
        vertical = f.rotation[..., link, 2, :]
        # Select the same first minimum as the guard. Only its vertex enters the backward pass.
        with torch.no_grad():
            vertex = (vertical @ points.T).argmin(-1)
        height = f.origin[..., link, 2] + (vertical * points[vertex]).sum(-1)
        floor = cfg.finger_floor_z if i == len(hulls) - 1 else cfg.floor_z
        margins.append(height - floor)
    return GuardMargins(torch.stack(margins, -1), bands)


def _rotation_from_vector(v: torch.Tensor) -> torch.Tensor:
    """Controller Rodrigues exponential; use its first-order limit at exactly zero."""
    if v.dtype == torch.float64:
        rotation = rotation_from_vector(v)
    else:
        angle = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        cross = skew(v / angle.clamp_min(1e-12))
        eye = torch.eye(3, device=v.device, dtype=v.dtype)
        rotation = (
            eye + angle.sin()[..., None] * cross + _mm3((1 - angle.cos())[..., None] * cross, cross)
        )
    # The normalized axis is undefined at zero. The exponential has Jacobian skew(dv).
    zero = (v == 0).all(dim=-1)[..., None, None]
    return torch.where(zero, torch.eye(3, device=v.device, dtype=v.dtype) + skew(v), rotation)


def _rotvec(R: torch.Tensor) -> torch.Tensor:
    """Impedance rotation logarithm, including its largest-row convention near pi."""
    cosine = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    # acos at either endpoint has infinite slope; both endpoint branches below
    # have a defined finite value. Never differentiate an unused singular operand.
    interior = cosine.abs() < 1
    angle = torch.where(interior, cosine, 0.0).acos()
    angle = torch.where(cosine == 1, 0.0, torch.where(cosine == -1, math.pi, angle))
    w = torch.stack(
        (
            R[..., 2, 1] - R[..., 1, 2],
            R[..., 0, 2] - R[..., 2, 0],
            R[..., 1, 0] - R[..., 0, 1],
        ),
        dim=-1,
    )
    small = angle < 1e-6
    near_pi = math.pi - angle <= 1e-4
    regular_angle = torch.where(small | near_pi, 1.0, angle)
    regular = (regular_angle / (2 * regular_angle.sin()))[..., None] * w

    B = (R + R.mT) / 2 - cosine[..., None, None] * torch.eye(3, device=R.device, dtype=R.dtype)
    row = B.diagonal(dim1=-2, dim2=-1).argmax(-1)
    axis = B.gather(-2, row[..., None, None].expand(*row.shape, 1, 3)).squeeze(-2)
    length = torch.linalg.vector_norm(axis, dim=-1, keepdim=True)
    axis = axis / torch.where(near_pi[..., None], length.clamp_min(1e-30), 1.0)
    axis = torch.where((axis * w).sum(-1, keepdim=True) >= 0, axis, -axis)
    return torch.where(
        small[..., None], 0.5 * w, torch.where(near_pi[..., None], angle[..., None] * axis, regular)
    )


def _clamp_target(p: torch.Tensor, cfg: ImpCartesianActionCfg) -> torch.Tensor:
    x = p[..., 0].clamp(*cfg.workspace_x)
    y = p[..., 1].clamp(*cfg.workspace_y)
    radius = torch.linalg.vector_norm(torch.stack((x, y), -1), dim=-1)
    factor = cfg.workspace_r / radius.clamp_min(cfg.workspace_r)
    return torch.stack(
        ((x * factor).clamp_min(cfg.workspace_x[0]), y * factor, p[..., 2].clamp_min(cfg.floor_z)),
        -1,
    )


def _approach(error: torch.Tensor, velocity: torch.Tensor, vmax: float, amax: float, dt: float):
    distance = torch.linalg.vector_norm(error, dim=-1, keepdim=True)
    at_goal = distance < 1e-12
    speed = amax * (torch.sqrt(0.25 * dt * dt + 2 * distance / amax) - 0.5 * dt)
    goal = error * (speed.clamp_max(vmax) / torch.where(at_goal, 1.0, distance))
    dv = goal - velocity
    max_change = amax * dt
    change = torch.linalg.vector_norm(dv, dim=-1, keepdim=True)
    limited = change > max_change
    scale = torch.where(limited, max_change / torch.where(limited, change, 1.0), 1.0)
    v = velocity + dv * scale
    step = v * dt
    arrive = torch.linalg.vector_norm(step, dim=-1, keepdim=True) >= distance
    step = torch.where(arrive, error, step)
    v = torch.where(arrive, error / dt, v)
    return torch.where(at_goal, 0.0, step), torch.where(at_goal, 0.0, v)


@dataclass(frozen=True)
class SetpointState:
    """Controller memory in base axes, ending in (3,), (3,3), and (6,) linear/angular fields.

    Acceleration is a last-cycle diagnostic in m/s² and rad/s². Only position,
    rotation and velocity are needed to initialize or continue the ramp.
    """

    position: torch.Tensor
    rotation: torch.Tensor
    velocity: torch.Tensor
    acceleration: torch.Tensor | None = None


def propagate_setpoint(
    state: SetpointState,
    target_p: torch.Tensor,
    target_R: torch.Tensor,
    cfg: ImpCartesianActionCfg,
    cycles: int = 10,
) -> SetpointState:
    """Track one fresh TCP target over host cycles, preserving the full autograd path."""
    p, R, velocity, acceleration = (
        state.position,
        state.rotation,
        state.velocity,
        state.acceleration,
    )
    target_p = _clamp_target(target_p, cfg)
    dt = cfg.host_dt
    for _ in range(cycles):
        step, v = _approach(
            target_p - p, velocity[..., :3], cfg.setpoint_speed, cfg.setpoint_accel, dt
        )
        turn, w = _approach(
            _rotvec(_mm3(target_R, R.mT)),
            velocity[..., 3:],
            cfg.setpoint_ang_speed,
            cfg.setpoint_ang_accel,
            dt,
        )
        next_velocity = torch.cat((v, w), -1)
        acceleration = (next_velocity - velocity) / dt
        p, R, velocity = p + step, _mm3(_rotation_from_vector(turn), R), next_velocity
    return SetpointState(p, R, velocity, acceleration)


def relative_target(
    q: torch.Tensor, action: torch.Tensor, scale: tuple[float, float]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Measured TCP plus clipped position/rotation deltas in base axes.

    Pass (cfg.position_scale, cfg.orientation_scale) from the relative impedance
    action preset. Torch clamp has unit derivative through both endpoints.
    """
    p, R = IiwaKinematics.tcp_pose(q)
    delta = action[..., :6].to(q.dtype).clamp(-1, 1)
    return p + scale[0] * delta[..., :3], _mm3(_rotation_from_vector(scale[1] * delta[..., 3:]), R)


_SPRING = ImpCfg()


def _spring_command(q_des: torch.Tensor, qdot_des: torch.Tensor) -> torch.Tensor:
    return q_des + _SPRING.lead_s * qdot_des


@cache
@torch.compiler.assume_constant_result
@torch.inference_mode(False)
def _spring_constants(device: torch.device, dtype: torch.dtype):
    return (
        torch.tensor(_SPRING.spring_k, device=device, dtype=dtype),
        torch.tensor(_SPRING.spring_torque_limit, device=device, dtype=dtype),
    )


def spring_load(q: torch.Tensor, q_des: torch.Tensor, qdot_des: torch.Tensor) -> torch.Tensor:
    """Dimensionless per-joint spring torque / cap, before cabinet transport delay."""
    k, cap = _spring_constants(q.device, q.dtype)
    return (_spring_command(q_des, qdot_des) - q).abs() * k / cap


@dataclass(frozen=True)
class GripperGeometry:
    """Base-frame poses in body_ids / geom_ids order, with compiled local half sizes in m.

    pad_box_indices indexes the four pad boxes in the geom arrays. For the eight
    mesh collisions, geom_half_size gives the enclosing extents of each mesh.
    """

    body_position: torch.Tensor
    body_rotation: torch.Tensor
    geom_position: torch.Tensor
    geom_rotation: torch.Tensor
    geom_half_size: torch.Tensor
    geom_aabb: torch.Tensor
    mesh_hulls: tuple

    def collision_boxes(self):
        """World OBBs enclosing all moving meshes and pads, with compiled mesh-local offsets."""
        centres = self.geom_position + (self.geom_rotation @ self.geom_aabb[:, :3, None]).squeeze(
            -1
        )
        return centres, self.geom_rotation, self.geom_aabb[:, 3:]

    def mesh_gaps_on_box_axes(self, box_p, box_R, box_half):
        """Additional separating distances (m) on the three box normals, for each convex mesh.

        Primitive pads already have exact projections in the OBB test. For a
        mesh a positive projected gap certifies separation of the real hull.
        """
        lower, upper = self.mesh_bounds_on_axes(box_p, box_R)
        return (torch.maximum(lower, -upper) - box_half.unsqueeze(-2)).amax(-1)

    def mesh_bounds_on_axes(self, origin, frame):
        """Per-mesh convex support intervals along the three shared axes of one or more boxes.

        Bounds are in the supplied frame, in metres. The four primitive pad slots
        have unbounded intervals; their box-vs-box projections are already exact.
        """
        no_lower = origin.new_full(origin.shape, -torch.inf)
        lows = [no_lower] * self.geom_position.shape[-2]
        highs = [-no_lower] * self.geom_position.shape[-2]
        for slots, vertices in self.mesh_hulls:
            geom_p = self.geom_position[..., slots, :]
            geom_R = self.geom_rotation[..., slots, :, :]
            axes = geom_R.mT @ frame.unsqueeze(-3)
            centre = (
                frame.mT.unsqueeze(-3) @ (geom_p - origin.unsqueeze(-2)).unsqueeze(-1)
            ).squeeze(-1)
            # Jacobians need only the two extreme vertices per axis. Retaining
            # every projected hull vertex at every imagined step wastes memory.
            with torch.no_grad():
                projected = torch.einsum("vd,...dk->...vk", vertices, axes)
                lo, hi = projected.argmin(-2), projected.argmax(-2)
            lower = (vertices[lo] * axes.mT).sum(-1) + centre
            upper = (vertices[hi] * axes.mT).sum(-1) + centre
            for i, slot in enumerate(slots):
                lows[slot] = lower[..., i, :]
                highs[slot] = upper[..., i, :]
        return torch.stack(lows, -2), torch.stack(highs, -2)


def _gripper_rotation_matrices(quaternions):
    matrices = np.empty((len(quaternions), 9))
    for matrix, quaternion in zip(matrices, quaternions, strict=True):
        mujoco.mju_quat2Mat(matrix, quaternion)
    return matrices.reshape(-1, 3, 3)


class GripperKinematics:
    """Read the 2F-85 tree once from an MjModel. Hinge coordinates follow joint_ids (compiled order).

    Use gripper(q, hinges) for all moving finger collisions and gripper.opening(geometry) for the pad gap.
    Use prefix="" for a standalone robot MjModel. Poses use the iiwa base frame, metres and radians.
    """

    def __init__(self, model: mujoco.MjModel, *, prefix: str = "robot/"):
        flange = model.body(prefix + names.FLANGE_BODY).id
        finger_ids = [model.body(prefix + name).id for name in names.GRIPPER_FINGER_BODIES]
        ancestors = set()
        for body in finger_ids:
            while body != flange and body not in ancestors:
                ancestors.add(body)
                body = int(model.body_parentid[body])
        self.body_ids = tuple(sorted(ancestors))
        self.joint_ids = tuple(
            int(model.body_jntadr[b]) for b in self.body_ids if model.body_jntnum[b]
        )
        self.joint_names = tuple(model.joint(j).name.removeprefix(prefix) for j in self.joint_ids)
        self.geom_ids = tuple(
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] in finger_ids
            and (model.geom_contype[g] or model.geom_conaffinity[g])
        )
        self.pad_box_indices = tuple(
            self.geom_ids.index(model.geom(f"{prefix}gripper_{side}_pad{i}").id)
            for side in ("right", "left")
            for i in (1, 2)
        )
        self._drivers = tuple(self.joint_names.index(name) for name in names.GRIPPER_DRIVER_JOINTS)
        # Slot zero in the pose list is the supplied flange, followed by ancestors in parent-first order.
        slots = {body: i for i, body in enumerate((flange, *self.body_ids))}
        self._parents = tuple(slots[model.body_parentid[b]] for b in self.body_ids)
        self._hinges = tuple(
            self.joint_ids.index(model.body_jntadr[b]) if model.body_jntnum[b] else None
            for b in self.body_ids
        )
        self._geom_body = [slots[model.geom_bodyid[g]] - 1 for g in self.geom_ids]
        bodies, joints, geoms = list(self.body_ids), list(self.joint_ids), list(self.geom_ids)
        # A MuJoCo hull graph starts with (nvert, nface), nvert edge-list
        # addresses, then nvert indices into the compiled mesh vertex array.
        # Both hands use the same four meshes; each vertex set is stored once.
        groups = {}
        for slot, geom in enumerate(geoms):
            if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
                groups.setdefault(int(model.geom_dataid[geom]), []).append(slot)
        self._mesh_hulls = []
        for mesh, slots in groups.items():
            graph = model.mesh_graph[model.mesh_graphadr[mesh] :]
            nvert = int(graph[0])
            vertices = model.mesh_vert[model.mesh_vertadr[mesh] + graph[2 + nvert : 2 + 2 * nvert]]
            self._mesh_hulls.append((tuple(slots), vertices))
        axes = model.jnt_axis[joints]
        # K v = axis x v, so exp(K theta) can be evaluated for all hinges together.
        skew = np.cross(axes[:, None, :], np.eye(3)).transpose(0, 2, 1)
        self._local = (
            model.body_pos[bodies],
            _gripper_rotation_matrices(model.body_quat[bodies]),
            model.qpos0[model.jnt_qposadr[joints]],
            model.jnt_pos[joints],
            np.eye(3),
            skew,
            skew @ skew,
            model.geom_pos[geoms],
            _gripper_rotation_matrices(model.geom_quat[geoms]),
            model.geom_size[geoms],
            model.geom_aabb[geoms],
        )
        self._tensors = {}

    def __call__(self, q: torch.Tensor, hinges: torch.Tensor) -> GripperGeometry:
        return self.from_flange(*IiwaKinematics.flange_pose(q), hinges)

    def from_flange(
        self, position: torch.Tensor, rotation: torch.Tensor, hinges: torch.Tensor
    ) -> GripperGeometry:
        """Use a previously computed flange pose to avoid repeating arm FK."""
        key = hinges.device, hinges.dtype
        if key not in self._tensors:
            # Constants built during environment collection must support a later autograd rollout.
            with torch.inference_mode(False):
                self._tensors[key] = (
                    *(
                        torch.as_tensor(x, device=hinges.device, dtype=hinges.dtype)
                        for x in self._local
                    ),
                    torch.tensor(self._geom_body, device=hinges.device),
                    tuple(
                        (slots, torch.as_tensor(vertices, device=hinges.device, dtype=hinges.dtype))
                        for slots, vertices in self._mesh_hulls
                    ),
                )
        (
            offsets,
            mounts,
            qref,
            pivots,
            eye,
            skew,
            skew2,
            geom_p,
            geom_R,
            sizes,
            aabb,
            geom_body,
            hulls,
        ) = self._tensors[key]
        theta = (hinges - qref)[..., None, None]
        turns = eye + theta.sin() * skew + (1 - theta.cos()) * skew2
        shifts = pivots - (turns @ pivots.unsqueeze(-1)).squeeze(-1)
        ps, Rs = [position], [rotation]
        for i, (parent, joint) in enumerate(zip(self._parents, self._hinges, strict=True)):
            p = ps[parent] + (Rs[parent] @ offsets[i].unsqueeze(-1)).squeeze(-1)
            R = Rs[parent] @ mounts[i]
            if joint is not None:
                p = p + (R @ shifts[..., joint, :, None]).squeeze(-1)
                R = R @ turns[..., joint, :, :]
            ps.append(p)
            Rs.append(R)
        body_p, body_R = torch.stack(ps[1:], dim=-2), torch.stack(Rs[1:], dim=-3)
        parents_R = body_R.index_select(-3, geom_body)
        gp = body_p.index_select(-2, geom_body) + (parents_R @ geom_p.unsqueeze(-1)).squeeze(-1)
        return GripperGeometry(body_p, body_R, gp, parents_R @ geom_R, sizes, aabb, hulls)

    def driver_angle(self, hinges: torch.Tensor) -> torch.Tensor:
        """Measured split-tendon angle in rad, shape (..., 1), before CLab's dataset normalization."""
        right, left = self._drivers
        return ((hinges[..., right] + hinges[..., left]) * 0.5).unsqueeze(-1)

    def opening(self, geometry: GripperGeometry) -> torch.Tensor:
        """Minimum inner-face distance in metres for a forward-kinematic hand pose."""
        indices = list(self.pad_box_indices)
        return pad_opening(
            geometry.geom_position[..., indices, :],
            geometry.geom_rotation[..., indices, :, :],
            geometry.geom_half_size[indices],
        )


def pad_opening(
    positions: torch.Tensor, rotations: torch.Tensor, half_sizes: torch.Tensor
) -> torch.Tensor:
    """Minimum inner-face distance in metres, from the right 1/2 then left 1/2 pad boxes.

    Centres and rotation matrices share a frame. Each pair makes one face; the
    2F-85 hinges turn about parallel pad-width axes, so the finite faces' gap
    equals the distance between their two mid-width line segments.
    """
    endpoints = []
    for i, height_sign in enumerate((1, -1, 1, -1)):
        endpoints.append(
            positions[..., i, :]
            - half_sizes[..., i, 1:2] * rotations[..., i, :, 1]
            + height_sign * half_sizes[..., i, 2:3] * rotations[..., i, :, 2]
        )
    a, b, c, d = endpoints
    ab, cd = b - a, d - c

    def to_segment(point, origin, delta):
        t = ((point - origin) * delta).sum(-1) / delta.square().sum(-1)
        residual = point - origin - t.clamp(0, 1).unsqueeze(-1) * delta
        return torch.linalg.vector_norm(residual, dim=-1)

    gaps = torch.stack(
        (
            to_segment(a, c, cd),
            to_segment(b, c, cd),
            to_segment(c, a, ab),
            to_segment(d, a, ab),
        ),
        -1,
    )
    # Opposite endpoints straddle both supporting lines only if the segments intersect.
    width_axis = rotations[..., 0, :, 0]

    def side(direction, offset):
        return (torch.linalg.cross(direction, offset) * width_axis).sum(-1)

    crosses = (side(ab, c - a) * side(ab, d - a) < 0) & (side(cd, a - c) * side(cd, b - c) < 0)
    return torch.where(crosses, 0.0, gaps.amin(-1))


def gripper_target_step(
    target: torch.Tensor, command: torch.Tensor, temperature: float = 1.0
) -> torch.Tensor:
    """Advance the tendon by up to 0.04 rad. Pass equally shaped target and command tensors.

    Negative commands close. The backward command derivative uses the sigmoid
    probability of closing with the supplied positive temperature.
    """
    step = GRIPPER_SPEED * POLICY_DT
    opened = target + (names.GRIPPER_OPEN - target).clamp(-step, step)
    closed = target + (names.GRIPPER_CLOSED - target).clamp(-step, step)
    # Apply the surrogate to the binary choice between reachable targets: a rate-limited move
    # still has a command gradient in mid-stroke.
    soft = torch.sigmoid(-command / temperature)
    return torch.where(command < 0, closed, opened) + (soft - soft.detach()) * (closed - opened)
