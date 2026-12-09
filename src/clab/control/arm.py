"""A fixed-base serial arm batched over worlds: link configuration, forward kinematics, Jacobian, inertia, workspace.

Owns `ArmLinkCfg` (one link: joint frame, axis, mass, COM, inertia), `ArmFrames`, `BatchedArm` (frames, TCP pose,
Jacobian and joint-space inertia in torch, float32 or float64), the rotation helpers `rotation_vector`,
`rotation_from_vector`, `skew`, and `TcpWorkspace` (box plus far and near arcs, with its clamp). No control law
(control.osc, control.impedance) and no simulator imports: the same model runs on the robot.

    from clab.control.arm import ArmLinkCfg, BatchedArm, TcpWorkspace
    arm = BatchedArm(links, tcp, armature, "cuda:0")

The arm's base frame; metres, radians, kilograms; quaternions wxyz; rotations as 3 x 3 matrices.
"""

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch


@dataclass(frozen=True)
class ArmLinkCfg:
    """One link of the chain: its joint frame in the parent link (`position`, `quaternion` wxyz), the joint
    `axis`, mass [kg], `com` [m] and the rotational inertia about the COM, all in the link frame."""

    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]
    axis: tuple[float, float, float]
    com: tuple[float, float, float]
    mass: float
    inertia: tuple[float, float, float, float, float, float] = (0.0,) * 6  # xx xy xz yy yz zz

    def __post_init__(self):
        for name, size in (("position", 3), ("quaternion", 4), ("axis", 3), ("com", 3)):
            value = getattr(self, name)
            if len(value) != size or not all(math.isfinite(x) for x in value):
                raise ValueError(f"Invalid serial-chain {name}")
        if not math.isfinite(self.mass) or self.mass <= 0:
            raise ValueError("Serial-chain link mass must be positive")
        for name in ("axis", "quaternion"):
            if not math.isclose(sum(x * x for x in getattr(self, name)), 1.0, abs_tol=1e-8):
                raise ValueError(f"Serial-chain {name} must be normalized")
        if len(self.inertia) != 6 or not all(math.isfinite(v) for v in self.inertia):
            raise ValueError("Arm link inertia must contain six finite values")


class ArmFrames(NamedTuple):
    """Link frames at q, all (num_envs, joints, ...): after each joint's rotation, axes before it."""

    rotation: torch.Tensor
    origin: torch.Tensor
    axis: torch.Tensor


def skew(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).reshape((*v.shape[:-1], 3, 3))


def rotation_from_vector(v: torch.Tensor) -> torch.Tensor:
    """Rodrigues: rotation matrices of rotation vectors (..., 3)."""
    angle = v.norm(dim=-1, keepdim=True)
    axis = v / angle.clamp_min(1e-12)
    K = skew(axis)
    s, c = torch.sin(angle)[..., None], torch.cos(angle)[..., None]
    return torch.eye(3, dtype=v.dtype, device=v.device) + s * K + (1 - c) * K @ K


def rotation_vector(R: torch.Tensor) -> torch.Tensor:
    """Rotation vectors (axis x angle) of rotation matrices, accurate near 0 and near pi."""
    w = torch.stack(
        (R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]), -1
    )
    cosine = 0.5 * (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2] - 1)
    sine = 0.5 * w.norm(dim=-1)
    angle = torch.atan2(sine, cosine)
    scale = torch.where(sine > 1e-4, angle / (2 * sine.clamp_min(1e-9)), 0.5 + 0 * angle)
    regular = scale[..., None] * w
    # near pi: the axis is the largest column of the symmetric part, its sign that of w
    B = 0.5 * (R + R.transpose(-1, -2)) - cosine[..., None, None] * torch.eye(3, device=R.device)
    column = torch.diagonal(B, dim1=-2, dim2=-1).argmax(-1)
    axis = torch.gather(B, -1, column[..., None, None].expand((*column.shape, 3, 1)))[..., 0]
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    axis = torch.where((axis * w).sum(-1, keepdim=True) < 0, -axis, axis)
    return torch.where(((sine < 1e-3) & (cosine < 0))[..., None], angle[..., None] * axis, regular)


class BatchedArm:
    """Forward kinematics, Jacobians and joint-space inertia of a serial arm of ArmLinkCfg.

    `armature` is added to the diagonal of the inertia. Inertial parameters of a tool may be lumped
    into the last link; `tip` and points passed in are in the last link's frame."""

    def __init__(
        self,
        links: tuple[ArmLinkCfg, ...],
        tip: tuple[float, float, float],
        armature: tuple[float, ...],
        device: str,
    ):
        n = len(links)
        if len(armature) != n or not all(math.isfinite(v) and v >= 0 for v in armature):
            raise ValueError("Arm armature needs one finite nonnegative value per joint")

        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=device)

        self.joints = n
        self.position = tensor([link.position for link in links])
        self.axis = tensor([link.axis for link in links])
        self.origin_rotation = _quaternion_rotation(tensor([link.quaternion for link in links]))
        self.skew = skew(self.axis)
        self.mass = tensor([link.mass for link in links])
        self.com = tensor([link.com for link in links])
        self.inertia = tensor(
            [
                ((i[0], i[1], i[2]), (i[1], i[3], i[4]), (i[2], i[4], i[5]))
                for i in (link.inertia for link in links)
            ]
        )
        self.tip = tensor(tip)
        self.armature = torch.diag(tensor(armature))
        self.moves = torch.tril(torch.ones((n, n), device=device))  # [k, j]: joint j moves link k

    def frames(self, q: torch.Tensor) -> ArmFrames:
        count = q.shape[0]
        R = torch.eye(3, device=q.device).expand(count, 3, 3)
        p = torch.zeros((count, 3), device=q.device)
        rotation, origin, axis = [], [], []
        s, c = torch.sin(q)[..., None, None], torch.cos(q)[..., None, None]
        joint = torch.eye(3, device=q.device) + s * self.skew + (1 - c) * self.skew @ self.skew
        for k in range(self.joints):
            p = p + (R @ self.position[k]).reshape(count, 3)
            R = R @ self.origin_rotation[k]
            axis.append((R @ self.axis[k]).reshape(count, 3))
            R = R @ joint[:, k]
            rotation.append(R)
            origin.append(p)
        return ArmFrames(torch.stack(rotation, 1), torch.stack(origin, 1), torch.stack(axis, 1))

    def last_link_point(self, frames: ArmFrames, point: torch.Tensor) -> torch.Tensor:
        return frames.origin[:, -1] + (frames.rotation[:, -1] @ point).reshape(-1, 3)

    def tip_pose(self, frames: ArmFrames) -> tuple[torch.Tensor, torch.Tensor]:
        return self.last_link_point(frames, self.tip), frames.rotation[:, -1]

    def point_jacobian(self, frames: ArmFrames, point: torch.Tensor) -> torch.Tensor:
        """Linear Jacobian (num_envs, 3, joints) of a world point moving with the last link."""
        return torch.linalg.cross(frames.axis, point[:, None] - frames.origin).transpose(1, 2)

    def jacobian(self, frames: ArmFrames, point: torch.Tensor) -> torch.Tensor:
        """Geometric Jacobian (num_envs, 6, joints): linear, then angular velocity."""
        return torch.cat((self.point_jacobian(frames, point), frames.axis.transpose(1, 2)), 1)

    def mass_matrix(self, frames: ArmFrames) -> torch.Tensor:
        """Joint-space inertia M(q) + armature: the links' COM Jacobians, J^T diag(m, I) J."""
        R, origin, axis = frames.rotation, frames.origin, frames.axis
        com = origin + (R @ self.com[..., None])[..., 0]
        arm = com[:, :, None] - origin[:, None]  # [k, j]: from joint j to the COM of link k
        spin = axis[:, None].expand_as(arm)
        moves = self.moves[None, :, :, None]
        linear, angular = torch.linalg.cross(spin, arm) * moves, spin * moves
        world_inertia = R @ self.inertia @ R.transpose(-1, -2)
        M = torch.einsum("k,bkic,bkjc->bij", self.mass, linear, linear)
        M = M + torch.einsum("bkic,bkcd,bkjd->bij", angular, world_inertia, angular)
        return M + self.armature

    def weight_torque(
        self, frames: ArmFrames, point: torch.Tensor, mass: float, gravity: torch.Tensor
    ) -> torch.Tensor:
        """Joint torque applied by a point mass at `point` (last link frame) under gravity."""
        world = self.last_link_point(frames, point)
        return (self.point_jacobian(frames, world).transpose(1, 2) @ (mass * gravity))[..., 0]


def _quaternion_rotation(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ),
        -1,
    ).reshape((*q.shape[:-1], 3, 3))


_ARC_TOLERANCE = 1e-6  # m, float32 rounding of a point clamped onto an arc


@dataclass(frozen=True)
class TcpWorkspace:
    """TCP target region in the base frame: x/y box, far arc r <= r_max about the base axis, floor.

    (reach_z, reach_r) is an optional near arc: the smallest r a target may have at each height,
    linear in between and constant beyond the ends. It keeps joint margin that the box does not
    express. `contains` is the box, the far arc and the floor; `clamp` and `contains_reachable`
    also apply the near arc."""

    x: tuple[float, float]
    y: tuple[float, float]
    z_min: float
    r_max: float
    reach_z: tuple[float, ...] = ()
    reach_r: tuple[float, ...] = ()

    def __post_init__(self):
        if self.x[0] >= self.x[1] or self.y[0] >= self.y[1] or self.r_max <= 0:
            raise ValueError("TCP workspace bounds must be ordered")
        if len(self.reach_z) != len(self.reach_r) or len(self.reach_z) == 1:
            raise ValueError("TCP near arc needs matching heights and radii, at least two")
        if any(a >= b for a, b in zip(self.reach_z, self.reach_z[1:], strict=False)):
            raise ValueError("TCP near arc heights must increase")

    def min_reach(self, z: torch.Tensor) -> torch.Tensor:
        if not self.reach_z:
            return torch.zeros_like(z)
        knots, radii = z.new_tensor(self.reach_z), z.new_tensor(self.reach_r)
        high = torch.bucketize(z, knots).clamp(1, len(knots) - 1)
        low = high - 1
        t = ((z - knots[low]) / (knots[high] - knots[low])).clamp(0, 1)
        return radii[low] + t * (radii[high] - radii[low])

    def contains(self, p: torch.Tensor) -> torch.Tensor:
        x, y, z = p.unbind(-1)
        return (
            (x >= self.x[0])
            & (x <= self.x[1])
            & (y >= self.y[0])
            & (y <= self.y[1])
            & (z >= self.z_min)
            & (torch.hypot(x, y) <= self.r_max + _ARC_TOLERANCE)
        )

    def contains_reachable(self, p: torch.Tensor) -> torch.Tensor:
        radius = torch.hypot(p[..., 0], p[..., 1])
        return self.contains(p) & (radius >= self.min_reach(p[..., 2]) - _ARC_TOLERANCE)

    def clamp(self, p: torch.Tensor) -> torch.Tensor:
        """Targets moved inside: box first, then onto the arcs along their radius."""
        x, y, z = p.unbind(-1)
        x, y, z = x.clamp(*self.x), y.clamp(*self.y), z.clamp_min(self.z_min)
        r = torch.hypot(x, y).clamp_min(1e-6)
        scale = (self.r_max / r).clamp_max(1) * (self.min_reach(z) / r).clamp_min(1)
        return torch.stack(((x * scale).clamp_min(self.x[0]), y * scale, z), -1)
