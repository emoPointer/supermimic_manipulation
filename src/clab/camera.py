"""Pinhole cameras: a calibration record, attaching it to a MuJoCo spec, and the camera's axes and K from a model.

Owns `CameraCalibration` (one camera's intrinsics and pose in a parent frame), `attach_cameras` (exact pinhole
cameras on existing bodies, without mass or collision geometry), `camera_intrinsic_matrix`, `world_from_optical`,
the axis flip between MuJoCo's render camera and the optical frame (`OPTICAL_FROM_RENDER`) and two small quaternion
helpers. It does not know the cell's cameras or their calibration files (clab.cell.cameras) and renders nothing.

    from clab.camera import OPTICAL_FROM_RENDER, camera_intrinsic_matrix
    K = camera_intrinsic_matrix(model, camera_id, 320, 180)      # (3, 3), pixels

Optical frame: x right, y down, z forward (OpenCV). MuJoCo render camera: x right, y up, z backward. Quaternions
wxyz, positions in metres, intrinsics in pixels of the stated image size.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, Self

import mujoco
import numpy as np

# Optical: right/down/forward. MuJoCo render camera: right/up/backward.
# This maps render-camera coordinates into optical coordinates; its inverse is
# identical. Apply it on the RIGHT of parent-from-optical, never to translation.
OPTICAL_FROM_RENDER = np.diag((1.0, -1.0, -1.0))


def euler_quaternion(deg) -> np.ndarray:
    """The wxyz quaternion of intrinsic xyz Euler angles [deg] (float64)."""
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.radians(np.asarray(deg, dtype=float)), "xyz")
    return q


def rotation_quaternion(rotation: np.ndarray) -> np.ndarray:
    """Return a MuJoCo/Viser wxyz quaternion from a proper rotation matrix."""
    quaternion = np.empty(4)
    mujoco.mju_mat2Quat(quaternion, np.asarray(rotation).reshape(9))
    return quaternion


def attach_cameras(
    spec: mujoco.MjSpec,
    cameras: Sequence[CameraCalibration],
    *,
    frame_bodies: Mapping[str, str],
) -> None:
    """Bind measured frames to explicit compiled bodies; unknown frames fail.

    Camera positions/rotations are relative to those bodies. Intrinsic focal
    lengths and principal offsets use the archived image resolution exactly.
    The virtual sensor uses the image aspect ratio so MuJoCo Warp does not crop
    an artificial square sensor. No existing camera, geometry or physics
    parameter is replaced.
    """
    existing = {camera.name for camera in spec.cameras}
    if len({camera.name for camera in cameras}) != len(cameras):
        raise ValueError("Duplicate calibrated camera names")
    for camera in cameras:
        if camera.name in existing:
            raise ValueError(f"Camera already exists: {camera.name}")
        if camera.parent_frame not in frame_bodies:
            raise ValueError(f"No robot-frame binding for {camera.parent_frame}")
        body_name = frame_bodies[camera.parent_frame]
        parent = spec.body(body_name)
        if parent is None:
            raise ValueError(f"Calibrated parent body does not exist: {body_name}")
        rotation = camera.parent_from_optical[:3, :3] @ OPTICAL_FROM_RENDER
        parent.add_camera(
            name=camera.name,
            mode=mujoco.mjtCamLight.mjCAMLIGHT_FIXED,
            pos=camera.parent_from_optical[:3, 3],
            quat=rotation_quaternion(rotation),
            resolution=(camera.width, camera.height),
            sensor_size=(float(camera.width), float(camera.height)),
            focal_pixel=(camera.intrinsic[0, 0], camera.intrinsic[1, 1]),
            # MuJoCo principal offsets are image-centre minus optical cx/cy.
            principal_pixel=(
                camera.width / 2 - camera.intrinsic[0, 2],
                camera.height / 2 - camera.intrinsic[1, 2],
            ),
            ipd=0.0,
        )


def camera_intrinsic_matrix(
    model: mujoco.MjModel, camera_id: int, width: int, height: int
) -> np.ndarray:
    """Return the pinhole K used by MuJoCo Warp at this render resolution.

    Physical sensors are centre-cropped to the render aspect ratio by Warp.
    Its intrinsic principal entries are signed physical offsets from centre,
    not optical pixel coordinates. Cameras without a physical sensor use fovy.
    Orthographic cameras do not have a pinhole K and are rejected.
    """
    if any(
        isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size <= 0
        for size in (width, height)
    ):
        raise ValueError("Camera render dimensions must be positive integers")
    if not 0 <= camera_id < model.ncam:
        raise ValueError(f"Invalid camera ID: {camera_id}")
    if model.cam_projection[camera_id] != mujoco.mjtProjection.mjPROJ_PERSPECTIVE:
        raise ValueError("A pinhole intrinsic matrix requires a perspective camera")
    sensor = np.asarray(model.cam_sensorsize[camera_id], dtype=float)
    if not np.isfinite(sensor).all():
        raise ValueError("Camera sensor dimensions must be finite")
    if sensor[1] != 0:
        intrinsic = np.asarray(model.cam_intrinsic[camera_id], dtype=float)
        if (sensor <= 0).any() or not np.isfinite(intrinsic).all() or (intrinsic[:2] <= 0).any():
            raise ValueError(
                "Camera sensor dimensions and focal lengths must be positive and finite"
            )
        sensor_width, sensor_height = sensor
        aspect = width / height
        if aspect > sensor_width / sensor_height:
            sensor_height = sensor_width / aspect
        elif aspect < sensor_width / sensor_height:
            sensor_width = sensor_height * aspect
        scale = np.array((width / sensor_width, height / sensor_height))
        fx, fy = intrinsic[:2] * scale
        cx, cy = np.array((width, height)) / 2 - intrinsic[2:] * scale
    else:
        fovy = float(model.cam_fovy[camera_id])
        if not np.isfinite(fovy) or not 0 < fovy < 180:
            raise ValueError("Perspective camera fovy must be finite and between 0 and 180 degrees")
        fx = fy = height / (2 * np.tan(np.deg2rad(fovy) / 2))
        cx, cy = width / 2, height / 2
    return np.array(((fx, 0, cx), (0, fy, cy), (0, 0, 1)), dtype=float)


def world_from_optical(data: mujoco.MjData, camera_id: int) -> np.ndarray:
    """Return a camera's current world pose in the original optical convention."""
    transform = np.eye(4)
    transform[:3, :3] = data.cam_xmat[camera_id].reshape(3, 3) @ OPTICAL_FROM_RENDER
    transform[:3, 3] = data.cam_xpos[camera_id]
    return transform


@dataclass(frozen=True)
class CameraCalibration:
    """Metres and OpenCV optical axes: x right, y down, z forward."""

    name: str
    parent_frame: str
    optical_frame: str
    image_topic: str
    width: int
    height: int
    parent_from_optical: np.ndarray
    intrinsic: np.ndarray
    holdout_translation_rms_mm: float
    holdout_rotation_rms_deg: float

    @classmethod
    def from_mapping(cls, record: Mapping[str, Any]) -> Self:
        """Read camera fields while leaving scene-only provenance with its owner."""
        return cls(**{field.name: record[field.name] for field in fields(cls)})

    def __post_init__(self) -> None:
        if not self.name.isidentifier() or not self.parent_frame or not self.optical_frame:
            raise ValueError("Camera and frame names must be explicit and valid")
        if not self.image_topic.startswith("/"):
            raise ValueError(f"{self.name}: expected an absolute recorded image topic")
        if any(type(size) is not int or size <= 0 for size in (self.width, self.height)):
            raise ValueError(f"{self.name}: image dimensions must be positive integers")
        transform = np.array(self.parent_from_optical, dtype=np.float64, copy=True)
        intrinsic = np.array(self.intrinsic, dtype=np.float64, copy=True)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError(f"{self.name}: expected a finite 4x4 parent-from-optical transform")
        rotation = transform[:3, :3]
        if not (
            np.allclose(transform[3], (0, 0, 0, 1), atol=1e-10, rtol=0)
            and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-8, rtol=0)
            and np.isclose(np.linalg.det(rotation), 1, atol=1e-8, rtol=0)
        ):
            raise ValueError(f"{self.name}: transform is not a proper rigid transform")
        if intrinsic.shape != (3, 3) or not np.isfinite(intrinsic).all():
            raise ValueError(f"{self.name}: expected a finite 3x3 intrinsic matrix")
        if not (
            intrinsic[0, 0] > 0
            and intrinsic[1, 1] > 0
            and np.allclose(intrinsic[2], (0, 0, 1), atol=1e-10, rtol=0)
            and intrinsic[0, 1] == 0
            and intrinsic[1, 0] == 0
            and 0 <= intrinsic[0, 2] <= self.width
            and 0 <= intrinsic[1, 2] <= self.height
        ):
            raise ValueError(f"{self.name}: unsupported or invalid pinhole intrinsics")
        for error in (self.holdout_translation_rms_mm, self.holdout_rotation_rms_deg):
            if not math.isfinite(error) or error < 0:
                raise ValueError(f"{self.name}: residual must be nonnegative and finite")
        transform.setflags(write=False)
        intrinsic.setflags(write=False)
        object.__setattr__(self, "parent_from_optical", transform)
        object.__setattr__(self, "intrinsic", intrinsic)

    @property
    def fovy(self) -> float:
        """Centred vertical FOV in radians, for approximate browser navigation."""
        return 2 * math.atan(self.height / (2 * self.intrinsic[1, 1]))
