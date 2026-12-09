"""The cell's two camera calibrations and the rectification of real frames into the sim's pinhole cameras.

Owns the hand-eye records under assets/calibration (wrist D405 on iiwa_link_flange, env D455 in iiwa_link_0; from
the real client's hand_eye_solve.py), `load_hand_eye` (a record as a zero-distortion pinhole camera at any 16:9
size), `calibration_id` (the fingerprint a bundle's background plate is tied to), `distort` and `Rectifier`.
It does not attach cameras to a model (clab.camera, cell.robot, cell.scene).

    from clab.cell.cameras import Rectifier, load_hand_eye
    sim_like = Rectifier("env", width=320, height=180)(real_bgr_1280x720)

Calibrated at 1280x720; intrinsics in pixels, extrinsics in metres as parent_from_optical (optical frame: x right,
y down, z forward). Only 16:9 sizes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from clab.camera import CameraCalibration

CALIBRATION = Path(__file__).resolve().parent / "assets/calibration"
FILES = {"wrist": "wrist_d405.json", "env": "env_d455.json"}
NAMES = {"wrist": "wrist_camera", "env": "env_camera"}


def load_record(name: str) -> dict:
    return json.loads((CALIBRATION / FILES[name]).read_text())


def calibration_id(name: str) -> str:
    """Fingerprint of a camera's calibration (extrinsic and intrinsics). Images tied to one calibration, such as a
    bundle's background plate, record it and are refused under another (the D455 was knocked and re-calibrated
    on 2026-11-02)."""
    record = load_record(name)
    blob = json.dumps({"T": record["parent_from_optical"], "K": record["intrinsics"]}, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def load_hand_eye(name: str, width: int | None = None, height: int | None = None) -> CameraCalibration:
    """`wrist` (D405 on iiwa_link_flange) or `env` (D455 in iiwa_link_0) as a zero-distortion pinhole
    camera; the intrinsics are scaled from the calibrated 1280x720 colour stream to width x height
    (same aspect). The RealSense colour streams have small inverse Brown-Conrady coefficients (k1 about
    -0.055) that the MuJoCo/gsplat pinhole renderers ignore."""
    record = load_record(name)
    intr = record["intrinsics"]
    w0, h0 = intr["width"], intr["height"]
    width, height = width or w0, height or h0
    sx, sy = width / w0, height / h0
    if not np.isclose(sx, sy, rtol=1e-3):
        raise ValueError(f"{name}: {width}x{height} changes the {w0}x{h0} aspect ratio")
    K = np.array([[intr["fx"] * sx, 0.0, (intr["ppx"] + 0.5) * sx - 0.5],
                  [0.0, intr["fy"] * sy, (intr["ppy"] + 0.5) * sy - 0.5],
                  [0.0, 0.0, 1.0]])
    return CameraCalibration(
        name=NAMES[name], parent_frame=record["parent_frame"], optical_frame=f"{NAMES[name]}_optical",
        image_topic=record["image_topic"], width=int(width), height=int(height),
        parent_from_optical=np.asarray(record["parent_from_optical"], dtype=float), intrinsic=K,
        holdout_translation_rms_mm=float(record["holdout_translation_rms_mm"]),
        holdout_rotation_rms_deg=float(record["holdout_rotation_rms_deg"]))


def distort(xy: np.ndarray, coeffs) -> np.ndarray:
    """Undistorted -> distorted normalised image coordinates (..., 2) of a RealSense colour stream.

    The streams report "inverse Brown-Conrady" coefficients (k1 k2 p1 p2 k3), but librealsense 2.55 applies
    them FORWARD, as rs2_project_point_to_pixel: radial factor first, then the tangential terms on the
    radially scaled coordinates with r2 of the undistorted ones. Checked against the SDK to 0.0001 px
    (the real client's hand_eye_common.py, 2026-10-29); applying the polynomial to distorted coordinates, as
    older SDK documentation describes, is 19 px off in the corners of a 1280x720 frame."""
    k1, k2, p1, p2, k3 = coeffs
    x, y = xy[..., 0], xy[..., 1]
    r2 = x * x + y * y
    f = 1 + k1 * r2 + k2 * r2 * r2 + k3 * r2 ** 3
    x, y = x * f, y * f
    return np.stack((x + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)), -1)


class Rectifier:
    """Real colour (or aligned depth) frames -> the sim's pinhole camera, load_hand_eye(name, width, height).

    `stream` is the RealSense intrinsics record of the stream the frames come from (width, height, fx, fy,
    ppx, ppy, coeffs; rs_snapshot and rs_view write it), default the calibrated 1280x720 stream. Any 16:9
    stream to any 16:9 output: frames are remapped at the stream's size to the calibrated K scaled to it,
    which removes the distortion and absorbs the D455's focal drift while it warms up (up to 0.2 %), and
    then area-resized. Barrel distortion shrinks the image, so the pinhole frame is covered everywhere."""

    def __init__(self, name: str, stream: dict | None = None, width: int | None = None, height: int | None = None):
        stream = stream or load_record(name)["intrinsics"]
        sw, sh = stream["width"], stream["height"]
        self.size = (width or sw, height or sh)
        self.intrinsic = load_hand_eye(name, *self.size).intrinsic
        K = load_hand_eye(name, sw, sh).intrinsic
        u, v = np.meshgrid(np.arange(sw, dtype=float), np.arange(sh, dtype=float))
        xy = distort(np.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]), -1), stream["coeffs"])
        self.map_x = (xy[..., 0] * stream["fx"] + stream["ppx"]).astype(np.float32)
        self.map_y = (xy[..., 1] * stream["fy"] + stream["ppy"]).astype(np.float32)
        outside = max(-self.map_x.min(), self.map_x.max() - (sw - 1), -self.map_y.min(), self.map_y.max() - (sh - 1))
        if outside > 1.0:
            raise ValueError(f"{name}: the {sw}x{sh} stream misses {outside:.1f} px of the calibrated view")

    def __call__(self, image: np.ndarray, depth: bool = False) -> np.ndarray:
        """Rectified copy; depth=True samples the nearest pixel, so no depth is mixed across edges."""
        out = cv2.remap(image, self.map_x, self.map_y, cv2.INTER_NEAREST if depth else cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        if out.shape[1::-1] != self.size:
            out = cv2.resize(out, self.size, interpolation=cv2.INTER_NEAREST if depth else cv2.INTER_AREA)
        return out
