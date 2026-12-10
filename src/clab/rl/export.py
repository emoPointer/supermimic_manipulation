"""Export a SuperMimic actor and run it with CPU PyTorch on the KUKA cell.

    export_policy("model.pt", "actor.pt")
    policy = DeployedKukaPolicy("actor.pt")
    policy.reset()
    raw_action, target = policy.act(frame, tcp_pos, tcp_quat_wxyz)

Supply one clean actor frame at 20 Hz. For the easy tasks its order is the
object or key in the goal frame (9), previous raw action (7), arm angles (7),
gripper driver angle (1), TCP in the base (9), object or key in the TCP (9),
and goal in the TCP (9). Pack each pose as xyz followed by rotation matrix
columns 0 and 1. For drawer, the physical frame ends with slide position (m) and
velocity (m/s). Pass its 13 current process features as `extra` on every call.
TCP measurements and targets are in iiwa_link_0, metres and wxyz.
This module computes the command sent to the impedance controller. The
controller owns workspace limits, setpoint tracking and tendon slew.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

_HISTORY_LENGTH = 5
_POS_SCALE, _ROT_SCALE = 0.02, 0.1
_GRIPPER_OPEN, _GRIPPER_CLOSED = 0.0, 0.8


def export_policy(checkpoint: str | Path, output: str | Path) -> None:
    """Write a CPU actor bundle, including the checkpoint's empirical normalization."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor = state["agent"]["policy"]
    obs_dim = actor["obs_norm._mean"].shape[-1]
    extra_dim = 13 if state["task"] == "drawer" else 0
    hidden = list(state["config"]["policy_hidden"])
    config = {
        "policy_hidden": hidden,
        "obs_dim": obs_dim,
        "frame_dim": (obs_dim - extra_dim) // _HISTORY_LENGTH,
        "history_length": _HISTORY_LENGTH,
        "action_dim": actor[f"net.{2 * len(hidden)}.bias"].numel(),
        "amp": "none",
    }
    if extra_dim:
        config["extra_dim"] = extra_dim
    metadata = {
        "task": state["task"],
        "controller": "imp",
        "input_mode": "relative",
        "rotation_representation": "6d_columns_0_1",
        "pos_scale": _POS_SCALE,
        "rot_scale": _ROT_SCALE,
        "policy_dt": 0.05,
        "gripper_open": _GRIPPER_OPEN,
        "gripper_closed": _GRIPPER_CLOSED,
        "base_frame": "iiwa_link_0",
        "quat_order": "wxyz",
        "actor_input_normalization": state["actor_input_normalization"],
        "training_amp": state["config"]["amp"],
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": dict(actor), "config": config, "metadata": metadata}, path)


@dataclass(frozen=True)
class AbsoluteTarget:
    """Measured-TCP-relative command in base axes; CLab uses -1 to close and +1 to open."""

    target_pos: torch.Tensor
    target_quat_wxyz: torch.Tensor
    gripper_binary: torch.Tensor
    gripper_target_rad: torch.Tensor


def relative_to_absolute_target(
    raw_action, tcp_pos, tcp_quat_wxyz, *, pos_scale=_POS_SCALE, rot_scale=_ROT_SCALE,
    gripper_open=_GRIPPER_OPEN, gripper_closed=_GRIPPER_CLOSED,
) -> AbsoluteTarget:
    """Compose a clipped base-frame delta with a measured unit quaternion (also batched)."""
    raw = torch.as_tensor(raw_action, dtype=torch.float64, device="cpu")
    pos = torch.as_tensor(tcp_pos, dtype=torch.float64, device="cpu")
    quat = torch.as_tensor(tcp_quat_wxyz, dtype=torch.float64, device="cpu")
    delta = raw[..., :6].clamp(-1, 1)
    target_pos = pos + pos_scale * delta[..., :3]
    turn = rot_scale * delta[..., 3:]
    half_angle = 0.5 * turn.norm(dim=-1, keepdim=True)
    # The left Hamilton product implements R_delta @ R_measured, including at pi.
    dw = half_angle.cos()
    dv = 0.5 * torch.sinc(half_angle / torch.pi) * turn
    w, v = quat[..., :1], quat[..., 1:]
    target_quat = torch.cat((
        dw * w - (dv * v).sum(-1, keepdim=True),
        dw * v + w * dv + torch.linalg.cross(dv, v),
    ), -1)
    close = raw[..., 6] < 0
    return AbsoluteTarget(target_pos, target_quat, torch.where(close, -1, 1),
                          torch.where(close, gripper_closed, gripper_open))


class DeployedKukaPolicy:
    """One cell's frozen FP32 actor and five-frame history; reset before each episode."""

    def __init__(self, bundle: str | Path):
        data = torch.load(bundle, map_location="cpu", weights_only=True)
        self.config = data["config"]
        self.metadata = data["metadata"]
        actor = data["actor"]
        self.mean = actor["obs_norm._mean"]
        # EmpiricalNormalization adds epsilon after computing the standard deviation.
        self.denominator = actor["obs_norm._std"] + 0.01
        self.layers = [
            (actor[f"net.{i}.weight"], actor[f"net.{i}.bias"])
            for i in range(0, 2 * len(self.config["policy_hidden"]) + 1, 2)
        ]
        self.reset()

    def reset(self) -> None:
        """The next measurement fills every frame, as at a training environment reset."""
        self.history = None

    @torch.inference_mode()
    def act(self, frame, tcp_pos, tcp_quat_wxyz, extra=None) -> tuple[torch.Tensor, AbsoluteTarget]:
        """Return the raw action and absolute TCP command for this frame and current process."""
        frame = torch.as_tensor(frame, dtype=torch.float32, device="cpu").reshape(
            1, self.config["frame_dim"]
        )
        if self.history is None:
            history = frame.repeat(self.config["history_length"], 1)
        else:
            history = torch.cat((self.history[1:], frame))
        observation = history.reshape(1, -1)
        extra_dim = self.config.get("extra_dim", 0)
        if extra_dim:
            if extra is None:
                raise ValueError("Drawer policy requires the current process features in extra")
            process = torch.as_tensor(extra, dtype=torch.float32, device="cpu")
            observation = torch.cat((observation, process.reshape(1, extra_dim)), -1)
        self.history = history
        with torch.autocast("cpu", enabled=False):
            x = (observation - self.mean) / self.denominator
            for weight, bias in self.layers[:-1]:
                x = F.elu(F.linear(x, weight, bias))
            raw = F.linear(x, *self.layers[-1])[0]
        target = relative_to_absolute_target(
            raw, tcp_pos, tcp_quat_wxyz,
            pos_scale=self.metadata["pos_scale"], rot_scale=self.metadata["rot_scale"],
            gripper_open=self.metadata["gripper_open"], gripper_closed=self.metadata["gripper_closed"],
        )
        return raw, target
