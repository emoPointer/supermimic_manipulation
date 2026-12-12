"""Drawer expert targets, process observations and geometric contact proxies.

Use drawer_goal(housing_p, housing_R, slide) for the expert's release position.
Positions and pad widths are metres in iiwa_link_0; rotations are 3-by-3
matrices. The native contact sensors and stateful predicate live in the task.
"""

import math

import torch
from torch.nn.functional import normalize

from clab.expert import fold_yaw, top_down
from clab.rl.task_geometry import (
    _minimum_piece_gap,
    pad_gaps_at_pose,
    pad_pinch_segment,
    pad_segment_overlap,
    part_boxes_on,
    straight_through_gate,
    yaw_of,
)
from clab.tasks.drawer import task

PROCESS_FIELDS = (
    "stage",
    "pod_z0",
    "close_q",
    "grasp_count",
    "release_count",
    "confirmed",
    "pushed",
    "failed",
)
PROCESS_OBS_DIM = 13
# The tapered pod collider spans 41.1 to 48.6 mm. Keep the loaded lower
# width for release shaping and allow 2 mm above nominal for finite tilt.
POD_WIDTH = 0.001 * task.PARTS["pod"]["extents_mm"][0]
HELD_BAND = (0.039, POD_WIDTH + 0.002)


def clip_action_history(action):
    """Bound policy feedback without changing the raw command used for control and costs."""
    return torch.cat((action[..., :6].clamp(-1.0, 1.0), action[..., 6:7].clamp(-3.0, 3.0)), -1)


def process_observation(proc, success_count, required_steps):
    """Expose a stage (including absorbing failure) and only its remaining witnesses."""
    stage = proc["stage"]
    alive = ~proc["failed"].bool()
    lift, release, push, hold = ((stage == i) & alive for i in range(4))
    return torch.stack(
        (
            lift,
            release,
            push,
            hold,
            ~alive,
            proc["pod_z0"] * lift,
            (proc["grasp_count"] / task.GRASP_STEPS).clamp_max(1) * lift,
            proc["confirmed"] * lift,
            proc["release_count"] / task.RELEASE_STEPS * release,
            proc["close_q"] * push,
            proc["pushed"] * push,
            (success_count / required_steps).clamp_max(1) * hold,
            (success_count >= required_steps) & hold,
        ),
        -1,
    )


def critic_process(process, slide):
    """Interpolate the release and push observations over the six-step witness."""
    lift, release, push, hold, failed, z0, grasp, confirmed, free, ref, pushed, count, done = (
        process.unbind(-1)
    )
    # A standalone nonzero release fraction occurs for at most five ticks. Its
    # empirical z-score reached 65. Encode the same fraction on the two common
    # stages instead, including the slide reference that a completed release sets.
    return torch.stack(
        (
            lift, release - free, push + free, hold, failed, z0, grasp, confirmed,
            torch.zeros_like(free), ref + free * slide, pushed, count, done,
        ),
        -1,
    )


def housing_local(p, fixture_p, fixture_R):
    """Express a base-frame point in the housing, preserving float32 geometry under TF32."""
    return (fixture_R * (p - fixture_p).unsqueeze(-1)).sum(-2)


def _on_centreline(fixture_p, fixture_R, x, z):
    return fixture_p + fixture_R[..., 0] * x.unsqueeze(-1) + fixture_R[..., 2] * z


def drawer_grasp_pose(pod_p, fixture_R):
    yaw = fold_yaw(yaw_of(fixture_R) - math.pi / 2, math.pi) + math.pi / 2
    return pod_p + pod_p.new_tensor((0, 0, task.GRASP_Z)), top_down(yaw)


def drawer_goal(fixture_p, fixture_R, slide):
    """Pod root at the expert's release pose, 6 mm above the drawer floor."""
    return _on_centreline(
        fixture_p, fixture_R, slide + task.POD_PLACE_X, task.DRAWER_FLOOR + task.POD_HALF + 0.006
    )


def panel_target(fixture_p, fixture_R, slide, offset=0.0):
    """Position on the outside of the front panel at knob height, plus outward offset in m."""
    return _on_centreline(
        fixture_p, fixture_R, slide + task.PARTS["drawer"]["front_x"] + offset, task.PUSH_Z
    )


def pod_regions(local, slide):
    """Native strict footprint and inside test, with smooth derivatives at each boundary."""
    margins = torch.stack((0.08 - (local[..., 0] - slide).abs(), 0.08 - local[..., 1].abs()), -1)
    over = straight_through_gate(margins > 0, margins, 0.002).prod(-1)
    height = 0.06 - local[..., 2]
    return over, over * straight_through_gate(height > 0, height, 0.002)


def pod_grasp(pod_p, pod_R, pads, opening, grasp_radius=0.03):
    """Return the loaded grasp and the spatial alignment for closing the hand."""
    centres = pads[0]
    right, left = centres.reshape(-1, 2, 2, 3).mean(-2).unbind(1)
    span = left - right
    offset = pod_p - 0.5 * (left + right)
    lateral = (offset * normalize(span, dim=-1)).sum(-1).abs()
    start, end = pad_pinch_segment(pads)
    axis = end - start
    to_pod = pod_p - start
    along = ((to_pod * axis).sum(-1) / axis.square().sum(-1)).clamp(0, 1)
    distance = (to_pod - along[:, None] * axis).norm(dim=-1)

    pose = pod_p, pod_R
    boxes = part_boxes_on("drawer", "pod", pod_p)
    gaps = pad_gaps_at_pose(pads, pose, boxes)
    gap = gaps.reshape(-1, 2, 2).amin(-1).amax(-1)
    depth = pad_segment_overlap(start, end, pose, boxes)
    between = torch.stack(
        (0.5 * span.norm(dim=-1) - lateral, grasp_radius - distance, depth - 0.001), -1
    ).amin(-1)
    floor = torch.where(opening < 0.002, opening - 0.002, torch.inf)
    margins = torch.stack((between, 0.004 - gap, floor, HELD_BAND[1] - opening), -1)
    # Take the intersection before applying the straight-through sigmoid.
    margin = margins.amin(-1)
    return straight_through_gate(margin >= 0, margin, 0.002), between >= 0


def push_contact(tcp, fixture_p, fixture_R, slide, hand_boxes):
    """Touch the panel or knob with a moving finger collider, with the TCP on the outside."""
    front = housing_local(tcp, fixture_p, fixture_R)[..., 0] - slide - task.PARTS["drawer"]["front_x"]
    tray = fixture_p + fixture_R[..., 0] * slide.unsqueeze(-1), fixture_R
    # The last tray collider is its physical front panel. A TCP distance alone
    # accepts a withdrawn hand and an open hand straddling the protruding knob.
    panel = part_boxes_on("drawer", "drawer", tcp)
    knob = part_boxes_on("drawer", "knob", tcp)
    faces = tuple(torch.cat((p[-1:], k)) for p, k in zip(panel, knob, strict=True))
    gap = _minimum_piece_gap(hand_boxes, tray, faces)
    return straight_through_gate(front >= 0, front, 0.002) * straight_through_gate(
        gap <= 0.0001, 0.0001 - gap, 0.001
    )


def hand_clearance(hand_boxes, pod_p, pod_R, fixture_p, fixture_R, slide, *, margin=0.001):
    """Release margin in m for all moving finger colliders versus pod, housing, tray and knob.

    The fixture's boxes are exact. Mesh colliders use their compiled enclosing
    boxes. Native release additionally senses contacts on other robot links.
    """
    tray_p = fixture_p + fixture_R[..., 0] * slide.unsqueeze(-1)
    gaps = [
        _minimum_piece_gap(hand_boxes, pose, part_boxes_on("drawer", part, pod_p))
        for part, pose in (
            ("pod", (pod_p, pod_R)),
            ("housing", (fixture_p, fixture_R)),
            ("drawer", (tray_p, fixture_R)),
            ("knob", (tray_p, fixture_R)),
        )
    ]
    return torch.stack(gaps, -1).amin(-1) - margin


def stage_progress(stage, pod_z, pod_z0, pod_p, goal, slide):
    """Native dense progress within the current stage, before imagined stage credit."""
    lift = ((pod_z - pod_z0) / task.MIN_POD_LIFT).clamp(0, 1)
    place = (-10 * (pod_p - goal).norm(dim=-1)).exp()
    close = 1 - (10 * slide.abs()).tanh()
    return torch.where(stage == 0, lift, torch.where(stage == 1, place, close))
