"""Bind square replay and measurements and specify its expert bank categories.

`RESET_CATEGORIES["over_peg"]` captures the end of place_hover. Validate its
restored pose with `reset_region_ok(env, category, drift_limit)` during the
shared 0.5 s hold. Positions are in iiwa_link_0, metres, quaternions wxyz.
"""

from mjlab.utils.lab_api.math import quat_apply_inverse

from clab.cell.workspace import TABLE_Z
from clab.rl.capture import PlantCapture, collider_names, context_layout
from clab.rl.reset_categories import Category
from clab.rl.task_binding import TaskBinding
from clab.rl.tasks.square.mdp import SquareMDP
from clab.rl.tasks.square.measurements import SquareMeasurements
from clab.tasks.square.geometry import (
    NUT_HALF_HEIGHT,
    NUT_SEATED_OFFSET,
    PEG_HALF_HEIGHT,
    threaded_geometry,
)
from clab.tasks.square.task import CRITERIA, SEAT_DROP


class SquareCapture(PlantCapture):
    """Read the nut free joint, peg frame, native streak and collider friction."""

    fixture_name = "peg"
    moving_body = "nut/nut"
    task_geoms = collider_names("square", (("nut", "nut"), ("peg", "peg")))
    context_widths = context_layout(task_geoms)


TASK_BINDING = TaskBinding(
    SquareMDP, SquareCapture.context_widths, SquareCapture, SquareMeasurements
)

CONTACT_CAPACITY = (64, 224)

RESET_CATEGORIES = {
    "approach": Category("pick_approach", "approach", alternate_midpoint="pick_descend"),
    "pre_grasp": Category("pick_descend", "pregrasp"),
    "grasped_on_table": Category("close", "grasped"),
    "grasped_in_air": Category("pick_lift", "grasped"),
    "over_peg": Category("place_hover", "grasped"),
    "threaded": Category("place_lower", "grasped"),
}

VALIDATION_NOTES = {
    "approach": "Open hand approaching a stationary object without robot contact.",
    "pre_grasp": "Open goal, handle centre between the jaws, nut stationary at table height.",
    "grasped_on_table": "Both pad sides touch the nut, straddling the handle at table height.",
    "grasped_in_air": "Both pad sides retain the handle off the table throughout the hold.",
    "over_peg": "Both pad sides retain the handle with the nut above and centred on the peg.",
    "threaded": "Both pad sides retain the handle with the nut threaded on the peg near the seat.",
}


def reset_region_ok(env, category, drift_limit):
    """Spatial part of the shared zero-delta hold; the validator checks contact, drift and stops."""
    nut = env.scene["nut"].data
    if category.phase in ("place_hover", "place_lower"):
        peg = env.scene["peg"].data
        relative = quat_apply_inverse(
            peg.root_link_quat_w, nut.root_link_pos_w - peg.root_link_pos_w
        )
        if category.phase == "place_lower":
            threaded = threaded_geometry(
                nut.root_link_pos_w,
                nut.root_link_quat_w,
                peg.root_link_pos_w,
                peg.root_link_quat_w,
                axial_tolerance=CRITERIA.max_penetration,
            )
            near_seat = (relative[:, 2] - (NUT_SEATED_OFFSET + SEAT_DROP)).abs() <= drift_limit
            return threaded & near_seat
        # The expert ends hover within 5 mm of its target; permit the shared hold drift.
        centred = relative[:, :2].norm(dim=-1) <= 0.005 + drift_limit
        return centred & (relative[:, 2] >= PEG_HALF_HEIGHT + NUT_HALF_HEIGHT - drift_limit)
    clearance = nut.root_link_pos_w[:, 2] - (TABLE_Z + NUT_HALF_HEIGHT)
    if category.phase == "pick_lift":
        return clearance > drift_limit
    return clearance.abs() <= drift_limit
