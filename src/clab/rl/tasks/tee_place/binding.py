"""Bind the T block and visual outline to training and expert bank collection.

Use reset_region_ok(env, RESET_CATEGORIES["lowered"], drift_limit) during
the shared hold. Positions are metres in iiwa_link_0, rotations wxyz.
"""

from clab.cell.workspace import TABLE_Z
from clab.expert import RAISE
from clab.rl.capture import PlantCapture, collider_names, context_layout
from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.reset_categories import Category
from clab.rl.task_binding import TaskBinding
from clab.rl.tasks.tee_place.mdp import TeePlaceMDP
from clab.tasks.tee_place import task


class TeePlaceCapture(PlantCapture):
    fixture_name = "target"
    moving_body = "tee/tee"
    # The mocap outline has a pose but its colliders are removed by the task.
    task_geoms = collider_names("tee_place", (("tee", "tee"),))
    context_widths = context_layout(task_geoms)


class TeePlaceMeasurements(FreeObjectMeasurements):
    mdp = TeePlaceMDP
    entities = ("tee", "target")
    grasp_contact = ("tee", "subtree", "tee")
    open_width = TeePlaceMDP.held_band[1]


TASK_BINDING = TaskBinding(
    TeePlaceMDP, TeePlaceCapture.context_widths, TeePlaceCapture, TeePlaceMeasurements
)
CONTACT_CAPACITY = (64, 224)

RESET_CATEGORIES = {
    "approach": Category("pick_approach", "approach", alternate_midpoint="pick_descend"),
    "pre_grasp": Category("pick_descend", "pregrasp"),
    "grasped_on_table": Category("close", "grasped"),
    "grasped_in_air": Category("pick_lift", "grasped"),
    "over_target": Category("place_hover", "grasped"),
    "lowered": Category("place_lower", "grasped"),
}


def reset_region_ok(env, category, drift_limit):
    """The shared hold checks jaw position, contact, drift, penetration and stops."""
    height = env.scene["tee"].data.root_link_pos_w[:, 2] - TABLE_Z
    xy, yaw, flat = task.pose_error(env)
    if category.phase in ("place_hover", "place_lower"):
        aligned = flat & (xy <= task.POSITION_TOL) & (yaw <= task.YAW_TOL)
        if category.phase == "place_lower":
            return aligned & ((height - task.PLACE_DROP).abs() <= drift_limit)
        # Expert variation adds [0, RAISE] to the 50 mm hover before the 5 mm servo tolerance.
        offset = height - task.PLACE_DROP - 0.05
        tolerance = 0.005 + drift_limit
        return aligned & (offset >= -tolerance) & (offset <= RAISE + tolerance)
    if category.phase == "pick_lift":
        return flat & (height > drift_limit)
    return flat & (height.abs() <= drift_limit)
