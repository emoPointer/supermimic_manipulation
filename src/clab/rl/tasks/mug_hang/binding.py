"""Bind mug-hang replay, observations, rewards and end-of-phase bank snapshots.

Use `TASK_BINDING.capture` to record the plant and `RESET_CATEGORIES` to
select expert snapshots. Poses use iiwa_link_0, metres, radians and wxyz.
The shared collector owns the ten-step restore hold and bank persistence.
"""

from clab.rl.capture import PlantCapture, collider_names, context_layout
from clab.rl.reset_categories import Category
from clab.rl.task_binding import TaskBinding
from clab.rl.tasks.mug_hang.geometry import mug_landed
from clab.rl.tasks.mug_hang.mdp import MugHangMDP
from clab.rl.tasks.mug_hang.measurements import MugHangMeasurements
from clab.tasks.mug_hang.task import TASK


class MugHangCapture(PlantCapture):
    fixture_name = "tree"
    moving_body = "mug/mug"
    task_geoms = collider_names("mug_hang", (("mug", "mug"), ("tree", "tree"), ("tree", "branch")))
    context_widths = context_layout(task_geoms)


TASK_BINDING = TaskBinding(
    MugHangMDP, MugHangCapture.context_widths, MugHangCapture, MugHangMeasurements
)

# The native startup pose overlays the mug's 32 hulls with the tree. MuJoCo
# reports 269 contacts, 821 constraint rows and 77 matches for a single sensor.
CONTACT_CAPACITY = (TASK.nconmax, TASK.njmax)
CONTACT_SENSOR_MAXMATCH = TASK.nconmax

# The collector snapshots on EXIT from the named phase. Category zero samples
# the live native layout. The handle_threaded category enters seat with the handle threaded and the hand closed.
RESET_CATEGORIES = {
    "approach": Category("pick_approach", "approach", alternate_midpoint="pick_descend"),
    "pre_grasp": Category("pick_descend", "pregrasp"),
    "grasped_on_table": Category("close", "grasped"),
    "grasped_in_air": Category("pick_lift", "grasped"),
    "handle_threaded": Category("thread", "grasped"),
}

VALIDATION_NOTES = (
    "Use the mug-local expert GRASP point opposite the handle for the between-pads test. "
    "Use the shared open-hand hold for approach and pre_grasp and the bilateral pad contacts and "
    "no-drop hold for all grasped categories. For handle_threaded also require the native "
    "tree-frame root envelope and finite-branch engagement throughout the hold."
)


def handle_threaded(env):
    """Check the handle_threaded condition on each measured step of the restore hold."""
    mug, tree = (env.scene[name].data for name in MugHangMeasurements.entities)
    return mug_landed(
        mug.root_link_pos_w, mug.root_link_quat_w, tree.root_link_pos_w, tree.root_link_quat_w
    )
