"""Map KUKA reset-bank categories to measured expert states.

Use categories_for("knob_turn") for the ordered categories and create the
hinge_midpoint_trigger immediately after a seeded reset. Angles are radians;
world axes are iiwa_link_0 and positive door opening is the native hinge sign.
"""

import math
from dataclasses import dataclass

from clab.tasks.door_open.task import door_angle
from clab.tasks.knob_turn.task import error as knob_error

DOOR_MID_ANGLE = math.radians(20)


@dataclass(frozen=True)
class Category:
    """End phase, midpoint, or last completed phase in a tuple for variable-length experts.

    alternate_midpoint selects halfway through a phase for odd seeds.
    after_steps delays a snapshot by that many completed policy steps.
    """

    phase: str | tuple[str, ...]
    condition: str
    alternate_midpoint: str | None = None
    hinge_midpoint: bool = False
    midpoint: bool = False
    after_steps: int = 0


def categories_for(task_name: str) -> dict[str, Category]:
    """Bank names in training order. Category zero comes from a live reset."""
    if task_name == "shape_sorter":
        from clab.rl.tasks.shape_sorter import RESET_CATEGORIES

        return RESET_CATEGORIES
    if task_name == "color_sort":
        from clab.rl.tasks.color_sort import RESET_CATEGORIES

        return RESET_CATEGORIES
    if task_name == "cup_stack":
        from clab.rl.tasks.cup_stack import RESET_CATEGORIES

        return RESET_CATEGORIES
    if task_name == "hook_pull":
        from clab.rl.tasks.hook_pull import RESET_CATEGORIES

        return RESET_CATEGORIES
    if task_name == "sweep":
        from clab.rl.tasks.sweep.binding import RESET_CATEGORIES

        return RESET_CATEGORIES
    if task_name == "tee_place":
        from clab.rl.tasks.tee_place.binding import RESET_CATEGORIES

        return RESET_CATEGORIES
    if task_name == "gear_mesh":
        from clab.rl.tasks.gear_mesh.binding import RESET_CATEGORIES

        return RESET_CATEGORIES
    if task_name == "square":
        from clab.rl.tasks.square.binding import RESET_CATEGORIES

        return RESET_CATEGORIES
    if task_name == "mug_hang":
        from clab.rl.tasks.mug_hang.binding import RESET_CATEGORIES

        return RESET_CATEGORIES
    if task_name == "drawer":
        from clab.rl.tasks.drawer.binding import RESET_CATEGORIES

        return RESET_CATEGORIES
    pre = {
        "approach": Category("pick_approach", "approach", alternate_midpoint="pick_descend"),
        "pre_grasp": Category("pick_descend", "pregrasp"),
    }
    if task_name in ("box_in_bin", "banana", "shelf_place"):
        over = {"box_in_bin": "over_bin", "banana": "over_plate", "shelf_place": "over_shelf"}
        carry = "place_carry" if task_name == "shelf_place" else None
        return pre | {
            "grasped_on_table": Category("close", "grasped"),
            "grasped_in_air": Category("pick_lift", "grasped", alternate_midpoint=carry),
            over[task_name]: Category("place_hover", "grasped"),
        }
    grasped = {"grasped": Category("close", "grasped")}
    if task_name == "knob_turn":
        return (
            pre
            | grasped
            | {
                "mid_turn": Category("turn", "grasped", hinge_midpoint=True),
                "at_goal": Category("turn", "grasped"),
            }
        )
    if task_name == "door_open":
        return (
            pre
            | grasped
            | {
                "partly_open": Category("swing", "grasped", hinge_midpoint=True),
                "swung_open": Category("swing", "grasped"),
            }
        )
    raise ValueError(f"No reset categories defined for task {task_name!r}")


def hinge_midpoint_trigger(env, task_name: str):
    """Return a first-crossing predicate for an articulated task's measured joint."""
    if task_name == "knob_turn":
        joint = env.scene["knob"].data
        initial = env.extras["knob_start_q"]
        required = knob_error(env)

        def halfway():
            # qpos is unwrapped through ±pi. Negative and positive turns stay distinct.
            delta = joint.joint_pos[:, 0] - initial
            return delta * required.sign() >= 0.5 * required.abs()

        return halfway
    if task_name == "door_open":
        return lambda: door_angle(env) >= DOOR_MID_ANGLE
    if task_name == "drawer":
        from clab.rl.tasks.drawer.binding import midpoint_trigger

        return midpoint_trigger(env)
    return None
