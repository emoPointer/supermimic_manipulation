"""Expert boundaries for cup stacking, in iiwa_link_0 (SI, wxyz).

Use categories_for("cup_stack") to collect these starts. The two picks
share the names "close" and "open". Anchor them to cup-specific phases.
"""

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from clab.control.actions import arm_term
from clab.env.task import at_rest, robot_touches
from clab.rl.reset_categories import Category
from clab.tasks.cup_stack import task

RESET_CATEGORIES = {
    "approach_middle": Category(
        "pick_middle_approach", "approach", alternate_midpoint="pick_middle_descend"
    ),
    "pre_grasp_middle": Category("pick_middle_descend", "pregrasp"),
    "over_large": Category("place_middle_hover", "grasped"),
    "middle_nested": Category("place_middle_retreat", "released"),
    "pre_grasp_small": Category("pick_small_descend", "pregrasp"),
    "over_middle": Category("place_small_hover", "grasped"),
    "release_small": Category("place_small_lower", "grasped"),
    # A late landing can still miss the seat at step 15 (seeds 9 and 12).
    "small_released": Category("place_small_lower", "released", after_steps=16),
    # Keep the original eight indices. Fourteen close commands give both
    # pads time to engage and leave the start of lift within 16 steps.
    "grasped_middle": Category("pick_middle_descend", "grasped", after_steps=14),
    "grasped_small": Category("pick_small_descend", "grasped", after_steps=14),
    # Each descent takes longer than one imagination horizon.
    "lowering_small": Category("place_small_lower", "grasped", midpoint=True),
    "lowering_middle": Category("place_middle_lower", "grasped", midpoint=True),
    "release_middle": Category("place_middle_lower", "grasped"),
    # Split each airborne start across lift completion and mid-carry.
    "lifted_middle": Category(
        "pick_middle_lift", "grasped", alternate_midpoint="place_middle_carry"
    ),
    "lifted_small": Category(
        "pick_small_lift", "grasped", alternate_midpoint="place_small_carry"
    ),
    "approach_small": Category(
        "pick_small_approach", "approach", alternate_midpoint="pick_small_descend"
    ),
}


def hold_ok(env, obj, category, contacts, start, limit):
    """Check all three cups at each sample of the zero-relative hold."""
    ok = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    held = category.condition == "grasped"
    for name, initial in start.items():
        data = env.scene[name].data
        ok &= (data.root_link_pos_w - initial).norm(dim=-1) < limit
        if name != obj or not held:
            ok &= ~robot_touches(env, name)
    if obj == "small" or category.condition == "released":
        ok &= task._nested(env, "middle", "large")
        ok &= at_rest(env.scene["middle"].data)
    if obj == "small" and category.condition == "released":
        ok &= task._nested(env, "small", "middle")
    if not held:
        ok &= arm_term(env)._gripper_goal[:, 0] == 0
    if category.condition in ("approach", "released"):
        return ok
    cup = env.scene[obj].data
    centre = env.sim.data.geom_xpos[:, contacts.pad_ids].mean(1)
    local = quat_apply_inverse(cup.root_link_quat_w, centre - cup.root_link_pos_w)
    ok &= local[:, :2].norm(dim=-1) < limit
    if held:
        ok &= (contacts.touches == 3) & robot_touches(env, obj)
    return ok
