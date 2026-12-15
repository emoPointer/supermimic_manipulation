"""Four-round ShapeSorter expert snapshots, independent of block order.

Use RESET_CATEGORIES["inserted_3"] before the last release. The collector
owns snapshot timing and the live home reset. SI units, iiwa_link_0, wxyz.
"""

from clab.rl.reset_categories import Category

RESET_CATEGORIES = {
    "approach_0": Category("pick_0_approach", "approach", midpoint=True),
    "pre_grasp_0": Category("pick_0_descend", "pregrasp"),
    "carry_0": Category("carry_0", "grasped"),
    "after_first": Category("retreat_0", "approach"),
    "carry_1": Category("carry_1", "grasped"),
    "after_second": Category("retreat_1", "approach"),
    "after_third": Category("retreat_2", "approach"),
    "carry_3": Category("carry_3", "grasped"),
    "inserted_3": Category("insert_3", "grasped"),
    # Preserve all nine original indices. Each carry ends above the matching
    # hole, before the expert starts its precision insertion servo.
    "carry_2": Category("carry_2", "grasped"),
    # One imagination horizon into the alignment and insertion servo.
    **{f"lowering_{k}": Category(f"carry_{k}", "lowering", after_steps=16) for k in range(4)},
    # All close phases share a name. Count from the preceding descent to
    # catch a bilateral pinch with the first lift still in view.
    **{f"grasped_{k}": Category(f"pick_{k}_descend", "on_table", after_steps=16) for k in range(4)},
    **{f"pre_grasp_{k}": Category(f"pick_{k}_descend", "pregrasp") for k in range(1, 4)},
    # The last carry alone can span six horizons. Give each seed both
    # the vertical-to-horizontal turn and a point in the long translation.
    **{f"lifted_{k}": Category(f"pick_{k}_lift", "airborne") for k in range(4)},
    **{f"mid_carry_{k}": Category(f"carry_{k}", "airborne", midpoint=True) for k in range(4)},
}
