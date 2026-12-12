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
}
