"""Color-sort expert snapshots for the three rounds, independent of pick order.

Use RESET_CATEGORIES["lowered_2"] before the last release. SI, iiwa_link_0,
wxyz. The collector owns snapshot timing and the live home reset.
"""

from clab.rl.reset_categories import Category

RESET_CATEGORIES = {
    "approach_0": Category("pick_0_approach", "approach", midpoint=True),
    "pre_grasp_0": Category("pick_0_descend", "pregrasp"),
    "over_tray_0": Category("place_0_hover", "grasped"),
    "after_first": Category("place_0_retreat", "approach"),
    "over_tray_1": Category("place_1_hover", "grasped"),
    "after_second": Category("place_1_retreat", "approach"),
    "over_tray_2": Category("place_2_hover", "grasped"),
    "lowered_2": Category("place_2_lower", "grasped"),
}
