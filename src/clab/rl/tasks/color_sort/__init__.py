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
    # Keep T1–T8 stable for evaluation on the original bank.
    "pre_grasp_1": Category("pick_1_descend", "pregrasp"),
    "pre_grasp_2": Category("pick_2_descend", "pregrasp"),
    # All three close phases have the same name. Anchor to the preceding
    # descent, after both pads engage and within 16 steps of the lift.
    **{
        f"grasped_{k}": Category(f"pick_{k}_descend", "grasped", after_steps=16)
        for k in range(3)
    },
    # Even seeds start at lift completion, odd seeds halfway through carry.
    **{
        f"lifted_{k}": Category(
            f"pick_{k}_lift", "grasped", alternate_midpoint=f"place_{k}_carry"
        )
        for k in range(3)
    },
    "lowered_0": Category("place_0_lower", "grasped"),
    "lowered_1": Category("place_1_lower", "grasped"),
    # Keep T1–T18 stable. ColorSortCaptures selects an open descent above
    # the next cube with pre-grasp in the same 16-step rollout.
    "approach_1": Category("pick_1_descend", "approach"),
    "approach_2": Category("pick_2_descend", "approach"),
}
