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
    # Even seeds end insertion before opening, odd seeds sample mid-descent.
    # Round 3 already has the end, so bridge it from carry at one horizon.
    **{
        f"lowering_{k}": Category(f"insert_{k}", "lowering", alternate_midpoint=f"insert_{k}")
        for k in range(3)
    },
    "lowering_3": Category("carry_3", "lowering", after_steps=16),
    # All close phases share a name. Count from the preceding descent to
    # catch a bilateral pinch with the first lift still in view. Odd seeds
    # sample the open descent, or mid-carry where pre_grasp_0 already exists.
    **{
        f"pickup_{k}": Category(
            f"pick_{k}_descend",
            "pickup",
            after_steps=16,
            alternate_midpoint=f"pick_{k}_descend" if k else "carry_0",
        )
        for k in range(4)
    },
}
