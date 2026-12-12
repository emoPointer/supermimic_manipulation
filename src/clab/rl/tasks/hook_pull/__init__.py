"""Hook-pull curriculum from expert phase ends in iiwa_link_0 (SI, wxyz).

Use RESET_CATEGORIES["engaged"] with the shared reset validator.
"""

from clab.rl.reset_categories import Category

RESET_CATEGORIES = {
    "approach": Category("pick_approach", "approach", alternate_midpoint="pick_descend"),
    "pre_grasp": Category("pick_descend", "pregrasp"),
    "grasped_on_table": Category("close", "grasped"),
    "at_entry": Category("lower", "grasped"),
    "inserted": Category("insert", "grasped"),
    "engaged": Category("engage", "grasped"),
    "pulled": Category("pull", "grasped"),
}
