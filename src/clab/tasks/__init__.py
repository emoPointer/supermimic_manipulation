"""The task registry: the 15 tasks by difficulty tier, loaded by name.

Owns the tier table (`TIERS`), the suite order (`TASKS`), `load_task` (a task's `Task` record with its tier filled
in). Each task lives in `clab.tasks.<name>`: `task.py` exports `TASK` and `assets/` holds the committed
part definitions and meshes. Tasks never import each other.

    from clab.tasks import TASKS, TIERS, load_task
    task = load_task("square")          # clab.env.task.Task
"""

from dataclasses import replace
from importlib import import_module

TIERS = {
    "easy": ("box_in_bin", "banana", "shelf_place", "knob_turn", "door_open"),
    "medium": ("square", "mug_hang", "color_sort", "cup_stack", "tee_place"),
    "hard": ("drawer", "shape_sorter", "gear_mesh", "sweep", "hook_pull"),
}
TASKS = tuple(name for names in TIERS.values() for name in names)


def load_task(name: str):
    """The task's `Task` record, its `tier` set from TIERS."""
    if name not in TASKS:
        raise ValueError(f"Unknown KUKA task {name!r}; choose one of {TASKS}")
    tier = next(tier for tier, names in TIERS.items() if name in names)
    return replace(import_module(f"clab.tasks.{name}.task").TASK, tier=tier)
