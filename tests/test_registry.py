"""The task registry and every task's record and tracked assets (CPU; compiles nothing).

Checks clab.tasks (15 tasks in three tiers, load_task fills the tier) and, per task, the Task fields a user relies
on (instruction, horizon, callables), the parts manifest and that every file it names is tracked beside it.

    pytest tests/test_registry.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import clab.tasks
from clab.env.task import Task
from clab.tasks import TASKS, TIERS, load_task

TASK_ROOT = Path(clab.tasks.__file__).parent


def test_suite_shape():
    assert len(TASKS) == 15 and len(set(TASKS)) == 15
    assert {tier: len(names) for tier, names in TIERS.items()} == {"easy": 5, "medium": 5, "hard": 5}
    assert TASKS == tuple(name for names in TIERS.values() for name in names)


def test_unknown_task():
    with pytest.raises(ValueError, match="Unknown KUKA task"):
        load_task("no_such_task")


@pytest.mark.parametrize("name", TASKS)
def test_task_record(name, reference):
    task = load_task(name)
    assert isinstance(task, Task) and task.name == name
    assert task.tier == next(tier for tier, names in TIERS.items() if name in names)
    assert task.instruction == reference["instructions"][name]  # the training data's string, verbatim
    assert 10.0 <= task.horizon_s <= 80.0
    assert all(callable(f) for f in (task.entities, task.randomize, task.success, task.expert))
    assert set(task.objects) <= set(task.entities())


@pytest.mark.parametrize("name", TASKS)
def test_task_assets(name):
    assets = TASK_ROOT / name / "assets"
    parts = json.loads((assets / "parts.json").read_text())
    assert parts, name
    for part, record in parts.items():
        assert {"rgba", "colliders", "mass", "com", "inertia"} <= set(record), (name, part)
        assert record["mass"] > 0 and len(record["rgba"]) == 4
        if "file" in record:
            assert (assets / record["file"]).is_file(), (name, part, record["file"])
