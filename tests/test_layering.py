"""The KUKA port layering rule, enforced by an AST walk over every import in src/clab.

A module may import a clab module of a lower level, or one of its own package on its own level; never upward and
never sideways into another package of its level. Task packages never import each other. Function-level (lazy)
imports count like top-level ones. tools/ is not checked: lab tooling may import anything.

    pytest tests/test_layering.py
"""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
LEVELS = {  # longest matching prefix wins
    "clab": 0,
    "clab.camera": 0, "clab.contracts": 0, "clab.cuda_graphs": 0,
    "clab.logging": 0, "clab.tensors": 0,
    "clab.control": 1, "clab.simulation": 1,
    "clab.cell": 2,
    "clab.env": 3, "clab.eval": 3,
    "clab.expert": 4,
    "clab.tasks": 5,
    "clab.env.make": 6,
    "clab.rl": 7,
    "clab.algorithms": 8,
    "clab.cli": 9,
    "clab.__main__": 10,  # python -m clab dispatches through clab.cli
}


def level(module: str) -> int:
    matches = (p for p in LEVELS if module == p or (p != "clab" and module.startswith(p + ".")))
    return LEVELS[max(matches, key=len)]


def package(module: str) -> str:
    """The unit a same-level import must stay inside: clab.<package>, or one task for clab.tasks.<name>."""
    parts = module.split(".")
    return ".".join(parts[:3] if parts[1:2] == ["tasks"] else parts[:2])


def modules() -> dict[str, Path]:
    found = {}
    for path in sorted((SRC / "clab").rglob("*.py")):
        name = ".".join(path.relative_to(SRC).with_suffix("").parts)
        found[name.removesuffix(".__init__")] = path
    return found


def imported(path: Path, known: set[str]) -> set[str]:
    """The clab modules a file imports, anywhere in it (`from clab.x import name` counts as x, or x.name if a module)."""
    parent = ".".join(path.relative_to(SRC).parent.parts)
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), parent)
            names |= {base} | {f"{base}.{alias.name}" for alias in node.names}
    return {name for name in names if name in known}


def test_every_module_has_a_level():
    for name in modules():
        level(name)


def test_imports_follow_the_layers():
    known = modules()
    violations = []
    for name, path in known.items():
        for target in sorted(imported(path, set(known)) - {name}):
            if target == "clab":
                continue
            lower = level(target) < level(name)
            same_package = level(target) == level(name) and package(target) == package(name)
            if not (lower or same_package):
                violations.append(f"{name} (level {level(name)}) imports {target} (level {level(target)})")
    assert not violations, "\n".join(violations)


def test_tasks_do_not_import_each_other():
    known = modules()
    for name, path in known.items():
        if not name.startswith("clab.tasks.") or name.count(".") < 3:
            continue
        others = {t for t in imported(path, set(known)) if t.startswith("clab.tasks.") and package(t) != package(name)}
        assert not others, f"{name} imports {sorted(others)}"


def test_rl_tasks_do_not_import_each_other():
    known = modules()
    for name, path in known.items():
        if name.startswith("clab.rl.tasks.") and len(name.split(".")) >= 4:
            task = name.split(".")[3]
            for target in imported(path, set(known)):
                if target.startswith("clab.rl.tasks."):
                    assert target.split(".")[3] == task, f"{name} imports {target}"
