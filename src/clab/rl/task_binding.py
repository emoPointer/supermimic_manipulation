"""Describe a KUKA task's native measurements and imagined dynamics.

The training environment selects a binding from TASK_BINDINGS by task name.
For example, binding.capture reads replay state in iiwa_link_0 (SI, wxyz).
"""

from typing import NamedTuple


class TaskBinding(NamedTuple):
    mdp: type
    context_fields: tuple[tuple[str, int], ...]
    capture: type
    measurements: type
