"""Task bindings for the state-based KUKA training environment and world model.

TASK_BINDINGS["box_in_bin"] groups native measurements, replay fields and
imagined equations for the same task. Poses are in iiwa_link_0, SI, wxyz.
"""

from typing import NamedTuple

from clab.rl.tasks.box_in_bin.capture import BOX_CONTEXT_FIELDS, BoxCapture
from clab.rl.tasks.box_in_bin.mdp import BoxInBinMDP
from clab.rl.tasks.box_in_bin.native import BoxMeasurements


class TaskBinding(NamedTuple):
    mdp: type
    context_fields: tuple[tuple[str, int], ...]
    capture: type
    measurements: type


TASK_BINDINGS = {
    "box_in_bin": TaskBinding(BoxInBinMDP, BOX_CONTEXT_FIELDS, BoxCapture, BoxMeasurements),
}
