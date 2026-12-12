"""Task bindings for the state-based KUKA training environment and world model.

`TASK_BINDINGS[task_name]` groups native measurements, replay fields and
imagined equations for each supported task. Poses are in iiwa_link_0, SI, wxyz.
"""

from clab.rl.task_binding import TaskBinding
from clab.rl.tasks.banana.capture import BANANA_CONTEXT_FIELDS, BananaCapture
from clab.rl.tasks.banana.mdp import BananaMDP
from clab.rl.tasks.banana.native import BananaMeasurements
from clab.rl.tasks.box_in_bin.capture import BOX_CONTEXT_FIELDS, BoxCapture
from clab.rl.tasks.box_in_bin.mdp import BoxInBinMDP
from clab.rl.tasks.box_in_bin.native import BoxMeasurements
from clab.rl.tasks.color_sort.binding import TASK_BINDING as COLOR_SORT
from clab.rl.tasks.cup_stack.binding import TASK_BINDING as CUP_STACK
from clab.rl.tasks.door_open.capture import DOOR_CONTEXT_FIELDS, DoorOpenCapture
from clab.rl.tasks.door_open.mdp import DoorOpenMDP
from clab.rl.tasks.door_open.native import DoorOpenMeasurements
from clab.rl.tasks.drawer import TASK_BINDING as DRAWER
from clab.rl.tasks.gear_mesh.binding import TASK_BINDING as GEAR_MESH
from clab.rl.tasks.hook_pull.binding import TASK_BINDING as HOOK_PULL
from clab.rl.tasks.knob_turn.capture import KNOB_CONTEXT_FIELDS, KnobTurnCapture
from clab.rl.tasks.knob_turn.mdp import KnobTurnMDP
from clab.rl.tasks.knob_turn.native import KnobTurnMeasurements
from clab.rl.tasks.mug_hang.binding import TASK_BINDING as MUG_HANG
from clab.rl.tasks.shape_sorter.binding import TASK_BINDING as SHAPE_SORTER
from clab.rl.tasks.shelf_place.capture import SHELF_CONTEXT_FIELDS, ShelfPlaceCapture
from clab.rl.tasks.shelf_place.mdp import ShelfPlaceMDP
from clab.rl.tasks.shelf_place.native import ShelfPlaceMeasurements
from clab.rl.tasks.square.binding import TASK_BINDING as SQUARE
from clab.rl.tasks.sweep.binding import TASK_BINDING as SWEEP
from clab.rl.tasks.tee_place.binding import TASK_BINDING as TEE_PLACE

TASK_BINDINGS = {
    "cup_stack": CUP_STACK,
    "box_in_bin": TaskBinding(BoxInBinMDP, BOX_CONTEXT_FIELDS, BoxCapture, BoxMeasurements),
    "banana": TaskBinding(BananaMDP, BANANA_CONTEXT_FIELDS, BananaCapture, BananaMeasurements),
    "shelf_place": TaskBinding(
        ShelfPlaceMDP, SHELF_CONTEXT_FIELDS, ShelfPlaceCapture, ShelfPlaceMeasurements
    ),
    "knob_turn": TaskBinding(KnobTurnMDP, KNOB_CONTEXT_FIELDS, KnobTurnCapture, KnobTurnMeasurements),
    "door_open": TaskBinding(DoorOpenMDP, DOOR_CONTEXT_FIELDS, DoorOpenCapture, DoorOpenMeasurements),
    "square": SQUARE,
    "sweep": SWEEP,
    "mug_hang": MUG_HANG,
    "drawer": DRAWER,
    "color_sort": COLOR_SORT,
    "shape_sorter": SHAPE_SORTER,
    "hook_pull": HOOK_PULL,
    "tee_place": TEE_PLACE,
    "gear_mesh": GEAR_MESH,
}
