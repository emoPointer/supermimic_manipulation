"""Capture four free joints and the fixed sorter for world-model replay.

Use ShapeSorterCapture(env, hold).state() after sensing. The simulator owns
contact and dynamics. SI, iiwa_link_0, wxyz converted to rotation columns.
"""

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.rl.capture import PlantCapture, collider_names, context_layout
from clab.rl.kuka_mdp import (
    _ANALYTIC_FIELDS,
    _BOOKKEEPING,
    PREDICTED_FIELDS,
    Fields,
    matrix_to_six,
)
from clab.tasks.shape_sorter.task import SHAPES, TASK

# Circle uses the shared moving-body slots. The base is the only fixture.
EXTRA = SHAPES[1:]
BLOCKS = ("object", *EXTRA)
PREDICTED = PREDICTED_FIELDS + tuple(
    (f"{name}_{field}", width)
    for name in EXTRA
    for field, width in (("position", 3), ("rotation", 6), ("velocity", 6))
)


class ShapeSorterCapture(PlantCapture):
    layout = Fields(PREDICTED + _ANALYTIC_FIELDS + _BOOKKEEPING)
    fixture_name = "base"
    moving_body = "circle/circle"
    task_geoms = collider_names(TASK.name, ((name, name) for name in TASK.objects))
    context_widths = context_layout(task_geoms) + tuple(
        (f"{name}_{field}", width)
        for name in EXTRA
        for field, width in (("mass", 1), ("inertia", 3), ("ipos", 3))
    )

    def __init__(self, env, success):
        super().__init__(env, success)
        model = env.sim.mj_model
        self.blocks = {}
        for name in EXTRA:
            body = model.body(f"{name}/{name}").id
            joint = model.body_jntadr[body]
            self.blocks[name] = body, int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])

    def _object_fields(self, q, v):
        fields = super()._object_fields(q, v)
        for name, (_, i, j) in self.blocks.items():
            rotation = matrix_from_quat(q[:, i + 3 : i + 7])
            angular = (rotation @ v[:, j + 3 : j + 6, None]).squeeze(-1)
            fields[f"{name}_position"] = q[:, i : i + 3]
            fields[f"{name}_rotation"] = matrix_to_six(rotation)
            fields[f"{name}_velocity"] = torch.cat((v[:, j : j + 3], angular), -1)
        return fields

    def _joint_context(self, physical):
        fields = {}
        for name, (body, _, _) in self.blocks.items():
            fields[f"{name}_mass"] = physical.body_mass[:, body, None]
            fields[f"{name}_inertia"] = physical.body_inertia[:, body]
            fields[f"{name}_ipos"] = physical.body_ipos[:, body]
        return fields
