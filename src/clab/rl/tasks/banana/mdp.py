"""Imagination for a curved banana transported onto CLab's finite scan-derived plate.

Use `BananaMDP(gripper, context_fields).candidate_margins(state, context)`.
Geometry uses iiwa_link_0, metres, radians and wxyz quaternions. The live
plate sensor additionally observes contacts during the last 50 substeps.
"""

from clab.rl.free_object_mdp import FreeObjectMDP
from clab.rl.task_geometry import quat_matrix
from clab.rl.tasks.banana.geometry import (
    banana_contact_margins,
    banana_goal,
    banana_grasp_pose,
    banana_success_margins,
    banana_surface_gap,
)
from clab.tasks.banana import task as banana


class BananaMDP(FreeObjectMDP):
    task = "banana"
    contacts = staticmethod(banana_contact_margins)
    strict_margins = ("xy", "above", "below", "released")
    gate_widths = {"xy": 0.01, "linear_slow": 0.01, "angular_slow": 0.1}
    # Eight seeded expert snapshots per grasped phase span 44.49 to 45.38 mm.
    held_band = (0.039, 0.051)

    def __init__(self, gripper, context_fields, *, max_steps=640, **settings):
        super().__init__(gripper, context_fields, max_steps=max_steps, **settings)

    @staticmethod
    def _native_margins(pose, velocity):
        obj, _, fixture, _ = pose
        return banana_success_margins(obj, fixture, velocity[:, :3], velocity[:, 3:])

    @staticmethod
    def _grasp_target(pose):
        return banana_grasp_pose(*pose[:2])

    @staticmethod
    def _goal(pose):
        return banana_goal(pose[1], pose[2])

    def _between(self, jaws, pose):
        obj, quat = pose[:2]
        material = obj + quat_matrix(quat) @ obj.new_tensor(banana.GRASP_POINT)
        mid = jaws.mean(dim=1)
        span = jaws[:, 1] - jaws[:, 0]
        width = span.norm(dim=-1)
        along = (((material - mid) * span).sum(-1) / width.clamp_min(1e-9)).abs()
        # The scanned middle section must also line up with the finite pad faces.
        nearby = self._gate(0.02 - (material - mid).norm(dim=-1), 0.002)
        return self._gate(0.5 * width - along, 0.002) * nearby

    @staticmethod
    def _landing(pose, goal):
        obj, _, fixture, _ = pose
        centred = (obj[:, :2] - goal[:, :2]).norm(dim=-1) < banana.XY_TOLERANCE
        dz = obj[:, 2] - fixture[:, 2]
        height = (dz > banana.HEIGHT_RANGE[0]) & (dz < banana.HEIGHT_RANGE[1])
        # The expert requests a 5 mm minimum clearance at a 3 mm servo tolerance.
        low = banana_surface_gap(*pose) <= banana.PLACE_GAP + 0.003
        return (centred & height & low).to(obj.dtype)
