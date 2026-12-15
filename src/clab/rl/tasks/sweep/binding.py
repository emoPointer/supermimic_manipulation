"""Bind broom and cube measurements to sweep replay and expert resets.

Use TASK_BINDING.capture(env, hold) at 20 Hz. Poses use iiwa_link_0, SI and wxyz.
The native square is visual only and has no randomized friction.
"""

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from clab.rl.capture import PlantCapture, collider_names, context_layout
from clab.rl.kuka_mdp import matrix_to_six
from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.reset_categories import Category
from clab.rl.task_binding import TaskBinding
from clab.rl.task_geometry import distance_reward, grasp_angle
from clab.rl.tasks.sweep import geometry as geo
from clab.rl.tasks.sweep.mdp import SweepMDP
from clab.tasks.sweep.task import CUBES, STROKES

PUSH_PHASES = tuple(f"sweep_{k}" for k in range(STROKES))
RESET_CATEGORIES = {
    "approach": Category(
        "pick_broom_approach", "approach", alternate_midpoint="pick_broom_descend"
    ),
    "pre_grasp": Category("pick_broom_descend", "pregrasp"),
    "grasped_broom": Category("close", "grasped"),
    # One pass can push two cubes inside. Select only real unfinished transfers.
    "after_stroke_0": Category("free_0", "transfer"),
    "after_stroke_1": Category("sweep_1", "transfer"),
    "before_last_stroke": Category(tuple(f"lower_{k}" for k in range(STROKES)), "transfer"),
    "all_swept": Category(tuple(f"free_{k}" for k in range(STROKES)), "grasped"),
    # SweepCaptures selects these from unfinished strokes. A single pass
    # can score several cubes and the last planned phase can be a no-op.
    "mid_stroke_0": Category("sweep_0", "pushing", midpoint=True),
    "mid_stroke_1": Category("sweep_1", "pushing", midpoint=True),
    "mid_last_stroke": Category(PUSH_PHASES, "pushing", midpoint=True),
    "almost_swept": Category(PUSH_PHASES, "pushing"),
    "last_push": Category(PUSH_PHASES, "pushing"),
    "almost_stroke_0": Category(PUSH_PHASES, "pushing"),
    "almost_stroke_1": Category(PUSH_PHASES, "pushing"),
    "touch_stroke_0": Category("sweep_0", "pushing"),
    "touch_stroke_1": Category("sweep_1", "pushing"),
    # The fingers typically engage on command 17. Keep the close-to-lift transition
    # within one 16-step horizon without requiring a pinch on restore.
    "closing_broom": Category("pick_broom_descend", "closing", after_steps=13),
    "lifted_broom": Category("pick_broom_lift", "grasped"),
    "before_stroke_0": Category("lower_0", "transfer"),
    "before_stroke_1": Category("lower_1", "transfer"),
    "retract_0": Category("lift_0", "transfer"),
    "retract_1": Category("lift_1", "transfer"),
    "transit_to_1": Category("aim_1", "transfer", midpoint=True),
    "transit_to_2": Category("aim_2", "transfer", midpoint=True),
    "transit_to_0": Category("aim_0", "transfer", midpoint=True),
    "lowering_0": Category("aim_0", "transfer"),
}

CONTACT_CAPACITY = (48, 176)


class SweepCapture(PlantCapture):
    layout = SweepMDP.state
    fixture_name = "square"
    moving_body = "broom/broom"
    task_geoms = collider_names("sweep", (("broom", "broom"),)) + tuple(
        f"{name}/{name}_collision_0" for name in CUBES
    )
    context_widths = context_layout(task_geoms) + tuple(
        (f"{name}_{field}", width)
        for name in CUBES
        for field, width in (("mass", 1), ("inertia", 3), ("ipos", 3))
    )

    def __init__(self, env, success):
        super().__init__(env, success)
        model = env.sim.mj_model
        self.cubes = {}
        for name in CUBES:
            body = model.body(f"{name}/{name}").id
            joint = model.body_jntadr[body]
            self.cubes[name] = body, int(model.jnt_qposadr[joint]), int(model.jnt_dofadr[joint])

    def _object_fields(self, q, v):
        fields = super()._object_fields(q, v)
        for name, (_, o, u) in self.cubes.items():
            rotation = matrix_from_quat(q[:, o + 3 : o + 7])
            angular = (rotation @ v[:, u + 3 : u + 6, None]).squeeze(-1)
            fields[f"{name}_position"] = q[:, o : o + 3]
            fields[f"{name}_rotation"] = matrix_to_six(rotation)
            fields[f"{name}_velocity"] = torch.cat((v[:, u : u + 3], angular), -1)
        return fields

    def _joint_context(self, physical):
        fields = {}
        for name, (body, _, _) in self.cubes.items():
            fields[f"{name}_mass"] = physical.body_mass[:, body : body + 1]
            fields[f"{name}_inertia"] = physical.body_inertia[:, body]
            fields[f"{name}_ipos"] = physical.body_ipos[:, body]
        return fields


class SweepMeasurements(FreeObjectMeasurements):
    entities = ("broom", "square")
    grasp_contact = ("broom", "geom", "broom_collision_2")
    open_width = SweepMDP.held_band[1]
    noise = FreeObjectMeasurements.noise + FreeObjectMeasurements.pose_noise * 6

    @staticmethod
    def cubes(env):
        data = [env.scene[name].data for name in CUBES]
        centres = torch.stack([d.root_link_pos_w for d in data], 1)
        rotations = matrix_from_quat(torch.stack([d.root_link_quat_w for d in data], 1))
        return centres, rotations

    def observation(self, env):
        cube_frame = geo.cube_frame(*self.cubes(env), *self.actor_poses(env))
        return torch.cat((super().observation(env), cube_frame), -1)

    def targets(self, env, tcp, tcp_rotation):
        broom, rotation, square, axes = self.actor_poses(env)
        grasp, wrist = geo.grasp_pose(broom, rotation)
        distance = (tcp - grasp).norm(dim=-1) + 0.05 * grasp_angle(tcp_rotation, wrist)
        cubes, rotations = self.cubes(env)
        inside, table = geo.placement(cubes, rotations, square, axes)
        placed = ((inside >= 0) & (table >= 0.005)).all(-1)
        return distance_reward(distance), geo.progress(cubes, square), placed


TASK_BINDING = TaskBinding(SweepMDP, SweepCapture.context_widths, SweepCapture, SweepMeasurements)
