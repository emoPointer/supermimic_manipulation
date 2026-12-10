"""Drawer replay binding for the KUKA cell in iiwa_link_0 (metres, radians, seconds).

Use TASK_BINDING.capture(env, hold) to pack the pod, passive slide and native
process at one policy boundary. The measured success term owns the hold.
"""

from clab.rl.capture import PlantCapture, collider_names, context_layout
from clab.rl.task_binding import TaskBinding
from clab.rl.tasks.drawer.geometry import PROCESS_FIELDS
from clab.rl.tasks.drawer.mdp import DrawerMDP
from clab.rl.tasks.drawer.measurements import DrawerMeasurements
from clab.tasks.drawer.task import process


class DrawerCapture(PlantCapture):
    layout = DrawerMDP.state
    fixture_name = "drawer"
    moving_body = "pod/pod"
    task_geoms = collider_names(
        "drawer", (("pod", "pod"), ("drawer", "housing"), ("drawer", "drawer"), ("drawer", "knob"))
    )
    # Both the free pod and sliding tray have randomized inertial parameters.
    context_widths = context_layout(task_geoms) + (
        ("tray_mass", 1),
        ("tray_inertia", 3),
        ("tray_ipos", 3),
        ("slide_damping", 1),
        ("slide_armature", 1),
        ("slide_frictionloss", 1),
    )

    def __init__(self, env, success):
        super().__init__(env, success)
        model = env.sim.mj_model
        slide = model.joint("drawer/slide")
        self.slide_q = int(slide.qposadr[0])
        self.slide_v = int(slide.dofadr[0])
        self.tray = model.body("drawer/drawer").id

    def _object_fields(self, q, v):
        proc = process(self.env)
        return {
            **super()._object_fields(q, v),
            "slide_q": q[:, self.slide_q : self.slide_q + 1],
            "slide_dq": v[:, self.slide_v : self.slide_v + 1],
            **{k: getattr(proc, k)[:, None].float() for k in PROCESS_FIELDS},
        }

    def _joint_context(self, physical):
        joint = slice(self.slide_v, self.slide_v + 1)
        return dict(
            tray_mass=physical.body_mass[:, self.tray : self.tray + 1],
            tray_inertia=physical.body_inertia[:, self.tray],
            tray_ipos=physical.body_ipos[:, self.tray],
            slide_damping=physical.dof_damping[:, joint],
            slide_armature=physical.dof_armature[:, joint],
            slide_frictionloss=physical.dof_frictionloss[:, joint],
        )


TASK_BINDING = TaskBinding(
    DrawerMDP, DrawerCapture.context_widths, DrawerCapture, DrawerMeasurements
)
