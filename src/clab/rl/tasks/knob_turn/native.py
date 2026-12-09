"""Observe the moving knob and its stripe goal, and reward a measured two-pad grasp.

KnobTurnMeasurements(env).actor_poses(env) reads the knob body and the target
direction toward J1. Positions are metres in iiwa_link_0 and angles are radians.
"""

from clab.env.task import rotation_z
from clab.rl.measurements import HingeMeasurements
from clab.rl.tasks.knob_turn.mdp import KnobTurnMDP
from clab.tasks.knob_turn import task as knob


class KnobTurnMeasurements(HingeMeasurements):
    mdp = KnobTurnMDP
    entity = "knob"
    grasp_contact = ("knob", "geom", "knob_collision_0")
    open_width = KnobTurnMDP.grip_width + KnobTurnMDP.grip_tolerance

    def __init__(self, env):
        super().__init__(env)
        self.knob = env.sim.mj_model.body("knob/knob").id

    def actor_poses(self, env):
        data = env.sim.data
        position = data.xpos[:, self.knob]
        rotation = data.xmat[:, self.knob].reshape(-1, 3, 3)
        return position, rotation, position, rotation_z(knob.goal_angle(env))
