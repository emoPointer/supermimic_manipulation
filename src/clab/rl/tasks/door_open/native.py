"""Observe the moving door pull and the target 45-degree pull pose in iiwa_link_0.

DoorOpenMeasurements(env).manipulation(env) uses contacts on the straight pull
bar and measured hinge travel. Lengths are metres and angles are radians.
"""

from clab.env.task import rotation_z
from clab.rl.measurements import HingeMeasurements
from clab.rl.tasks.door_open.mdp import DoorOpenMDP
from clab.tasks.door_open import task as door


class DoorOpenMeasurements(HingeMeasurements):
    mdp = DoorOpenMDP
    entity = "cabinet"
    grasp_contact = ("cabinet", "geom", "handle_collision_0")
    open_width = DoorOpenMDP.grip_width + DoorOpenMDP.grip_tolerance

    def __init__(self, env):
        super().__init__(env)
        self.bar = env.sim.mj_model.geom("cabinet/handle_collision_0").id
        self.pivot = env.sim.mj_model.body("cabinet/door").id

    def actor_poses(self, env):
        data = env.sim.data
        position = data.geom_xpos[:, self.bar]
        rotation = data.geom_xmat[:, self.bar].reshape(-1, 3, 3)
        pivot = data.xpos[:, self.pivot]
        # Keep physical pose composition accurate when the MLP uses TF32.
        turn = rotation_z(door.door_angle(env).double() - door.EXPERT_ANGLE)
        goal = pivot + (turn @ (position - pivot).double().unsqueeze(-1)).squeeze(-1)
        return position, rotation, goal.float(), (turn @ rotation.double()).float()
