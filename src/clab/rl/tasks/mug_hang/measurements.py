"""Measure the mug, tree and bilateral pad contacts for the native policy step.

`MugHangMeasurements(env).observation(env)` appends the tree-frame
handle-to-branch vector (metres) to the shared 51 coordinates. Entity poses
arrive in iiwa_link_0 with wxyz rotations. Imagined contacts live in the MDP.
"""

import torch

from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.tasks.mug_hang.geometry import handle_to_hang_target
from clab.rl.tasks.mug_hang.mdp import MugHangMDP


class MugHangMeasurements(FreeObjectMeasurements):
    mdp = MugHangMDP
    entities = ("mug", "tree")
    grasp_contact = ("mug", "subtree", "mug")
    open_width = MugHangMDP.held_band[1]
    noise = FreeObjectMeasurements.noise + (0.001,) * 3

    def observation(self, env):
        return torch.cat((super().observation(env), handle_to_hang_target(*self.pose(env))), -1)
