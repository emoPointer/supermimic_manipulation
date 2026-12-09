"""Measure grasp and carry for the banana on its plate, using both fingertip contacts.

BananaMeasurements(env).observation(env) uses the live banana and plate poses in
iiwa_link_0. Distances are metres, rotations are radians, and quaternions are wxyz.
"""

from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.tasks.banana.mdp import BananaMDP


class BananaMeasurements(FreeObjectMeasurements):
    mdp = BananaMDP
    entities = ("banana", "plate")
    grasp_contact = ("banana", "subtree", "banana")
    open_width = BananaMDP.held_band[1]
