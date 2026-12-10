"""Measure reaching to the nut handle and transport to the expert release pose.

`SquareMeasurements(env).observation(env)` reads one native 51-value frame.
Poses use iiwa_link_0, metres and wxyz. The shared observer packs rotations
as two matrix columns and supplies the per-component training noise bounds.
"""

from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.tasks.square.mdp import SquareMDP


class SquareMeasurements(FreeObjectMeasurements):
    """Both pad subtrees sense the nut. Native reaching retires at seating."""

    mdp = SquareMDP
    entities = ("nut", "peg")
    grasp_contact = ("nut", "subtree", "nut")
    open_width = SquareMDP.held_band[1]
