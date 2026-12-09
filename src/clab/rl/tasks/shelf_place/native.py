"""Measure bowl transport to the shelf using live rim contacts, foot height and tilt.

ShelfPlaceMeasurements(env).observation(env) reads both entity poses in iiwa_link_0.
Distances are metres, rotations are radians, and quaternions are wxyz.
"""

from clab.rl.measurements import FreeObjectMeasurements
from clab.rl.tasks.shelf_place.mdp import ShelfPlaceMDP


class ShelfPlaceMeasurements(FreeObjectMeasurements):
    mdp = ShelfPlaceMDP
    entities = ("bowl", "shelf")
    grasp_contact = ("bowl", "subtree", "bowl")
    open_width = ShelfPlaceMDP.held_band[1]
