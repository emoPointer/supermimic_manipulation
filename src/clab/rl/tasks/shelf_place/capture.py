"""Capture the shelf_place plant, impedance state and episode physics context.

Use `KukaAdapter(env).read()` for a batch in iiwa_link_0 (metres, radians,
seconds). Friction triples follow the native colliders of the moving hand,
task parts below and table. Real success comes from the native predicate.
"""

from clab.rl.capture import PlantCapture, collider_names, context_layout


class ShelfPlaceCapture(PlantCapture):
    fixture_name = "shelf"
    moving_body = "bowl/bowl"
    task_geoms = collider_names("shelf_place", (("bowl", "bowl"), ("shelf", "shelf")))
    context_widths = context_layout(task_geoms)


SHELF_CONTEXT_FIELDS = ShelfPlaceCapture.context_widths
