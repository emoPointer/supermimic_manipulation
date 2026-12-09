"""Capture the box_in_bin plant, impedance state and episode physics context.

Use `KukaAdapter(env).read()` for a batch in iiwa_link_0 (metres, radians,
seconds). Friction triples follow the native colliders of the moving hand,
task parts below and table. Real success comes from the native predicate.
"""

from clab.rl.capture import PlantCapture, collider_names, context_layout


class BoxCapture(PlantCapture):
    fixture_name = "bin"
    moving_body = "box/box"
    task_geoms = collider_names("box_in_bin", (("box", "box"), ("bin", "bin")))
    context_widths = context_layout(task_geoms)


BOX_CONTEXT_FIELDS = BoxCapture.context_widths
