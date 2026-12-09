"""Capture the banana plant, impedance state and episode physics context.

Use `KukaAdapter(env).read()` for a batch in iiwa_link_0 (metres, radians,
seconds). Friction triples follow the native colliders of the moving hand,
task parts below and table. Real success comes from the native predicate.
"""

from clab.rl.capture import PlantCapture, collider_names, context_layout


class BananaCapture(PlantCapture):
    fixture_name = "plate"
    moving_body = "banana/banana"
    task_geoms = collider_names("banana", (("banana", "banana"), ("plate", "plate")))
    context_widths = context_layout(task_geoms)


BANANA_CONTEXT_FIELDS = BananaCapture.context_widths
