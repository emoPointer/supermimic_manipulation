"""Capture the door_open plant, impedance state and episode physics context.

Use `KukaAdapter(env).read()` for a batch in iiwa_link_0 (metres, radians,
seconds). Friction triples follow the native colliders of the moving hand,
task parts below and table. Real success comes from the native predicate.
"""

from clab.rl.capture import HingeCapture, collider_names, context_layout


class DoorOpenCapture(HingeCapture):
    fixture_name = "cabinet"
    moving_body = "cabinet/door"
    task_geoms = collider_names(
        "door_open",
        (
            ("cabinet", "carcass"),
            ("cabinet", "display"),
            ("cabinet", "dial"),
            ("cabinet", "door"),
            ("cabinet", "handle"),
        ),
    )
    context_widths = context_layout(task_geoms, hinge=True)


DOOR_CONTEXT_FIELDS = DoorOpenCapture.context_widths
