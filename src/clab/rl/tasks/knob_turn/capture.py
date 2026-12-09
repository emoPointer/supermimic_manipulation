"""Capture the knob_turn plant, impedance state and episode physics context.

Use `KukaAdapter(env).read()` for a batch in iiwa_link_0 (metres, radians,
seconds). Friction triples follow the native colliders of the moving hand,
task parts below and table. Real success comes from the native predicate.
"""

from clab.rl.capture import HingeCapture, collider_names, context_layout


class KnobTurnCapture(HingeCapture):
    fixture_name = "knob"
    moving_body = "knob/knob"
    task_geoms = collider_names(
        "knob_turn", (("knob", "base"), ("knob", "knob"), ("knob", "stripe"))
    )
    context_widths = context_layout(task_geoms, hinge=True)


KNOB_CONTEXT_FIELDS = KnobTurnCapture.context_widths
