"""KnobTurn: turn the real knob until its red stripe points toward the robot base, and let go.

The package holds task.py (`TASK`: entities, reset, success, expert), cad.py (`build()`: the parts) and assets/
(parts.json, print and collision STL); it exports nothing itself.

    from clab.tasks import load_task; task = load_task("knob_turn")
"""
