"""Robot-agnostic controller numerics and their mjlab action terms.

Modules: arm (batched serial-arm kinematics and dynamics, rotation helpers, the TCP workspace), osc (the
operational space law), impedance (the port of the real FRI impedance RUN loop with its cabinet spring and
workspace guard), actions (the two Cartesian action terms, `arm_term(env)`, `ImpedanceStop`). Nothing here knows
the KUKA cell: clab.cell.control supplies its numbers.

    from clab.control.actions import ImpedanceStop, arm_term

Base frame of the arm, metres, radians, N m; torch tensors batched over worlds.
"""
