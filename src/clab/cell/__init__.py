"""The physical cell: KUKA LBR iiwa 7 R800, Robotiq 2F-85, D405 wrist and D455 environment cameras, breadboard table.

Modules: names (joint/body/camera names, limits, poses), dynamics (measured plant parameters), layout (table,
base plate, stand), workspace (TCP workspace, object region, guard margins), control (timing, sim settings, OSC
and impedance presets), cameras (hand-eye records, rectifier), robot (the arm + tool entity), scene (the mjlab
scene). assets/ holds the URDF, meshes, calibration records and layout.json. The cell knows no task.

    from clab.cell.scene import make_scene_cfg
    from clab.cell.control import POLICY_DT, imp_action_cfg

Everything is in iiwa_link_0 (z up, x forward from the base), metres, radians.
"""
