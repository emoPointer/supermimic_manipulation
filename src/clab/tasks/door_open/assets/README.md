# DoorOpen: real toy microwave oven

Not printed. The meshes in `print/` are for simulation only. The carcass is fitted to the silhouette of the 2026-11-01 scan; the door, handle, display and dial are
fitted from the SfM, scene GS depth and front-view colour masks of the 2026-11-03 scan (VID_20261103_230754, door closed at 0°).
Parameters, the measured/estimated classification and uncertainties are in `objects_1103/door_open/proposed_cad.json` in the scan directory.
Source lengths are in metres; STL export units are millimetres.

| Part | File | Size mm | Mass |
| --- | --- | --- | --- |
| Carcass | `print/carcass.stl` | 146.870 deep × 211.330 wide × 134.640 high | fixed to the table; not required |
| Door | `print/door.stl` | 131.804 wide × 115.638 high × 7 thick; lower edge z=9.886; front face x=-73.193 | 50 g, placeholder |
| Door-frame window | same as above | rail 21.240, hinge-side stile 18.556, handle-side stile 35.040; opening 78.208×73.157 | |
| Handle | `print/handle.stl` | vertical bar 7.388 deep × 14.984 wide × 74.615 long; bar axis 17.712 from the door face and 17.281 from the free edge; two arms 18.767 high, 14.018 deep | 15 g, placeholder |
| Display | `print/display.stl` | outer frame 45.000×23.667; LCD 40.083×17.750; overall thickness 1.500 | 1 g, placeholder |
| Dial | `print/dial.stl` | cylinder envelope radius 15.757, axial height 16.455 | 5 g, placeholder |

- The carcass origin is at the centre of the carcass bottom face on the table, the front is -x and the hinge is at +y; the door and handle use the hinge axis as their local origin.
- The hinge axis is at (-73.435, 92.755, 0) mm; the axis position and the 7 mm door thickness cannot be identified from the closed-door scan alone.
  The inner face of the door mesh is offset by 7.242 mm in +x relative to the hinge frame to match the observed front face.
- The handle bar centre is at (-90.905, -21.768, 69.753) mm in carcass coordinates, 2.048 mm above the door midpoint.
  The handle is a cuboid envelope; fillet details are not measured; the arm depths are derived from the door face to the back of the vertical bar.
- The display outer-frame centre is (-73.024, -66.583, 108.542) mm; the LCD y/z centre is (-66.667, 108.417) mm.
  The 0.100 mm LCD recess is only an engineering approximation to represent the boundary and is not measured; the outer frame and LCD share one part and one simulation colour, and the scanned GS represents the colour difference.
- The dial centre is (-81.662, -65.622, 53.543) mm; its back face is assumed flush with the carcass front, and non-cylindrical grip details are not reconstructed.
- The door frame is modelled with a shared rail: the window is about 1.16 mm lower than the directly measured rectangle, and the roughly 1.33 mm overhang of the visible edge on the hinge side is ignored.
  Window glass depth, thickness and material cannot be identified and are modelled as an opening; the 9 mm carcass wall thickness, the mass and the hidden cavities are placeholders.
- The carcass door faces the robot with the hinge on the +y side (the left side looking out from the robot), fixed with tape or clamps.
- The simulated door limit of 0–110° is a placeholder; the hinge friction of 0.05 N·m and damping of 0.02 N·m·s/rad are also placeholders. Calibrate them with a push-pull force gauge and a free-decay video, then edit
  `OPEN_RANGE`, `HINGE_FRICTIONLOSS` and `HINGE_DAMPING` in `task.py`.
