# Square printed parts

| Part | File | Qty | Dimensions mm | Infill | Orientation | Target mass |
| --- | --- | --- | --- | --- | --- | --- |
| Nut | `print/nut.stl` | 1 | 123×87.5×20 | 25 % | Large face down | 15.8 g in simulation; the printed part is estimated at about 70 g, see below |
| Peg with base | `print/peg.stl` | 1 | 100×100×90 (peg 30×30×60, base 100×100×30) | 15 % | Base down | Not required, clamped to the table |

- The hole is 45.5×45.5 and the peg 30×30, giving 7.75 mm clearance per side when aligned and only about 1.5 mm when rotated by 45°.
- The exposed side handle is 35.5×31.75×20 mm, and the gripper clamps along the 31.75 mm direction. The side handle is the grasped part, so it needs wall thickness ≥3 mm and infill ≥25 %.
- **Mass discrepancy**: the 15.8 g used in the simulation cannot be printed. The nut volume is 134 cm³, and even at 0 % infill it is estimated at about 38 g. After printing, weigh the part and update the simulation with the measured mass.
- Green and red matte PLA, 0.2 mm layer height, 3 wall loops.
- No standard parts. The peg base is fixed to the table with clamps or M3 screws; the printed part itself has no screw holes.
