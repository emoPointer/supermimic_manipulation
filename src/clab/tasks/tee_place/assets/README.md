# TeePlace printed parts

| Part | File | Qty | Dimensions mm | Infill | Orientation | Target mass |
| --- | --- | --- | --- | --- | --- | --- |
| T block | `print/tee.stl` | 1 | 150×150×30 (crossbar 150×40, stem 110×40) | 20 % | Bottom face down, first layer must be flat | about 120 g (weighed, no added weights) |
| Target outline frame | `print/target.stl` | 1 | 168×168×1 | 100 % | Flat | Not required, taped to the table |

- Matte PLA, 0.2 mm layer height, 3 wall loops. Printed colours: T block red, outline frame light orange-red. The simulation colours are taken from D455 frames with the parameters locked on 2026-11-04 (median colour of the lit face of each printed part, captures/tasks_20261104). The outline frame is also rendered by the simulation in the Gaussian domain, with colour (0.99, 0.60, 0.51) aligned to the real-robot still frames of 2026-11-04.
- The outline frame is a complete ring 6 mm wide, with an inner edge 3 mm larger than the T block outline.
- The position and orientation of the outline frame and the T block are randomised every episode, see docs/tasks.md.
- All edges of the T block have a 1 mm chamfer. In the simulation the outline frame is visual only, with no collision; on the real robot the T block may rest on the frame edge when placed.
- The expert grips the stem sideways (20 mm from the crossbar), then lifts and places it; the friction between the T block and the table is not critical.
- No standard parts, no assembly needed.
