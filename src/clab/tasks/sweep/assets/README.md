# Sweep printed parts

| Part | File | Qty | Dimensions mm | Infill | Orientation | Target mass |
| --- | --- | --- | --- | --- | --- | --- |
| Push broom | `print/broom.stl` | 1 | Brush head 118×30, total height 115; handle 25×25×90 | 25 % | Bristles down on the bed, handle up, no supports needed | about 77 g (weighed) |
| Cube | `print/cube.stl` | 3 | 30×30×30 | 25 % | Any face down | about 14 g each (weighed) |

- The brush head consists of 4 rows × 15 columns of "bristles", each 6 mm square and 12 mm high, with 2 mm gaps, topped by a backing plate that tapers from 30 mm to 18 mm. The bristles are rigid,
  and only the bristle section protrudes to touch the cubes, at a position below the half-height of the cube. Do not substitute real bristles: real bristles bend, and the simulation does not model this effect.
- The backing plate spans over the bristles as a 2 mm bridge, so no supports are needed. The first bristle layer must adhere firmly; add a brim if necessary.
- Printed colours: purple matte PLA for the broom (the gripper in the simulation is red, so this is avoided) and green matte PLA for the cubes. 0.2 mm layer height, 3 wall loops. The simulation colours are taken from D455 frames with the parameters locked on 2026-11-04 (median colour of the lit face of each printed part, captures/tasks_20261104).
- The target square is not printed: it is marked with 15 mm wide white tape, with an inner edge of 130×130 mm and its centre at (0.58, 0) in the base frame, that is 382 mm forward of the front edge of the base plate (x ≈ 0.198 m), on the robot centreline. Once placed it is not moved; flatten and fix the tablecloth before placing it.
- No standard parts.
