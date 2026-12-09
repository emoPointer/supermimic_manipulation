# HookPull printed parts

| Part | File | Count | Size mm | Infill | Orientation | Target mass |
| --- | --- | --- | --- | --- | --- | --- |
| L-shaped hook | `print/hook.stl` | 1 | shaft 260×20×20, hook head 60×20×20, grasp section 60×25×25 | 25 % | flat, grasp section up, along the bed diagonal (the STL is already rotated 45°, occupying 198×226) | about 71 g (weigh it; no added weight; the simulation uses 80 g, to be replaced with the measured value after weighing) |
| Cube | `print/cube.stl` | 1 | 45×45×45 | 25 % | any face down | about 41 g (weigh it) |
| Arch bridge | `print/arch.stl` | 1 | outer 120×190×82, clear height 70, inner width 160, length 120, grille top | 15 % | grille top down, two legs up, no supports needed | not required; clamped to the table |

- The hook is printed in one piece, not split: 260 mm does not fit the 250 mm bed edge, but fits along the diagonal (226 mm bounding box at 45°). If the bed has clips at its corners, first confirm that the diagonal range is usable.
- The grasp-section centre is 105 mm from the hook-head centreline, close to the centre of gravity of the hook; the hook head is on the left of the shaft (with the grasp section up and the hook head at the far end).
- The arch opening faces the robot; it is fixed to the table with clamps or double-sided tape.
- The arch top is a grille: 9 slots along the tunnel direction, each 11.6 mm wide, with 7 mm wide, 12 mm thick bars and one 12 mm wide cross beam at each end. The slots are narrower than a single fingertip (22×13.6 mm), so fingers cannot enter, and the camera can see the cube through the slots. With the grille top printed face down there are no overhangs.
- As printed: wood-coloured hook, purple cube, coral-orange arch, matte PLA, 0.2 mm layer height, 3 wall loops. Simulation colours are taken from D455 frames with the parameters locked on 2026-11-04 (median colour of the lit surface of each printed part, captures/tasks_20261104).
- No standard parts.
