# ShapeSorter printed parts

| Part | File | Qty | Dimensions mm | Infill | Orientation | Target mass |
| --- | --- | --- | --- | --- | --- | --- |
| Base | `print/base.stl` | 1 | 180×180×60, 4 blind holes 30 deep | 15 % | Hole openings up, no supports | Not required, clamped to the table |
| Circle block | `print/circle.stl` | 1 | Ø45×60 | 25 % | Bottom face down | about 43 g (weighed) |
| Square block | `print/square.stl` | 1 | 45×45×60 | 25 % | Bottom face down | about 54 g (weighed) |
| Triangle block | `print/triangle.stl` | 1 | Side length 45 (outline 45×39)×60 | 25 % | Bottom face down | about 27 g (weighed) |
| Cross block | `print/cross.stl` | 1 | Span 45, arm width 15, height 60 | 25 % | Bottom face down | about 35 g (weighed) |

- Each hole is the block outline enlarged by 3.0 mm per side, with no chamfer at the hole opening. The lower 30 mm of a block is inserted, and the upper 30 mm stays outside the hole for the fingers to grip.
- No added weights: after printing, weigh the parts and set the simulation to the measured masses (`BLOCK_MASS` in `cad.py`, currently 50 g).
- All four blocks are used in every episode: they are randomly placed together with the base inside the object region (white line), and all of them must be inserted.
- Matte PLA, 0.2 mm layer height, 3 wall loops. Printed colours: base coral orange; circle block purple, square block red, triangle block orange-brown, cross block green. The simulation colours are taken from D455 frames with the parameters locked on 2026-11-04 (median colour of the lit face of each printed part, captures/tasks_20261104).
- The 3 mm clearance per side is much larger than the print error (0.1–0.3 mm), so no clearance test blocks are used. For a tighter version, change `CLEARANCE` in `cad.py` and write the output to a separate folder (`build(clearance, folder)`).
- No standard parts. The base is fixed to the table with clamps or screws.
