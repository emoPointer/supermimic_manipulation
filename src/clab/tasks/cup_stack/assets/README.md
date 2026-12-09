# CupStack printed parts

| Part | File | Count | Rim diameter×height mm | Base diameter mm | Infill | Orientation | Target mass | Estimate at 25 % infill |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Large cup (green) | `print/large.stl` | 1 | Ø75×70 | Ø62.8 | 25 % | opening up | 50 g | 54.8 g |
| Middle cup (red) | `print/middle.stl` | 1 | Ø66×64 | Ø54.8 | 25 % | opening up | 43 g | 43.3 g |
| Small cup (brown) | `print/small.stl` | 1 | Ø57×58 | Ø46.9 | 25 % | opening up | 35 g | 33.1 g |

- Wall thickness 3 mm, cup floor 3 mm, walls flared outward by 5° from vertical. No supports needed.
- Matte PLA, 0.2 mm layer height, 3 wall loops; the three cups have different colours. Simulation colours are taken from D455 frames with the parameters locked on 2026-11-04 (median colour of the lit surface of each printed part, captures/tasks_20261104). The cup images show mainly the side walls, which are about 0.7 times darker than flat surfaces, so the values used are those of the same red, green and brown filaments on flat parts.
- The large-cup estimate exceeds the design limit of 50 g: print it with 2 wall loops and 40 % infill (46.2 g by the same formula). The expert does not grasp the large cup; it stays in place as the base.
- The small-cup estimate is slightly below 35 g: infill can be raised to 30 %.
- All masses above are estimates. After printing, weigh the cups (0.1 g) and write the measured values into `CUP_MASS` in `cad.py`.
- No standard parts; no assembly needed.

## Nesting dimensions

- A cup rests on the floor of the cup inside it rather than being wedged by the walls: the design nesting depth of each level equals the floor thickness of 3 mm.
- The radial gap between walls is 1.2 mm and stays essentially constant from base to rim. After printing, measure the rim and base diameters to confirm that the cups seat fully; sticking of the actual printed parts has not been tested.
- Deformation of the 3 mm walls under gripping force has not been measured.
