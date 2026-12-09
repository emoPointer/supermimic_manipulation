# GearMesh printed parts

| Part | File | Count | Size mm | Infill | Orientation | Target mass |
| --- | --- | --- | --- | --- | --- | --- |
| Movable gear | `print/gear.stl` | 1 | Ø60×42 (face width 12, boss Ø30×30) | 100 % | boss up | about 54 g (weigh it; no added weight) |
| Fixed gear | `print/fixed_gear.stl` | 1 | Ø60×12 | 25 % | bore chamfer down | about 18 g (weigh it) |
| Base plate | `print/base.stl` | 1 | 130×76×6, with two Ø10 shafts (pin shaft 25 above the collar, pivot shaft 12 above the collar) | 100 % | flat face down, both shafts up | not required; clamped to the table |

- Everything is printed; there are no standard parts, and no tolerance test block needs to be printed first.
- Gears: module 3, 18 teeth, pressure angle 20°, pitch circle Ø54, tip circle Ø60, root circle Ø46.5. Each tooth is thinned by 0.2 mm at the pitch circle, giving a total backlash of 0.4 mm for the pair.
  Centre distance = sum of the two pitch radii = 54 mm.
- The two Ø10 shafts on the base plate are printed together with the plate, with a 1 mm chamfer reinforcing the root and a 0.8 mm chamfer on the tip. The base plate uses 100 % infill so that the shafts are sturdy.
- The movable gear bore is Ø10.8 (0.4 mm per side) and the fixed gear bore is Ø10.6 (0.3 mm per side); both bores have a 1.5 mm×45° chamfer at the lower end.
  Printed holes usually come out 0.1–0.3 mm small; this clearance still slides smoothly.
- The lower ends of the teeth and the upper ends of the fixed-gear teeth each have a 0.6 mm chamfer as a lead-in.
- As printed: green (movable gear), purple (fixed gear) and red (base plate) matte PLA, 0.2 mm layer height, 3 wall loops. Simulation colours are taken from D455 frames with the parameters locked on 2026-11-04 (median colour of the lit surface of each printed part, captures/tasks_20261104).

## Assembly

1. Slide the fixed gear onto the shorter shaft on the -x side of the base plate and let it drop onto the collar; it should turn freely by hand. The fixed gear stays on the shaft by gravity.
   If it turns roughly, lightly sand the shaft.
2. Clamp the base plate to the clamp zone of the table; the orientation of the line between the two shafts is arbitrary.
3. Place the movable gear flat in the object zone with the boss up.

Success: the movable gear is on the longer pin shaft and has dropped onto the collar (height error ≤2 mm), meshes with the fixed gear, the gripper has released, and it is at rest for 0.5 s.
