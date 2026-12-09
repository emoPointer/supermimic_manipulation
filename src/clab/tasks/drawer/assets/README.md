# Drawer: real drawer box + printed coffee pod

The housing and drawer are real objects (a yellow plastic drawer box) and are not printed. `print/housing.stl`, `drawer.stl` and `knob.stl` are for simulation only; they are silhouette fits to the 2026-11-01 phone scan
(VID_20261101_010344, drawer pulled out 66 mm; `shape_fit.py` in the reconstruction tools, IoU 0.83). The coffee pod is not in the scan;
`assets/source/coffee_pod.stl` is used, and it must be printed.

| Part | File | Count | Size mm | Infill | Orientation | Target mass |
| --- | --- | --- | --- | --- | --- | --- |
| Coffee pod | `print/pod.stl` | 1 | Ø48.6×46.2 | 0 % | large end (the rim side) on the bed, no supports | 6.7 g (weigh it) |

Real dimensions (scan): housing 213.6 deep × 189.5 wide × 74.5 high; drawer panel 191×70.6, 3 mm above the table; blue handle 48×32, protruding 12.8 mm, centre height 43 mm.
The 2 mm wall thickness and 3 mm panel thickness are placeholders (not visible in the silhouette).

- Pod: only 1 to 2 wall loops of 0.4 mm plus 2 top and bottom layers can come close to 6.7 g; if that is not achievable, write the weighed value into `POD_MASS`. The gripped region is thin-walled, so use the lowest gripping force setting.
- The housing is fixed to the table with tape or clamps, with its opening facing y = 0; see `LAYOUT` in `task.py`.
- The simulated drawer travel of 0–140 mm is the joint limit. The real drawer can be pulled out completely; at 130 mm open only about 80 mm remains inside the housing, so take care not to pull it off.
- The drawer mass of 150 g, sliding damping of 0.1 N·s/m and friction of 0.5 N are placeholders; after weighing and measuring, edit `DRAWER_MASS` in `cad.py` and `SLIDE_DAMPING` and `SLIDE_FRICTIONLOSS` in `task.py`.
