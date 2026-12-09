# KnobTurn: real knob

Not printed. The meshes in `print/` are used by the simulation only. Their dimensions were measured in the table coordinate frame from the 2026-11-03 phone scan (VID_20261103_233342): SfM points, side silhouettes and multi-view silhouettes,
see `objects_1103/knob_turn/proposed_cad.json` in the scan directory. The silhouette IoU of the green knob is 0.89.

| Part | File | Dimensions mm | Mass |
| --- | --- | --- | --- |
| Base | `print/base.stl` | 73.0×72.4, vertical edge chamfer 5.7; outer rim height 48.6, bevel to a flat top at 53.3 with a 5.1 inset (the flat-top height is the least reliable measurement); black support on top Ø54, up to 60.1 | Fixed to the table, not required |
| Knob | `print/knob.stl` | Bottom face at 60.1, height 29.6: skirt tapers from Ø57.2 to Ø48.6 (height 4.3), knurled body Ø48.6, top edge chamfer 1.2 | 35 g, placeholder value; after weighing, set `KNOB_MASS` in `cad.py` |
| Red marker | `print/stripe.stl` | Width 5.2, thickness 0.8; starts 2.1 off the axis, runs across the top face and over the edge down to 4.7 below the top face | |

- Angle 0 is the red marker pointing along the base +x.
- The base must be fixed to the table. The knob rotation friction of 0.02 N·m and the damping are placeholder values; after measuring them, set `FRICTIONLOSS` and `DAMPING` in `task.py`.
- The expert grasp depth is 18 mm below the knob top face, with the fingertips about 7 mm from the skirt.
