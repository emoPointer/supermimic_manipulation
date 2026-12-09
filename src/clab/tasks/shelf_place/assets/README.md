# ShelfPlace: real wooden drawer box and light-blue plastic bowl

Not printed. The meshes in `print/` are used by the simulation only; they were obtained by silhouette fitting on the 2026-11-01 phone scan (VID_20261101_011023)
(`shape_fit.py --cloth-hull` of the reconstruction tool, IoU 0.85). The task is to place the bowl on top of the wooden box.

| Part | File | Dimensions mm | Mass |
| --- | --- | --- | --- |
| Wooden box | `print/shelf.stl` | Body 152 deep × 170 wide × 125.5 high, top plate 16.6 thick with 3 overhang, top face height 142; one wooden handle on each of the two drawers | Fixed to the table, not required |
| Bowl | `print/bowl.stl` | Rim diameter 113, height 59, foot about 57 | 70 g, placeholder value; after weighing, set `BOWL_MASS` |

- The bowl opening is wider than the gripper opening, so the expert pinches the bowl rim (one finger inside the bowl). The bowl wall of 2.5 mm and bottom of 3 mm (placeholder values) need to be measured.
- The handle dimensions and the top plate overhang are estimates; the silhouette cannot resolve them.
- The drawers of the wooden box face the robot, with yaw within ±20°, fixed with tape or clamps.
