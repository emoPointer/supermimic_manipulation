# Banana: real banana and red plate

Not printed. The meshes in `print/` are for simulation only. They are derived from the phone scan of 2026-11-01 (VID_20261101_010547): the banana centreline and the width and height of each cross-section
are measured from the dense scanned point cloud (`objects/banana/shape/centreline.py` in the scan directory), and the overall width, height ratio and pose are then refined by silhouette fitting
(`shape_fit.py` in the reconstruction tools; IoU 0.903; the same method measures a printed box to within 1.6 mm). The plate is fitted directly by silhouette fitting.

| Part | File | Size mm | Mass |
| --- | --- | --- | --- |
| Banana | `print/banana.stl` | bounding box 93×194×39, widest 48; the neck curves inward and rises about 9 mm off the table towards the stem | 160 g, placeholder; weigh and set `BANANA_MASS` |
| Plate | `print/plate.stl` | rim diameter 202, height 33, foot 163 | taped to the table |

- The inner floor height of the plate cannot be seen in the silhouette. `FLOOR_Z` of 5 mm is a placeholder; measure it and set `FLOOR_Z` in `cad.py`.
- The banana softens and changes colour over the course of the experiments; re-measure its shape and mass when the banana is replaced.
