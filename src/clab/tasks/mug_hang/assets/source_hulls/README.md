# MugHang assets

Source: the ShapeNet mug `b4ae56d6` (ShapeNetCore mugs), with its model XML's visual meshes and 32 convex
collision meshes. The identifier names an asset, not a software revision.

The model XML's intrinsic 0.15 scale is baked into all two visual and 32 convex
collision meshes. Runtime mesh scale is one; body origins, triangle topology and
the handle-hole decomposition remain unchanged. The source OBJ files are not
modified. No texture or external source-tree path is needed at runtime.

The baked meshes keep the source's physical dimensions.

Source physical parameters: collision density 100 kg/m³; freejoint damping
0.0005; friction (0.95, 0.3, 0.1); solimp (0.998, 0.998, 0.001), solref (0.001, 1).
Inertia is derived from collision group 0 only.
Visual meshes have zero density and do not double-count mass. No manually chosen
mass, centre-of-mass or inertia replacement is introduced.

CPU source-XML versus baked-model comparison (collision-only inertia):

| Quantity | Source | Baked |
| --- | --- | --- |
| Mass, kg | 0.0098117952323 | 0.0098117943490 |
| Principal inertia, kg m² | (1.2570839042e-5, 1.1160076022e-5, 1.0133155189e-5) | (1.2570837725e-5, 1.1160075035e-5, 1.0133154137e-5) |
| COM, m | (0.00127745867, -0.01233389452, -0.00902400014) | (0.00127745839, -0.01233389316, -0.00902399863) |

Body-frame compiled AABB is approximately
`[-0.034233451, -0.053384700, -0.042088052]` to
`[0.035410200, 0.050587201, 0.040613851]` m; each bound differs from source by
less than 3 nm. Dimensions are 69.64 × 103.97 × 82.70 mm. Runtime scale is one.
Source density yields a very light 9.81 g mug; no "realistic" mass substitution
has been made. The collision-only ray along local X through `(0,0.03,0)` passes
through the preserved handle hole.

The fixed tree is three boxes: base 0.16×0.16×0.03 m,
post 0.03×0.03×0.16 m, branch 0.08×0.005×0.015 m, density 5000 kg/m³. Its root is
at the 0.19 m total-height centre; the tabletop placement adds 1 mm clearance.
The tree has no freejoint; its mocap root may change only during reset.

ShapeNet assets may carry model-specific redistribution restrictions; public distribution requires license
verification. No license beyond ShapeNet's is asserted for these meshes.
