# MugHang printed parts

| Part | File | Qty | Dimensions mm | Infill | Orientation | Target mass |
| --- | --- | --- | --- | --- | --- | --- |
| Mug | `print/mug.stl` | 1 | 69.1×102.6×82.9 | 25 % | Opening up, supports only under the handle | about 86 g (estimate; write the measured mass back to the simulation after weighing) |
| Tree (base + post) | `print/tree.stl` | 1 | 160×160×190 | 15 % | Base down, no supports | Not required, clamped to the table |
| Branch | `print/branch.stl` | 1 | 105×5×15 (80 exposed, 25 tenon) | 100 % | **Must be printed flat**: the 80×15 face on the bed, 5 mm facing up | about 10 g |

- The mug is the Boolean union of the 32 convex collision blocks of the source model; simulation collision still uses these 32 blocks. Adjacent convex blocks only touch face to face, so the print mesh expands each block by 0.1 mm to join them into one solid.
- The mug solid volume is 99 cm³, with a wall thickness of only 3–7 mm, so it is almost entirely outer wall. The simulation uses the print estimate of 86 g.
- Red and brown matte PLA, 0.2 mm layer height, 3 wall loops.
- The mug mesh comes from ShapeNet; check the licence before public distribution.

## Strength

- The expert grasps the mug wall opposite the handle, where the wall is 3.1 mm thick, just meeting the requirement of ≥3 mm. There is only the margin of 3 wall loops here; after slicing, confirm there are no voids inside the wall.
- The handle does not carry the gripping force and the expert does not grasp it. It must still withstand 20 N:
  - The thinnest part is the outer vertical beam, 6.4×13.3 mm.
  - The minimum cross-section is about 55–60 mm² (about 7×14 mm), at the upper and lower outer corners of the handle.
  - With 20 N applied at the midpoint of the 39 mm long vertical beam, the bending stress is about 2 MPa (simply supported beam estimate, not measured), far below the PLA interlayer strength.
- In the vertical direction the branch only carries the mug weight, with a stress of about 0.05 MPa. The weak direction is lateral: in the 5 mm direction each 1 N of lateral force at the tip gives about 1.3 MPa, so it breaks easily if hit by the gripper.
- If it cannot be printed flat, use a 5×15 mm aluminium flat bar instead, cut to 105 mm, with the same holes drilled. Do not print the branch joined to the post.

## Standard parts

- 1 M3×35 socket head screw, 1 M3 nut.
- 2 G-clamps to clamp the base to the table.

## Assembly

1. Insert the branch tenon all the way into the slot on the +x face of the post, with 0.3 mm clearance per side. If it is too tight, print a tolerance block first and then adjust `SLOT_CLEARANCE`.
2. Pass the M3 screw through the post and tenon along y and tighten the nut, without cracking the post.
3. The top face of the branch is 157.5 mm above the table, with 80 mm exposed. Check with a ruler after assembly.
4. Clamp the base with the G-clamps according to the experiment layout, with the branch tip pointing to the right of the robot (base frame −y).
