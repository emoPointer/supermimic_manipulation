"""Names, limits and reference poses of the cell model: iiwa 7 joints and bodies, 2F-85, TCP, cameras.

Owns the constants every other module addresses the robot by: `ARM_JOINTS`, `ROOT_BODY`, `FLANGE_BODY`,
`GRIPPER_*`, `TCP_SITE`, the TCP and flange offsets, joint position, velocity and effort limits, `HOME_POSE_DEG`
and `CAPTURE_POSE_DEG`. Plain data: no model is built here (cell.robot) and no measured dynamics live here
(cell.dynamics).

    from clab.cell import names as D
    q_home = np.radians(D.HOME_POSE_DEG)

Angles in degrees where a name ends in _DEG, else radians; lengths in metres; torques in N m.
"""

ARM_JOINTS = tuple(f"iiwa_A{i}" for i in range(1, 8))
ROOT_BODY = "iiwa_link_0"
FLANGE_BODY = "iiwa_link_flange"  # Sunrise robot.getFlange(): 26 mm media flange beyond iiwa_link_ee
LINK_BODIES = tuple(f"iiwa_link_{i}" for i in range(8))
GRIPPER_PREFIX = "gripper_"
GRIPPER_BASE = GRIPPER_PREFIX + "base"
# Menagerie robotiq_2f85 bodies that move with the fingers (four-bar linkage on each side)
GRIPPER_FINGER_BODIES = tuple(
    GRIPPER_PREFIX + f"{side}_{part}"
    for side in ("left", "right")
    for part in ("driver", "coupler", "spring_link", "follower", "pad", "silicone_pad")
)
GRIPPER_DRIVER_JOINTS = (GRIPPER_PREFIX + "right_driver_joint", GRIPPER_PREFIX + "left_driver_joint")
GRIPPER_TENDON = GRIPPER_PREFIX + "split"
GRIPPER_ACTUATOR = GRIPPER_PREFIX + "fingers"
GRIPPER_OPEN, GRIPPER_CLOSED = 0.0, 0.8  # driver joint angle [rad] (tendon = their mean)
# Robotiq coupling height: the 2F-85 base frame (Menagerie `base`) is this far out along the flange z
COUPLING_HEIGHT = 0.0139
TCP_SITE = "tcp"  # fingertip pad centre with the fingers closed, on iiwa_link_flange (TCP_IN_FLANGE)
# The real robot's TCP (workspace_guard TOOL_TCP): measured fingertips, 3.9 mm short of Menagerie's pinch
TCP_IN_FLANGE = (0.0, 0.0, 0.155)
FLANGE_IN_LINK_7 = (0.0, 0.0, 0.061)  # iiwa_link_ee 35 mm + media flange 26 mm
WRIST_CAMERA = "wrist_camera"  # D405 on the printed mount, parent iiwa_link_flange (hand-eye)

# A1..A7. Position and velocity: URDF (lbr-stack, unchanged by tools/assets/prepare_urdf.py); velocity is
# 98/98/100/130/140/180/180 deg/s. Effort: KUKA LBR iiwa 7 R800 data sheet, also written into the URDF.
ARM_POSITION_LIMIT_DEG = (170.0, 120.0, 170.0, 120.0, 170.0, 120.0, 175.0)
ARM_VELOCITY_LIMIT_DEG_S = (98.0, 98.0, 100.0, 130.0, 140.0, 180.0, 180.0)
ARM_EFFORT_LIMIT = (176.0, 176.0, 110.0, 110.0, 110.0, 40.0, 40.0)

# Task start pose: gripper pointing straight down, TCP (0.425, 0, 0.208). The height was set on the real arm so
# that the D455 sees the fingers (2026-10-30); y = 0 and x just inside the near arc at that height keep the arm
# out of the object region. J7 = 0 points the D405 at the object region, the fingers open along y.
HOME_POSE_DEG = (0.0, 12.69, 0.0, -109.87, 0.0, 57.45, 0.0)

# Joint angles of the 2026-10-30 scene capture (pose_snapshot gs_capture_20261030.json, degrees)
CAPTURE_POSE_DEG = (-13.765, 23.395, 16.748, -111.380, -12.978, 44.587, 11.147)
