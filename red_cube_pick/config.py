# config.py
# Every tunable number in one place. Same file for the real arm and the sim.
# Units: mm for positions (your IK takes meters; my_ik.py converts), degrees for joints,
# 0..100 for the gripper (same as your so101 code).

import os

# ---------------- which cube detector ----------------
# "yolo" = deep learning (yolo_detect.py, the main method), "hsv" = colour baseline (detect.py).
# Override without editing:  CUBE_DETECTOR=hsv python ...
DETECTOR = os.environ.get("CUBE_DETECTOR", "yolo")
YOLO_WEIGHTS = "models/red_cube_obb.pt"   # relative to red_cube_pick/
YOLO_CONF = 0.5                           # minimum confidence to count as a cube
YOLO_IMGSZ = 416                          # same size it was trained at
# Sim only: path to camera_intrinsics.json to make the sim wrist camera use your real lens.
#   SIM_LENS=red_cube_pick/camera_intrinsics.json python red_cube_pick/sim/sim_trials.py ...
SIM_LENS = os.environ.get("SIM_LENS") or None

# ---------------- hardware ----------------
PORT = "/dev/ttyACM0"          # serial port of the follower arm
ROBOT_NAME = "follow0"         # calibration file name, same as your hardware_code scripts
CAMERA_INDEX = 4               # which camera OpenCV opens (try 0, 1, 2 until it's the wrist cam)
FRAME_W, FRAME_H = 640, 480

# ---------------- red colour thresholds (HSV) ----------------
# OpenCV hue runs 0..179. Red sits at BOTH ends of the hue circle, so two ranges OR'ed together.
# Re-tune on the real camera with tune_hsv.py; these values work in the sim.
RED_LOW_1, RED_HIGH_1 = (0, 120, 70), (8, 255, 255)
RED_LOW_2, RED_HIGH_2 = (170, 120, 70), (179, 255, 255)

# ---------------- blob filtering ----------------
MIN_AREA_PX = 300      # ignore red specks
MAX_AREA_PX = 60000    # ignore huge red regions (someone's shirt)
MIN_FILL = 0.65        # blob area / tightest rotated rectangle (a square from above ~ 0.9)
MIN_ASPECT = 0.6       # short side / long side (a square ~ 1.0; the red tape strip ~ 0.1)

# ---------------- arm geometry (mm, arm base frame) ----------------
# Your IK keeps the gripper pointing straight down. With the wrist_flex limit (~94.5 deg)
# that only works up to about z = 80 mm (tool point height), so the look height is low:
# at z = 50 mm the reachable x range is roughly 130-280 mm at y = 0.
LOOK_Z = 50.0
HOME_XYZ = (200.0, 0.0, 50.0)

# ---------------- workspace: the full ring around the arm ----------------
# REPLACE your old SEARCH_XY, WORKSPACE_X and WORKSPACE_Y lines with this block.
# With the gripper pointing down, your IK reaches a ring around the shoulder_pan axis
# (38.8 mm in front of the base origin): radius ~84-246 mm at LOOK_Z, at any pan angle.
# The IK keeps the gripper (and camera) facing the same way at every pan angle, so the J
# from calibrate.py works all around the ring.
WORKSPACE_R = (100.0, 240.0)   # allowed radius from the pan axis (mm), with a safety margin
WORKSPACE_DEG = 95.0           # allowed angle to each side of straight ahead (pan limit ~110)
# Look poses on a circle of radius 165 mm around the pan axis, every 35 deg, from the front
# outwards. Each view covers ~20 x 15 cm of table, so together they cover the whole ring.
SEARCH_XY = [(204, 0), (174, 95), (174, -95), (95, 155), (95, -155), (24, 164), (24, -164)]

# ---------------- motion ----------------
INTERP_STEPS = 10      # a move is split into this many small joint steps
STEP_DT = 0.02         # seconds between those steps
JOINT_TOL_DEG = 2.0    # "arrived" when every joint is within this of its target
MOVE_TIMEOUT = 0.3     # give up waiting after this (sag may stop it reaching exactly)
SETTLE_S = 0.15         # extra wait after arriving so vibration dies before a picture
MAX_JOINT_SPEED_DEG_S = 60.0   # real arm: big moves are slowed so no joint goes faster than this
MIN_Z_MM = -40.0         # real arm: refuse any target below this tool height (table at 0)

# ---------------- gripper (0..100, like your code) ----------------
# In the sim, 50 swings the moving jaw out horizontally; 25 already clears a 28.5 mm block.
GRIPPER_OPEN = 40.0
GRIPPER_CLOSED = 0.0
GRIPPER_EMPTY_BELOW = 12.0   # closed on nothing reads ~0; on the 28.5 mm block ~4 in the sim. Re-measure on the real arm.

# ---------------- feedback loop ----------------
GAIN = 0.75             # fraction of the estimated correction applied per step
TOL_PX = 10             # "centred" within this many px of the grasp pixel (~3 mm at 1.2-1.4 px/mm)
STABLE_LOOKS = 2       # ... on this many consecutive looks
MAX_STEP_MM = 30       # never move more than this in one step
MAX_ITERS = 25         # give up after this many look-move cycles
GATE_PX = 200           # once locked on, ignore red blobs farther than this from the last one

# ---------------- pick ----------------
GRASP_Z = 0.0          # tool point height for the grasp (fingertips ~5-8 mm above the table)
APPROACH_MM = 25.0     # pause this far above the grasp height before the final descent

# ---------------- wrist alignment (turn the jaws square to a rotated cube) ----------------
ALIGN_WRIST = True
ALIGN_MIN_DEG = 6.0    # don't bother rotating for less than this
# wrist_roll change = ALIGN_SIGN * (cube angle in the image). In the sim the image angle is
# the NEGATIVE of the cube's rotation relative to the jaws, so -1. Check on the real arm:
# after aligning, the logged angle should be near 0; if it doubled instead, flip the sign.
ALIGN_SIGN = -1.0
# Where the middle of the jaws is relative to your IK's tool point (mm, jaws square to x).
# Rotating the wrist swings the jaws around the roll axis, so the arm shifts to compensate.
# Sim value measured from the model; your get_gripper_target() assumes about (6.35, 0).
JAW_OFFSET_MM = (10.8, -0.8)

# ---------------- handover (handover.py) ----------------
# The cube is offered on a flat palm under the arm. Your IK keeps the gripper pointing straight
# down and can't go above ~80 mm, so the palm has to be near table level: the cube top must stay
# below the fingertips at LOOK_Z, which limits the palm to about HANDOVER_MAX_H_MM.
HANDOVER_XY = (200.0, 0.0)     # where the arm waits, looking down at the handover spot
HANDOVER_TRACKER = "sort"      # your tracker; falls back to a single-cube motion check until it exists
STILL_RADIUS_PX = 6.0          # "held still" = the cube centre stays within this of its average...
HOLD_S = 0.7                   # ... over this long = the cube is being offered
HANDOVER_MAX_H_MM = 20.0       # refuse estimated heights above this (cube would hit the fingers).
                               # In the sim the estimate reads ~5 mm high, so this allows a real ~15 mm.
RELEASE_WAIT_S = 1.0           # after closing, wait this long for the person to let go
MOVED_ABORT_PX = 15            # if the cube moved this much before the descent, start over

CALIB_FILE = f"calib_{DETECTOR}.json"   # the grasp pixel depends on the detector, so one per detector

# ---------------- endless loop + throw (loop_pick.py) ----------------
THROW_CHANCE = 0.5          # 0..1: chance of throwing the cube instead of putting it down
# Put-down spots (x, y mm), one picked at random each time. Spread around the ring, all
# reachable and inside the search area, so the next search finds the cube again.
DROP_SPOTS = [(166, 59), (166, -59), (161, 146), (161, -146), (83, 164), (83, -164)]
DROP_ABOVE_MM = 10.0        # let go this far above the grasp height
NO_CUBE_WAIT_S = 1.5        # nothing found: wait this long, then search again
# Sideways sling throw, in JOINT angles (degrees), because the IK can't go above ~80 mm.
# Arm pose held during the swing: stretched out (~34 cm reach) and ~20 cm above the table.
THROW_ARM = dict(shoulder_lift=-20.0, elbow_flex=10.0, wrist_flex=30.0)
THROW_PAN_START = -60.0     # wind-up angle of shoulder_pan
THROW_PAN_END = 60.0        # the swing goes from START to END (cube flies toward the END side)
THROW_TIME_S = 0.5          # swing duration. Start SLOW (0.8), then go lower for a harder throw
THROW_RELEASE_AT = 0.45     # open the gripper this far through the swing (0..1). The gripper
                            # takes ~0.05-0.1 s to open, so release a bit before the middle