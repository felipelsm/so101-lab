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
# Look poses visited in order while searching. All reachable top-down at LOOK_Z.
SEARCH_XY = [(200, 0), (200, 60), (200, -60), (160, 0), (240, 0)]
# Workspace box the servo loop is never allowed to leave (keeps IK inside joint limits)
WORKSPACE_X = (120.0, 270.0)
WORKSPACE_Y = (-110.0, 110.0)

# ---------------- motion ----------------
INTERP_STEPS = 25      # a move is split into this many small joint steps
STEP_DT = 0.02         # seconds between those steps
JOINT_TOL_DEG = 2.0    # "arrived" when every joint is within this of its target
MOVE_TIMEOUT = 3.0     # give up waiting after this (sag may stop it reaching exactly)
SETTLE_S = 0.4         # extra wait after arriving so vibration dies before a picture
MAX_JOINT_SPEED_DEG_S = 60.0   # real arm: big moves are slowed so no joint goes faster than this
MIN_Z_MM = 0.0         # real arm: refuse any target below this tool height (table at 0)

# ---------------- gripper (0..100, like your code) ----------------
# In the sim, 50 swings the moving jaw out horizontally; 25 already clears a 28.5 mm block.
GRIPPER_OPEN = 25.0
GRIPPER_CLOSED = 0.0
GRIPPER_EMPTY_BELOW = 2.0   # closed on nothing reads ~0; on the 28.5 mm block ~4 in the sim. Re-measure on the real arm.

# ---------------- feedback loop ----------------
GAIN = 0.6             # fraction of the estimated correction applied per step
TOL_PX = 4             # "centred" within this many px of the grasp pixel (~3 mm at 1.2-1.4 px/mm)
STABLE_LOOKS = 3       # ... on this many consecutive looks
MAX_STEP_MM = 30       # never move more than this in one step
MAX_ITERS = 25         # give up after this many look-move cycles
GATE_PX = 80           # once locked on, ignore red blobs farther than this from the last one

# ---------------- pick ----------------
GRASP_Z = 5.0          # tool point height for the grasp (fingertips ~5-8 mm above the table)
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
