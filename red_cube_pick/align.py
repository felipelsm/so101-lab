# align.py
# Optional step between CENTER and PICK: turn the wrist so the jaws are square to the cube.
# Without it, a cube rotated ~30-45 deg gets grabbed on its corners and slips (in the sim,
# picks of cubes rotated up to +/-45 deg failed about half the time).
#
# How it works:
#   1. Read the cube's angle in the image (detect.py gives it in (-45, 45]).
#   2. Rotate wrist_roll by ALIGN_SIGN * angle.
#   3. The jaws sit JAW_OFFSET_MM away from the roll axis, so rotating swings them around.
#      Shift the arm by  o_old - o_new  (o = that offset rotated by the current roll) so the
#      middle of the jaws stays over the cube.
#   4. The camera turned with the wrist, so the servo loop uses a rotated J (see servo.py).
import numpy as np
from config import ALIGN_MIN_DEG, ALIGN_SIGN, JAW_OFFSET_MM
from detector import detect_stable


def _rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def align_wrist(arm, cam, log=print):
    """Returns the angle (deg) the wrist was turned by, or None if the cube wasn't seen."""
    det = detect_stable(cam, n=5)
    if det is None:
        return None
    ang = det["angle"]
    if abs(ang) < ALIGN_MIN_DEG:
        log(f"[align] cube angle {ang:+.1f} deg - already square")
        return 0.0
    old, new = arm.roll, arm.roll + ALIGN_SIGN * ang
    o = np.array(JAW_OFFSET_MM)
    shift = _rot(old) @ o - _rot(new) @ o
    x, y, z = arm.cmd
    log(f"[align] cube angle {ang:+.1f} deg -> wrist_roll offset {new:+.1f} deg, "
        f"shift ({shift[0]:+.1f}, {shift[1]:+.1f}) mm")
    arm.roll = new
    arm.move_to(x + shift[0], y + shift[1], z)
    return ALIGN_SIGN * ang
