# servo.py
# The look-move loop:  e = p - p*,   step = -GAIN * J^-1 * e   (mm in the arm base frame).
# Additions over the guidance version:
#   * gating: after the first look it only accepts the red blob near the previous one,
#     so a second red cube can't hijack the loop
#   * workspace clamp: a step never leaves the reachable RING around the base:
#       radius WORKSPACE_R (mm from the shoulder_pan axis, which sits PAN_AXIS_X = 38.8 mm in
#       front of the base origin), angle within +-WORKSPACE_DEG of straight ahead
#     (your IK keeps the gripper - and so the camera - facing the same way at every pan angle,
#      so the J measured straight ahead is valid all around the ring)
#   * gives up with 'out_of_reach' if the clamp keeps cancelling the steps (cube outside the ring)
import numpy as np
import config as C
from config import GAIN, TOL_PX, STABLE_LOOKS, MAX_STEP_MM, MAX_ITERS
from detector import detect_stable

WORKSPACE_R = getattr(C, "WORKSPACE_R", (100.0, 240.0))
WORKSPACE_DEG = getattr(C, "WORKSPACE_DEG", 95.0)
PAN_AXIS_X = 38.8          # your IK: the pan axis is 0.0388353 m in front of the origin


def clamp_to_ring(x, y):
    """Nearest point inside the reachable ring around the pan axis (clamp radius, then angle)."""
    dx = x - PAN_AXIS_X
    r = float(np.clip(np.hypot(dx, y), *WORKSPACE_R))
    a = float(np.clip(np.degrees(np.arctan2(y, dx)), -WORKSPACE_DEG, WORKSPACE_DEG))
    return PAN_AXIS_X + r * np.cos(np.radians(a)), r * np.sin(np.radians(a))


def center_on_cube(arm, cam, calib, log=print):
    """Returns (status, last_detection, history). status in {'centered', 'lost', 'timeout'}."""
    # J was measured with no extra wrist roll. If align.py turned the wrist by r degrees, the
    # camera turned too, so the same world move now shows up rotated in the image:
    #   J_r = J R(-r)   ->   J_r^-1 = R(r) J^-1
    r = np.radians(getattr(arm, "roll", 0.0))
    R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    J_inv = R @ np.linalg.inv(np.array(calib["J"]))
    target = np.array(calib["grasp_px"])
    stable, det, last, hist = 0, None, None, []
    stuck = 0
    for it in range(MAX_ITERS):
        det = detect_stable(cam, near=last)
        if det is None:
            log(f"[servo {it}] cube lost")
            return "lost", None, hist
        last = (det["u"], det["v"])
        e = np.array(last) - target
        err = float(np.linalg.norm(e))
        hist.append(err)

        if err < TOL_PX:
            stable += 1
            log(f"[servo {it}] err {err:.1f}px (within tolerance, {stable}/{STABLE_LOOKS})")
            if stable >= STABLE_LOOKS:
                return "centered", det, hist
            continue                         # look again without moving
        stable = 0

        step = -GAIN * (J_inv @ e)
        n = float(np.linalg.norm(step))
        if n > MAX_STEP_MM:
            step *= MAX_STEP_MM / n
        x, y, _ = arm.cmd
        nx, ny = clamp_to_ring(x + step[0], y + step[1])
        log(f"[servo {it}] err {err:.1f}px -> move dx={nx - x:+.1f} dy={ny - y:+.1f} mm")
        if abs(nx - x) < 0.5 and abs(ny - y) < 0.5:     # the clamp ate the step: at the edge
            stuck += 1
            if stuck >= 3:
                log("[servo] cube is outside the reachable area - giving up")
                return "out_of_reach", det, hist
        else:
            stuck = 0
        arm.move_xy(nx - x, ny - y)          # blocks until settled
    return "timeout", det, hist