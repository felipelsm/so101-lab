# servo.py
# The look-move loop:  e = p - p*,   step = -GAIN * J^-1 * e   (mm in the arm base frame).
# Additions over the guidance version:
#   * gating: after the first look it only accepts the red blob near the previous one,
#     so a second red cube can't hijack the loop
#   * workspace clamp: a step never pushes the target outside WORKSPACE_X / WORKSPACE_Y
import numpy as np
from config import (GAIN, TOL_PX, STABLE_LOOKS, MAX_STEP_MM, MAX_ITERS,
                    WORKSPACE_X, WORKSPACE_Y)
from detector import detect_stable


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
        nx = float(np.clip(x + step[0], *WORKSPACE_X))
        ny = float(np.clip(y + step[1], *WORKSPACE_Y))
        log(f"[servo {it}] err {err:.1f}px -> move dx={nx - x:+.1f} dy={ny - y:+.1f} mm")
        arm.move_xy(nx - x, ny - y)          # blocks until settled
    return "timeout", det, hist
