# calibrate.py
# Teaches three things:
#   A. the grasp pixel: where the cube appears when it sits exactly where the pick grabs it
#   C. how far the camera is from the cube's top face (for the handover height estimate):
#      look at the cube from LOOK_Z and from 15 mm lower. Apparent size is inversely
#      proportional to distance, so  size_low / size_high = D / (D - 15)  ->  D = 15 * s1 / (s1 - s0)
#   B. the image Jacobian J (px per mm) by central differences
# run_calibration() takes the camera, the arm and a place_cube() function, so the same code
# runs on the real arm (place_cube = "you put it there and press Enter") and in the sim
# (place_cube = teleport the cube between the open fingers).
import json
import numpy as np
from config import LOOK_Z, HOME_XYZ, GRIPPER_OPEN, GRASP_Z, CALIB_FILE
from detector import detect_stable


def _look(cam, n=9):
    d = detect_stable(cam, n=n)
    if d is None:
        raise RuntimeError("Cube not detected - check lighting/thresholds with detect.py")
    return np.array([d["u"], d["v"]])


def _size(cam, n=9):
    """Apparent cube size in px = sqrt(box area), median of n looks."""
    d = detect_stable(cam, n=n)
    if d is None:
        raise RuntimeError("Cube not detected during the size step")
    return float(np.sqrt(d["area"]))


def run_calibration(cam, arm, place_cube, grasp_z=GRASP_Z, log=print, out_file=CALIB_FILE):
    x0, y0 = HOME_XYZ[0], HOME_XYZ[1]
    arm.move_to(x0, y0, LOOK_Z)
    arm.set_gripper(GRIPPER_OPEN)

    # ---------- Step A: grasp pixel ----------
    samples = []
    for k in range(3):
        arm.move_to(x0, y0, grasp_z)
        place_cube(k)                         # cube centred between the open fingers
        arm.move_to(x0, y0, LOOK_Z)
        p = _look(cam)
        samples.append(p)
        log(f"  [{k + 1}/3] cube seen at {p.round(1)}")
        if k < 2:                             # go away and come back: tests repeatability
            arm.move_to(x0 + 40, y0 + 40, LOOK_Z)
            arm.move_to(x0, y0, LOOK_Z)
    samples = np.array(samples)
    grasp_px = samples.mean(axis=0)
    spread = float(np.linalg.norm(samples - grasp_px, axis=1).max())
    log(f"grasp pixel = {grasp_px.round(1)}, repeatability spread = {spread:.1f} px")

    # ---------- Step C: camera distance to the cube top (for handover heights) ----------
    # The cube is still where Step A left it (centred under the jaws).
    DZ = 15.0
    arm.move_to(x0, y0, LOOK_Z)
    s0 = _size(cam)
    arm.move_to(x0, y0, LOOK_Z - DZ)
    s1 = _size(cam)
    arm.move_to(x0, y0, LOOK_Z)
    cam_dist = DZ * s1 / (s1 - s0) if s1 > s0 else float("nan")
    log(f"cube size {s0:.1f} px at LOOK_Z, {s1:.1f} px {DZ:.0f} mm lower -> camera is "
        f"{cam_dist:.0f} mm from the cube top")

    # ---------- Step B: image Jacobian by central differences ----------
    D = 20.0
    cols = []
    for ex, ey in [(1, 0), (0, 1)]:
        arm.move_to(x0 + D * ex, y0 + D * ey, LOOK_Z); p_plus = _look(cam)
        arm.move_to(x0 - D * ex, y0 - D * ey, LOOK_Z); p_minus = _look(cam)
        cols.append((p_plus - p_minus) / (2 * D))
    arm.move_to(x0, y0, LOOK_Z)
    J = np.column_stack(cols)

    c1, c2 = J[:, 0], J[:, 1]
    angle = np.degrees(np.arccos(np.dot(c1, c2) / (np.linalg.norm(c1) * np.linalg.norm(c2))))
    log(f"J (px/mm) =\n{J.round(3)}")
    log(f"|x column| = {np.linalg.norm(c1):.2f} px/mm, |y column| = {np.linalg.norm(c2):.2f} px/mm")
    log(f"angle between columns = {angle:.1f} deg (expect ~90), det = {np.linalg.det(J):.3f}")
    if not 60 < angle < 120:
        log("WARNING: columns far from perpendicular - check that move_xy really moves in x and y.")

    calib = dict(grasp_px=grasp_px.tolist(), grasp_z=grasp_z, J=J.tolist(),
                 look_z=LOOK_Z, repeatability_px=spread,
                 cube_size_px=float(s0), cam_dist_mm=float(cam_dist))
    json.dump(calib, open(out_file, "w"), indent=2)
    log(f"saved {out_file}")
    return calib


if __name__ == "__main__":
    # Real arm
    from config import PORT
    from camera import Camera
    from arm import Arm
    from my_ik import ik
    cam, arm = Camera(), Arm(PORT, ik)
    try:
        run_calibration(cam, arm, lambda k: input(
            f"[{k + 1}/3] Place the cube centred between the open fingers, then press Enter..."))
    finally:
        arm.move_to(*HOME_XYZ)
        arm.close(); cam.release()
