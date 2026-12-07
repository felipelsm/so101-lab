# main.py
# SEARCH -> CENTER -> PICK -> VERIFY, up to 3 attempts. run() takes cam and arm objects,
# so the sim (sim/sim_main.py) and the real arm (this file's __main__) share the logic.
import json
from config import LOOK_Z, HOME_XYZ, SEARCH_XY, GRIPPER_OPEN, CALIB_FILE, ALIGN_WRIST
from detector import detect_stable
from servo import center_on_cube
from pick import pick
from align import align_wrist


def search(arm, cam, log=print):
    for (x, y) in SEARCH_XY:
        arm.move_to(x, y, LOOK_Z)
        if detect_stable(cam) is not None:
            log(f"[search] cube seen from look pose ({x}, {y})")
            return True
    return False


def run(arm, cam, calib, attempts=3, log=print):
    """Returns a dict describing what happened (used by the sim trials)."""
    if abs(calib["look_z"] - LOOK_Z) > 1e-6:
        raise SystemExit("LOOK_Z changed since calibration - re-run calibration")
    result = dict(success=False, attempts=0, servo_iters=[], status=[])
    arm.move_to(*HOME_XYZ)
    arm.set_gripper(GRIPPER_OPEN)
    for attempt in range(1, attempts + 1):
        result["attempts"] = attempt
        log(f"=== attempt {attempt} ===")
        arm.roll = 0.0                          # search/centre with the wrist at its IK default
        if not search(arm, cam, log):
            log("[search] no cube anywhere - stopping")
            result["status"].append("not_found")
            break
        status, _, hist = center_on_cube(arm, cam, calib, log)
        result["servo_iters"].append(len(hist))
        result["status"].append(status)
        if status != "centered":
            log(f"[servo] {status} - retrying")
            continue
        if ALIGN_WRIST and align_wrist(arm, cam, log):
            status, _, hist = center_on_cube(arm, cam, calib, log)   # re-centre after turning
            result["servo_iters"][-1] += len(hist)
            if status != "centered":
                log(f"[servo] {status} after aligning - retrying")
                result["status"][-1] = status + "_after_align"
                continue
        if pick(arm, calib, log):
            log("SUCCESS")
            result["success"] = True
            break
        result["status"][-1] = "grasp_failed"
        arm.set_gripper(GRIPPER_OPEN)
    return result


if __name__ == "__main__":
    from config import PORT
    from camera import Camera
    from arm import Arm
    from my_ik import ik
    calib = json.load(open(CALIB_FILE))
    cam, arm = Camera(), Arm(PORT, ik)
    try:
        run(arm, cam, calib)
    finally:
        arm.move_to(*HOME_XYZ)
        arm.set_gripper(GRIPPER_OPEN, wait=0.8)
        arm.close(); cam.release()
