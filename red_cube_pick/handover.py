# handover.py
# Human-to-robot handover: the arm waits looking down at the handover spot, a person brings
# the cube in on a flat palm and holds it still, the arm centres on it, grabs it, waits for
# the person to let go, and lifts it away.
#
#   WATCH    track the cube every frame; "offered" = seen in every frame of the last HOLD_S
#            seconds with its centre staying within STILL_RADIUS_PX of the average
#            (one noisy frame doesn't reset it). Uses YOUR tracker once it exists.
#   CENTRE   servo.py (and align.py), same as the table pick
#   HEIGHT   how high the palm holds it, from the cube's apparent size once centred:
#              camera distance D = D0 * s0 / s   ->   height h = D0 - D = D0 * (1 - s0 / s)
#            s0, D0 = size and distance of the cube on the table, measured by calibrate.py
#   CHECK    look once more; if the cube moved more than MOVED_ABORT_PX, start over
#   PICK     pick.py with the grasp height raised by h, waiting RELEASE_WAIT_S after closing
#
# Limitation from the IK: the gripper always points straight down and can't go above ~80 mm,
# so the palm has to be near table level (h <= HANDOVER_MAX_H_MM, about 15 mm). A mid-air
# handover needs an IK target with a tilted wrist / horizontal approach.
#
#   python red_cube_pick/handover.py            (real arm; sim: sim/sim_handover.py)
import json

import numpy as np

from config import (LOOK_Z, GRIPPER_OPEN, HANDOVER_XY, HANDOVER_TRACKER, STILL_RADIUS_PX,
                    HOLD_S, HANDOVER_MAX_H_MM, RELEASE_WAIT_S, MOVED_ABORT_PX, ALIGN_WRIST,
                    CALIB_FILE)
import detector
from servo import center_on_cube
from align import align_wrist
from pick import pick

CAM_FPS = 30


class _SingleCubeMotion:
    """Stand-in until your tracker exists: follows the single most confident cube and measures
    how far its centre moved since the previous frame. No ids, no association, one cube only."""

    def __init__(self):
        self.prev = None

    def step(self, dets):
        if not dets:
            self.prev = None
            return None, None
        d = max(dets, key=lambda x: x.get("conf", x["area"]))
        speed = None if self.prev is None else float(np.hypot(d["u"] - self.prev[0], d["v"] - self.prev[1]))
        self.prev = (d["u"], d["v"])
        return d, speed


class _TrackerMotion:
    """Uses your tracker: the confirmed track nearest the grasp pixel, speed from its vx, vy."""

    def __init__(self, tracker, target_px):
        from tracking.interface import Detection
        self.Det = Detection
        self.t = tracker
        self.target = target_px

    def step(self, dets, frame=None):
        tracks = self.t.update([self.Det(*d["box"], score=d.get("conf", 1.0), angle=d.get("angle", 0.0))
                                for d in dets], frame=frame)
        if not tracks:
            return None, None
        tr = min(tracks, key=lambda t: np.hypot(t.center[0] - self.target[0], t.center[1] - self.target[1]))
        w, h = tr.x2 - tr.x1, tr.y2 - tr.y1
        d = dict(u=tr.center[0], v=tr.center[1], area=w * h, angle=0.0, track_id=tr.id)
        speed = None if tr.vx is None else float(np.hypot(tr.vx, tr.vy))
        return d, speed


def make_motion(calib, log=print):
    try:
        from tracking.interface import make_tracker
        tr = make_tracker(HANDOVER_TRACKER)
        tr.update([])                          # raises NotImplementedError if it's still a stub
        tr.reset()
        log(f"[watch] using tracker '{HANDOVER_TRACKER}'")
        return _TrackerMotion(tr, calib["grasp_px"])
    except NotImplementedError:
        log("[watch] tracker not written yet - using the single-cube motion check")
        return _SingleCubeMotion()


def watch_for_offer(cam, calib, timeout_s=60.0, log=print):
    from collections import deque
    motion = make_motion(calib, log)
    need = int(round(HOLD_S * CAM_FPS))
    recent, last_print = deque(maxlen=need), 0
    for k in range(int(timeout_s * CAM_FPS)):
        frame = cam.fresh_frame(flush=0)
        dets = detector.find_all_cubes(frame)
        if isinstance(motion, _TrackerMotion):
            d, speed = motion.step(dets, frame)
        else:
            d, speed = motion.step(dets)
        if d is None:
            recent.clear()                      # lost it: start counting again
            continue
        recent.append((d["u"], d["v"]))
        if len(recent) == need:
            pts = np.array(recent)
            spread = float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).max())
            if spread < STILL_RADIUS_PX:
                log(f"[watch] cube held within {spread:.1f} px for {HOLD_S:.1f} s at "
                    f"({d['u']:.0f}, {d['v']:.0f}) -> offered")
                return d
        if speed is None:
            continue
        if k - last_print >= CAM_FPS:
            log(f"[watch] cube at ({d['u']:.0f}, {d['v']:.0f}), speed {speed:.1f} px/frame")
            last_print = k
    return None


def estimate_height(calib, cam):
    det = detector.detect_stable(cam, n=7)
    if det is None:
        return None
    s = float(np.sqrt(det["area"]))
    return calib["cam_dist_mm"] * (1 - calib["cube_size_px"] / s)


def handover(arm, cam, calib, attempts=3, log=print):
    if "cam_dist_mm" not in calib or not np.isfinite(calib["cam_dist_mm"]):
        raise SystemExit("calibration has no camera distance - re-run calibrate.py")
    result = dict(success=False, attempts=0, heights_mm=[], status=[])
    for attempt in range(1, attempts + 1):
        result["attempts"] = attempt
        log(f"=== handover attempt {attempt} ===")
        arm.roll = 0.0
        arm.move_to(HANDOVER_XY[0], HANDOVER_XY[1], LOOK_Z)
        arm.set_gripper(GRIPPER_OPEN)
        if watch_for_offer(cam, calib, log=log) is None:
            result["status"].append("no_offer")
            break
        status, _, _ = center_on_cube(arm, cam, calib, log)
        if status == "centered" and ALIGN_WRIST and align_wrist(arm, cam, log):
            status, _, _ = center_on_cube(arm, cam, calib, log)
        if status != "centered":
            result["status"].append(status); continue
        # measure the height only now: centred, the cube is seen from the same spot as in
        # calibration, so its size changes only because of its height
        h = estimate_height(calib, cam)
        if h is None:
            result["status"].append("lost"); continue
        result["heights_mm"].append(round(h, 1))
        log(f"[height] cube is about {h:.1f} mm above the table")
        if h > HANDOVER_MAX_H_MM:
            log(f"[height] too high (max {HANDOVER_MAX_H_MM} mm) - lower your hand")
            result["status"].append("too_high"); continue
        h = max(h, 0.0)
        last = detector.detect_stable(cam, n=3)
        if last is None or np.hypot(last["u"] - calib["grasp_px"][0], last["v"] - calib["grasp_px"][1]) > MOVED_ABORT_PX:
            log("[check] cube moved before the descent - starting over")
            result["status"].append("moved"); continue
        if pick(arm, calib, log, z_offset=h, release_wait=RELEASE_WAIT_S):
            result["status"].append("ok")
            result["success"] = True
            log("HANDOVER DONE")
            break
        result["status"].append("grasp_failed")
    return result


if __name__ == "__main__":
    from config import PORT, HOME_XYZ
    from camera import Camera
    from arm import Arm
    from my_ik import ik
    calib = json.load(open(CALIB_FILE))      # same file calibrate.py writes / main.py reads
    cam, arm = Camera(), Arm(PORT, ik)
    try:
        print(handover(arm, cam, calib))
    finally:
        arm.move_to(*HOME_XYZ)
        arm.close()
        cam.release()
