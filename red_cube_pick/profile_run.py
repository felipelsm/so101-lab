# profile_run.py
# Runs one normal pick (same as main.py) and measures where the time goes.
# Nothing in the robot logic changes: the slow parts are wrapped with timers from the outside.
#
#   python red_cube_pick/profile_run.py              # real arm + camera
#   CAMERA_VIEW=1 python red_cube_pick/profile_run.py   # include the cost of the live window
#   python red_cube_pick/profile_run.py --sim         # same thing in the sim (to try the script)
#
# After every log line it prints how the time since the previous line was spent, e.g.
#   [servo 2] err 12.4px -> move dx=-2.1 dy=+0.6 mm
#       took 2.41 s = move 0.52 | wait+settle 1.20 | camera 0.31 | detector 0.38 | ...
# and at the end a table with the totals for the whole run.
#
# Categories
#   move          sending the small interpolated steps (arm._send_smooth)
#   wait+settle   waiting for the joints to arrive (JOINT_TOL_DEG / MOVE_TIMEOUT) + SETTLE_S
#   gripper       open/close commands, including their built-in pause
#   arm.wait      explicit pauses (e.g. a release wait you added in pick.py)
#   camera        grabbing frames (fresh_frame, including the frames it throws away)
#   detector      running the cube detector (YOLO or HSV) on a frame
#   view window   drawing + the extra detector run for CAMERA_VIEW / CAMERA_RECORD
#   other         everything else (Python, IK, printing)
import argparse
import json
import time
from collections import defaultdict

import detector as _detector_pick   # noqa: F401  (makes sure the chosen detector module is loaded)
from config import DETECTOR, HOME_XYZ, CALIB_FILE

# ---------------- timing machinery ----------------
_seg = defaultdict(float)    # time per category since the last log line
_tot = defaultdict(float)    # time per category for the whole run
_cnt = defaultdict(int)      # number of calls per category
_stack = []                  # [category, start, time spent in timed children]
ORDER = ["move", "wait+settle", "gripper", "arm.wait", "camera", "detector", "view window"]
OPAQUE = {"gripper", "view window"}    # time everything inside these as that category


def _timed(fn, cat):
    def wrapper(*a, **k):
        if any(s[0] in OPAQUE for s in _stack) or (_stack and _stack[-1][0] == cat):
            return fn(*a, **k)                         # inside an opaque / same-kind call: one timer
        _stack.append([cat, time.perf_counter(), 0.0])
        try:
            return fn(*a, **k)
        finally:
            c, t0, child = _stack.pop()
            total = time.perf_counter() - t0
            excl = total - child                       # own time, children counted separately
            _seg[c] += excl
            _tot[c] += excl
            _cnt[c] += 1
            if _stack:
                _stack[-1][2] += total
    return wrapper


def _wrap_method(obj, name, cat):
    if hasattr(obj, name):
        setattr(obj, name, _timed(getattr(obj, name), cat))


def instrument_arm(arm):
    _wrap_method(arm, "_send_smooth", "move")
    _wrap_method(arm, "_wait", "wait+settle")
    _wrap_method(arm, "set_gripper", "gripper")
    _wrap_method(arm, "wait", "arm.wait")


def instrument_cam(cam):
    _wrap_method(cam, "fresh_frame", "camera")
    _wrap_method(cam, "_show", "view window")


def instrument_detector():
    # the detector: patch the module-level functions that detect_stable() calls
    import importlib
    mod = importlib.import_module("yolo_detect" if DETECTOR == "yolo" else "detect")
    for fname in ("find_all_cubes", "find_cube"):
        if hasattr(mod, fname):
            setattr(mod, fname, _timed(getattr(mod, fname), "detector"))


_t_last = [None]


def _fmt(d, total):
    parts = [f"{c} {d[c]:.2f}" for c in ORDER if d.get(c, 0) >= 0.005]
    other = total - sum(d.values())
    if other >= 0.005:
        parts.append(f"other {other:.2f}")
    return " | ".join(parts)


def plog(*args):
    now = time.perf_counter()
    print(*args)
    if _t_last[0] is not None:
        took = now - _t_last[0]
        print(f"      took {took:.2f} s = {_fmt(_seg, took)}")
    _seg.clear()
    _t_last[0] = now


def summary(wall):
    print("\n================ time profile ================")
    print(f"{'category':<14}{'total s':>9}{'share':>8}{'calls':>7}{'per call':>10}")
    for c in ORDER:
        if _cnt.get(c):
            print(f"{c:<14}{_tot[c]:>9.2f}{_tot[c] / wall:>8.0%}{_cnt[c]:>7}{_tot[c] / _cnt[c]:>9.3f}s")
    other = wall - sum(_tot.values())
    print(f"{'other':<14}{other:>9.2f}{other / wall:>8.0%}")
    print(f"{'TOTAL':<14}{wall:>9.2f}")
    print("Notes: 'camera' per call / frames: fresh_frame throws away 4 buffered frames each time.\n"
          "       'wait+settle' per call close to MOVE_TIMEOUT + SETTLE_S means the joints never got\n"
          "       within JOINT_TOL_DEG and it waited for the timeout.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="profile a sim run instead of the real arm")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    from main import run

    if a.sim:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parent / "sim"))
        import sim_main
        # build the trial exactly like sim_main.run_trial, but with timers on the arm and camera
        orig_arm, orig_cam = sim_main.SimArm, sim_main.SimCamera

        def arm_factory(*x, **k):
            arm = orig_arm(*x, **k); instrument_arm(arm); return arm

        def cam_factory(*x, **k):
            cam = orig_cam(*x, **k); instrument_cam(cam); return cam

        instrument_detector()
        sim_main.SimArm, sim_main.SimCamera = arm_factory, cam_factory
        t0 = time.perf_counter(); _t_last[0] = t0
        res = sim_main.run_trial(seed=a.seed, log=plog)
        wall = time.perf_counter() - t0
        print(json.dumps({k: res[k] for k in ("success", "attempts", "status")}))
        summary(wall)
        return

    from config import PORT
    from camera import Camera
    from arm import Arm
    from my_ik import ik
    calib = json.load(open(CALIB_FILE))
    cam, arm = Camera(), Arm(PORT, ik)
    instrument_arm(arm); instrument_cam(cam); instrument_detector()
    t0 = time.perf_counter(); _t_last[0] = t0
    try:
        run(arm, cam, calib, log=plog)
    finally:
        wall = time.perf_counter() - t0
        summary(wall)
        arm.move_to(*HOME_XYZ)
        arm.close(); cam.release()


if __name__ == "__main__":
    main()