# loop_pick.py
# Endless pick loop: find a cube, pick it, then either put it down or THROW it, and start over.
#
#   python red_cube_pick/loop_pick.py              # real arm, runs until Ctrl+C
#   python red_cube_pick/loop_pick.py --n 5        # stop after 5 picks
#   python red_cube_pick/loop_pick.py --sim --n 6 --video loop.mp4   # try it in the sim first
#
# Each cycle:
#   1. main.run(): search -> centre -> align -> pick (exactly the normal pick)
#   2. with probability THROW_CHANCE: throw the cube, otherwise put it down at a random spot from DROP_SPOTS
#   3. if no cube is found anywhere: wait NO_CUBE_WAIT_S and search again (put a cube back)
#
# The throw: a SIDEWAYS swing, like a discus / sling (joint space, not IK, because the IK
# can't go above ~80 mm):
#   wind-up  : move slowly (normal speed limit) to the throw pose THROW_ARM (arm stretched out,
#              high above the table) turned to THROW_PAN_START
#   swing    : only shoulder_pan moves, THROW_PAN_START -> THROW_PAN_END in THROW_TIME_S. The
#              cube moves on a circle around the base, fastest in the middle of the swing.
#   release  : the gripper opens THROW_RELEASE_AT of the way through the swing, WHILE the arm
#              is moving at full speed, so the cube leaves along the tangent of the circle
#              (straight sideways at the moment it's let go)
#   recover  : the swing slows to a stop by itself (cubic profile), then slowly back to HOME
# Speed at release ~ (pan angular speed) x (reach). A stretched-out arm (~0.34 m) and a short
# THROW_TIME_S give a faster throw; the servos top out around 250-300 deg/s.
# All numbers are in config.py. Start slow (THROW_TIME_S = 0.8) and clear the area the cube
# can fly into: with pan going from - to +, it flies toward the +y side at release.
import argparse
import json
import random
import time

import config as C
from main import run

# defaults, used if these lines are not in your config.py yet
THROW_CHANCE = getattr(C, "THROW_CHANCE", 0.3)
DROP_SPOTS = getattr(C, "DROP_SPOTS", [(166, 59), (166, -59), (161, 146), (161, -146),
                                       (83, 164), (83, -164)])
DROP_ABOVE_MM = getattr(C, "DROP_ABOVE_MM", 10.0)
THROW_ARM = getattr(C, "THROW_ARM", dict(shoulder_lift=-20.0, elbow_flex=10.0, wrist_flex=30.0))
THROW_PAN_START = getattr(C, "THROW_PAN_START", -60.0)
THROW_PAN_END = getattr(C, "THROW_PAN_END", 60.0)
THROW_TIME_S = getattr(C, "THROW_TIME_S", 0.5)
THROW_RELEASE_AT = getattr(C, "THROW_RELEASE_AT", 0.45)
NO_CUBE_WAIT_S = getattr(C, "NO_CUBE_WAIT_S", 3.0)

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def put_down(arm, calib, log=print):
    """Carry the cube to a random spot from DROP_SPOTS, lower it until it almost touches the
    table, open, go back up."""
    x, y = random.choice(DROP_SPOTS)
    z_release = calib["grasp_z"] + DROP_ABOVE_MM
    arm.move_to(x, y, C.LOOK_Z)
    arm.move_to(x, y, z_release)
    arm.set_gripper(C.GRIPPER_OPEN)
    arm.move_to(x, y, C.LOOK_Z)
    log(f"[drop] put the cube down at ({x:.0f}, {y:.0f})")


def throw(arm, log=print):
    """Sideways sling throw: wind up turned to one side, swing shoulder_pan across fast, open the
    gripper mid-swing so the cube flies off along the tangent, then return to HOME."""
    grip_closed = arm.grip
    start = {"shoulder_pan": THROW_PAN_START, "wrist_roll": 0.0, **THROW_ARM}
    log(f"[throw] wind-up at pan {THROW_PAN_START:+.0f} deg")
    arm._send_smooth(start, grip_closed)        # normal, speed-limited move into position
    arm._wait(start)
    steps = max(2, round(THROW_TIME_S / C.STEP_DT))
    released = False
    for k in range(1, steps + 1):
        s = k / steps
        s = 3 * s ** 2 - 2 * s ** 3              # cubic: starts and stops gently, fastest mid-swing
        q = dict(start, shoulder_pan=THROW_PAN_START + s * (THROW_PAN_END - THROW_PAN_START))
        if not released and k / steps >= THROW_RELEASE_AT:
            released = True                      # let go while moving: cube leaves on the tangent
        arm._send(q, C.GRIPPER_OPEN if released else grip_closed)
        arm.wait(C.STEP_DT)
    arm.grip = C.GRIPPER_OPEN
    arm.wait(0.5)                                # let the arm stop swinging
    peak = 1.5 * abs(THROW_PAN_END - THROW_PAN_START) / THROW_TIME_S
    log(f"[throw] released at {THROW_RELEASE_AT:.0%} of the swing (peak pan speed ~{peak:.0f} deg/s)")
    arm.roll = 0.0
    arm.move_to(*C.HOME_XYZ)                     # slow, back to the normal workspace


def cycle(arm, cam, calib, log=print):
    """One search+pick, then drop or throw. Returns 'thrown', 'dropped', 'missed' or 'no_cube'."""
    res = run(arm, cam, calib, log=log)
    if not res["success"]:
        arm.set_gripper(C.GRIPPER_OPEN)
        return "no_cube" if "not_found" in res["status"] else "missed"
    if random.random() < THROW_CHANCE:
        throw(arm, log)
        return "thrown"
    put_down(arm, calib, log)
    return "dropped"


def loop(arm, cam, calib, n=None, log=print, on_no_cube=None):
    stats = dict(thrown=0, dropped=0, missed=0, no_cube=0)
    picks = 0
    while n is None or picks < n:
        out = cycle(arm, cam, calib, log)
        stats[out] += 1
        if out in ("thrown", "dropped"):
            picks += 1
        log(f"--- {out}   (picked {picks}: thrown {stats['thrown']}, dropped {stats['dropped']}; "
            f"missed {stats['missed']}, nothing found {stats['no_cube']})")
        if out == "no_cube":
            if on_no_cube:
                on_no_cube()
            else:
                log(f"[loop] no cube anywhere - put one back, searching again in {NO_CUBE_WAIT_S:.0f} s")
                arm.wait(NO_CUBE_WAIT_S)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="stop after this many picks (default: forever)")
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None, help="sim only: save the run as a video")
    a = ap.parse_args()
    random.seed(a.seed if a.sim else None)

    if a.sim:
        import sys
        from pathlib import Path
        import numpy as np
        sys.path.insert(0, str(Path(__file__).resolve().parent / "sim"))
        import sim_main
        from sim_core import SimWorld, SimCamera, SimArm
        from sim_world import body_pos
        from my_ik import ik
        calib = json.load(open(sim_main.SIM_CALIB))
        rng = np.random.default_rng(a.seed)
        w = SimWorld(distractors=True, video_path=a.video, fps=15)
        w.target_px = calib["grasp_px"]
        sim_main.scatter_objects(w, rng)
        arm = SimArm(w, ik, start_xyz=C.HOME_XYZ)
        cam = SimCamera(w, seed=a.seed)
        w.step(0.3)

        def respawn():                           # the cube flew away: "a person puts it back"
            p = body_pos(w.m, w.d, "red_cube")
            print(f"[sim] cube ended at ({p[0]*1000:.0f}, {p[1]*1000:.0f}, {p[2]*1000:.0f}) mm - putting it back")
            xy = np.array([rng.uniform(0.15, 0.25), rng.uniform(-0.07, 0.07)])
            sim_main.set_free_body(w.m, w.d, "red_cube", xy, rng.uniform(-45, 45))
            w.step(0.3)

        try:
            print(loop(arm, cam, calib, n=a.n or 6, on_no_cube=respawn))
        finally:
            w.close()
        return

    from camera import Camera
    from arm import Arm
    from my_ik import ik
    calib = json.load(open(C.CALIB_FILE))
    cam, arm = Camera(), Arm(C.PORT, ik)
    t0 = time.time()
    try:
        stats = loop(arm, cam, calib, n=a.n)
        print(stats)
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        print(f"ran {time.time() - t0:.0f} s")
        arm.set_gripper(C.GRIPPER_OPEN)
        arm.move_to(*C.HOME_XYZ)
        arm.close(); cam.release()


if __name__ == "__main__":
    main()