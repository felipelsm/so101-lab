# sim_calibrate.py
# Runs calibrate.run_calibration() in the sim. The only difference from the real arm is who
# places the cube in Step A: here place_cube_between_fingers() does what you'd do by hand.
#   python red_cube_pick/sim/sim_calibrate.py [--video calib.mp4]
import argparse
import json

from sim_core import SimWorld, SimCamera, SimArm, place_cube_between_fingers, HERE
from sim_world import set_free_body
import mujoco
from my_ik import ik
from calibrate import run_calibration
from config import HOME_XYZ, LOOK_Z, DETECTOR, SIM_LENS

# one calibration per detector (and per lens, since the lens moves where the cube shows up)
SIM_CALIB = HERE / f"sim_calib_{DETECTOR}{'_lens' if SIM_LENS else ''}.json"


def calibrate(video=None, log=print):
    w = SimWorld(distractors=True, video_path=video)
    # distractors parked well away from the calibration spot
    set_free_body(w.m, w.d, "blue_cube", (0.12, -0.15))
    set_free_body(w.m, w.d, "orange_cube", (0.12, 0.17))
    set_free_body(w.m, w.d, "red_cube", (0.32, 0.20))
    mujoco.mj_forward(w.m, w.d)
    arm = SimArm(w, ik, start_xyz=(HOME_XYZ[0], HOME_XYZ[1], LOOK_Z))
    cam = SimCamera(w)
    w.caption = "calibration"
    calib = run_calibration(cam, arm, lambda k: place_cube_between_fingers(w),
                            log=log, out_file=str(SIM_CALIB))
    w.close()
    return calib


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None)
    a = ap.parse_args()
    c = calibrate(a.video)
    print(json.dumps(c, indent=2))
