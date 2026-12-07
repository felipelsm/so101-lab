# sim_main.py
# One full run of main.run() in the sim: random red cube placement, distractors, search ->
# servo -> pick -> verify. Success is also checked against MuJoCo's ground truth (is the cube
# actually off the table?), which is something you can't do on the real arm.
#   python red_cube_pick/sim/sim_main.py --seed 3 --video run.mp4 [--hard]
#   CUBE_DETECTOR=hsv python red_cube_pick/sim/sim_main.py ...   (run the HSV baseline instead)
import argparse
import json

from sim_core import SimWorld, SimCamera, SimArm, HERE   # first: picks the GL backend
import numpy as np
import mujoco
from sim_world import set_free_body, body_pos
from my_ik import ik
from main import run
from config import HOME_XYZ, LOOK_Z, DETECTOR, SIM_LENS

# one calibration per detector (and per lens, since the lens moves where the cube shows up)
SIM_CALIB = HERE / f"sim_calib_{DETECTOR}{'_lens' if SIM_LENS else ''}.json"


def scatter_objects(w, rng, max_yaw=45.0, hard=False):
    """Red cube somewhere in the reachable area with a random yaw; distractors >= 7 cm away.
    hard=True also puts a red puck (a bit bigger than the cube) and a red ball nearby: red
    things that are NOT cubes. The HSV filter accepts both (round blobs pass fill/aspect)."""
    placed = []

    def put(name, x_rng, y_rng, yaw=True, gap=0.07):
        for _ in range(500):
            xy = np.array([rng.uniform(*x_rng), rng.uniform(*y_rng)])
            if all(np.linalg.norm(xy - p) > gap for p in placed):
                set_free_body(w.m, w.d, name, xy, rng.uniform(-max_yaw, max_yaw) if yaw else 0)
                placed.append(xy)
                return xy
        raise RuntimeError("could not place " + name)

    red = put("red_cube", (0.15, 0.25), (-0.07, 0.07))
    put("blue_cube", (0.12, 0.28), (-0.12, 0.12))
    put("orange_cube", (0.12, 0.28), (-0.12, 0.12))
    if hard:
        g = w.m.geom("red_puck_geom").id
        w.m.geom_size[g, :2] = [0.025, 0.004]          # 50 mm red disc, like a coaster
        w.m.geom_rbound[g] = np.hypot(0.025, 0.004)
        put("red_puck", (0.14, 0.26), (-0.10, 0.10), yaw=False, gap=0.055)
        put("red_ball", (0.14, 0.26), (-0.10, 0.10), yaw=False, gap=0.05)
    mujoco.mj_forward(w.m, w.d)
    return red


def run_trial(seed=0, video=None, pixel_noise=0.0, max_yaw=45.0, hard=False, log=print):
    calib = json.load(open(SIM_CALIB))
    rng = np.random.default_rng(seed)
    w = SimWorld(distractors=True, video_path=video, fps=15, extras=hard)
    w.target_px = calib["grasp_px"]
    red_xy = scatter_objects(w, rng, max_yaw, hard)
    arm = SimArm(w, ik, start_xyz=(HOME_XYZ[0], HOME_XYZ[1], LOOK_Z))
    cam = SimCamera(w, pixel_noise=pixel_noise, seed=seed)
    w.step(0.3)                                  # let the cubes settle on the table
    w.caption = f"seed {seed}"
    log(f"red cube placed at x={red_xy[0]*1000:.0f} y={red_xy[1]*1000:.0f} mm")
    res = run(arm, cam, calib, log=log)
    w.step(1.0)                                  # hold for a second: does it stay in the gripper?
    cube_z = float(body_pos(w.m, w.d, "red_cube")[2])
    if hard:
        lifted = [n for n in ("red_puck", "red_ball") if body_pos(w.m, w.d, n)[2] > 0.03]
        res.update(grabbed_wrong_object=lifted)
    res.update(detector=DETECTOR, seed=seed, red_xy_mm=(red_xy * 1000).round(1).tolist(),
               cube_z_mm=round(cube_z * 1000, 1), gt_lifted=cube_z > 0.025,
               gripper_reading=round(arm.gripper_pos(), 1), sim_time_s=round(w.d.time, 1))
    w.close()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--noise", type=float, default=0.0, help="pixel noise std (0-255 units)")
    ap.add_argument("--max-yaw", type=float, default=45.0, help="cube rotation range, +/- deg")
    ap.add_argument("--hard", action="store_true", help="add a red puck and red ball near the cube")
    a = ap.parse_args()
    r = run_trial(a.seed, a.video, a.noise, a.max_yaw, a.hard)
    print(json.dumps(r, indent=2))
