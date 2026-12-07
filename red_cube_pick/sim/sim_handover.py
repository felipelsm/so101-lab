# sim_handover.py
# Handover in the sim: a flat palm (kinematic slab) brings the red cube in from the side,
# holds it still with a little hand tremor, and lets go (drops away) once the gripper has
# closed. Runs handover.handover() unchanged, then checks MuJoCo's ground truth.
#
#   python red_cube_pick/sim/sim_handover.py --seed 0 [--video handover.mp4]
#   python red_cube_pick/sim/sim_handover.py --trials 10
import argparse
import json

from sim_core import SimWorld, SimCamera, SimArm, HERE   # first: picks the GL backend
import numpy as np
import mujoco
from sim_world import set_free_body, body_pos, CUBE_SIZE
from my_ik import ik
from handover import handover
from config import LOOK_Z, HANDOVER_XY, GRIPPER_CLOSED, DETECTOR, SIM_LENS

SIM_CALIB = HERE / f"sim_calib_{DETECTOR}{'_lens' if SIM_LENS else ''}.json"


def run(seed, video=None, log=print):
    calib = json.load(open(SIM_CALIB))
    rng = np.random.default_rng(seed)
    w = SimWorld(distractors=True, extras=True, video_path=video, fps=15)
    w.target_px = calib["grasp_px"]
    m, d = w.m, w.d
    for k, n in enumerate(["red_cube_2", "red_cube_3", "red_puck", "red_ball", "red_bar", "green_cube"]):
        set_free_body(m, d, n, (1.5 + 0.1 * k, 0.9))
    set_free_body(m, d, "blue_cube", (0.13, 0.15))
    set_free_body(m, d, "orange_cube", (0.14, -0.16))
    arm = SimArm(w, ik, start_xyz=(HANDOVER_XY[0], HANDOVER_XY[1], LOOK_Z))
    cam = SimCamera(w, pixel_noise=3.0, seed=seed)

    h = rng.uniform(0.004, 0.012)                       # palm top height above the table (m)
    jaw = np.array([HANDOVER_XY[0] + 11, HANDOVER_XY[1]]) / 1000
    start = np.array([jaw[0], jaw[1] - 0.20])
    goal = jaw + rng.uniform(-0.025, 0.025, 2)
    yaw = rng.uniform(-35, 35)
    t_in, t_arrive = 1.0, 3.0
    state = dict(release_t=None)
    pid = m.body("palm").mocapid[0]
    eq = m.equality("palm_hold").id

    def palm_xy_z(t):
        if t < t_in:
            p = start
        elif t < t_arrive:
            s = (t - t_in) / (t_arrive - t_in)
            p = start + (goal - start) * s * s * (3 - 2 * s)
        else:
            p = goal + 0.001 * np.array([np.sin(7 * t), np.sin(5 * t + 1)])   # ~1 mm tremor
        z = h - 0.004
        if state["release_t"] is not None and t > state["release_t"]:
            dt = t - state["release_t"]
            z -= min(0.03, 0.06 * dt)                   # hand drops away...
            p = p + np.array([0, -min(0.15, 0.2 * dt)])  # ...and pulls back
        return p, z

    def before_step(world):
        t = world.d.time
        if state["release_t"] is None and arm.grip <= GRIPPER_CLOSED + 1e-6 and t > t_arrive:
            state["release_t"] = t + 0.6                # lets go ~0.6 s after the gripper closes
        if state["release_t"] is not None and t > state["release_t"]:
            world.d.eq_active[eq] = 0                   # fingers open: the palm no longer holds it
        p, z = palm_xy_z(t)
        world.d.mocap_pos[pid] = [p[0], p[1], z]

    p0, z0 = palm_xy_z(0)
    d.mocap_pos[pid] = [p0[0], p0[1], z0]
    set_free_body(m, d, "red_cube", p0, yaw, z=z0 + 0.004 + CUBE_SIZE / 2 + 0.0005)
    # weld: cube pose relative to the palm = (0, 0, top + half cube), rotated by yaw
    a = np.radians(yaw) / 2
    m.eq_data[eq, 0:3] = 0                              # anchor at the cube centre
    m.eq_data[eq, 3:10] = [0, 0, 0.004 + CUBE_SIZE / 2 + 0.0005, np.cos(a), 0, 0, np.sin(a)]
    d.eq_active[eq] = 1
    mujoco.mj_forward(m, d)
    w.before_step = before_step
    w.caption = f"handover seed {seed}"
    log(f"palm height {h * 1000:.1f} mm, cube yaw {yaw:.0f} deg")
    res = handover(arm, cam, calib, log=log)
    w.step(1.0)
    cz = float(body_pos(m, d, "red_cube")[2])
    res.update(seed=seed, true_palm_mm=round(h * 1000, 1), cube_z_mm=round(cz * 1000, 1),
               gt_lifted=cz > h + 0.03, sim_time_s=round(d.time, 1))
    w.close()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=0, help="run this many seeds and summarise")
    ap.add_argument("--video", default=None)
    a = ap.parse_args()
    if a.trials:
        from sim_trials import wilson
        rows = []
        for s in range(a.seed, a.seed + a.trials):
            r = run(s, log=lambda *_: None)
            rows.append(r)
            print(f"seed {s}: truth={r['gt_lifted']} believed={r['success']} palm {r['true_palm_mm']} mm "
                  f"estimated {r['heights_mm']} status {r['status']}", flush=True)
        k = sum(r["gt_lifted"] for r in rows)
        lo, hi = wilson(k, len(rows))
        err = [abs(r["heights_mm"][-1] - r["true_palm_mm"]) for r in rows if r["heights_mm"]]
        print(f"\n{k}/{len(rows)} handovers (95% Wilson {lo:.0%}-{hi:.0%}); "
              f"median height error {np.median(err):.1f} mm")
    else:
        print(json.dumps(run(a.seed, a.video), indent=2))
