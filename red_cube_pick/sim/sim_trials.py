# sim_trials.py
# Runs many randomized pick attempts and reports the success rate with a Wilson 95% interval
# (the guidance's point: "18/20" alone hides how uncertain that number is).
#   python red_cube_pick/sim/sim_trials.py --n 20 --max-yaw 45 --noise 4 [--hard]
#   CUBE_DETECTOR=hsv python red_cube_pick/sim/sim_trials.py ...   (HSV baseline)
import argparse
import json
import math

from sim_main import run_trial


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--start", type=int, default=100, help="first seed")
    ap.add_argument("--max-yaw", type=float, default=45.0)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--hard", action="store_true", help="red puck + red ball near the cube")
    ap.add_argument("--out", default=None, help="save every trial as JSON lines")
    a = ap.parse_args()

    rows = []
    for s in range(a.start, a.start + a.n):
        r = run_trial(s, pixel_noise=a.noise, max_yaw=a.max_yaw, hard=a.hard, log=lambda *_: None)
        rows.append(r)
        # 'success' is what the robot believes (gripper reading); 'gt_lifted' is the truth
        print(f"seed {s:4d}  cube at {r['red_xy_mm']}  success={r['success']!s:5}  "
              f"truth={r['gt_lifted']!s:5}  attempts={r['attempts']}  servo_iters={r['servo_iters']}  "
              f"status={r['status']}" + (f"  wrong_object={r['grabbed_wrong_object']}" if a.hard else ""),
              flush=True)
    k = sum(r["gt_lifted"] for r in rows)
    lie = sum(r["success"] != r["gt_lifted"] for r in rows)
    lo, hi = wilson(k, len(rows))
    print(f"\n{k}/{len(rows)} picked (ground truth), 95% Wilson interval {lo:.0%} - {hi:.0%}")
    print(f"gripper check disagreed with ground truth on {lie} trial(s)")
    if a.hard:
        print(f"grabbed a red non-cube instead: {sum(bool(r['grabbed_wrong_object']) for r in rows)} trial(s)")
    if a.out:
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
