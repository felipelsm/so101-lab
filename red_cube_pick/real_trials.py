# real_trials.py
# Runs and LOGS repeated real-arm trials for the results table: what the robot thought
# happened (gripper reading) AND what really happened (you answer y/n), time per pick, attempts.
#
#   python red_cube_pick/real_trials.py --mode pick     --n 20 --out trials_pick.jsonl
#   python red_cube_pick/real_trials.py --mode handover --n 20 --out trials_handover.jsonl
#   python red_cube_pick/real_trials.py --summary trials_pick.jsonl trials_handover.jsonl
#
# Before each trial it asks you to put the cube somewhere new (vary spot and rotation; for
# the handover, hold it on a flat palm under the arm when it is watching). The file is
# appended after every trial, so stopping halfway loses nothing.
import argparse
import json
import math
import time
from datetime import datetime


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def summary(files):
    for f in files:
        rows = [json.loads(l) for l in open(f) if l.strip()]
        n = len(rows)
        k = sum(r["truth"] for r in rows)
        lo, hi = wilson(k, n)
        agree = sum(r["truth"] == r["believed"] for r in rows)
        t = sorted(r["seconds"] for r in rows if r["truth"])
        med = t[len(t) // 2] if t else float("nan")
        print(f"{f}: {k}/{n} successful ({k / max(n, 1):.0%}, 95% Wilson {lo:.0%}-{hi:.0%}), "
              f"gripper check right {agree}/{n}, median time of a success {med:.1f} s")
        fails = [r for r in rows if not r["truth"]]
        for r in fails:
            print(f"   trial {r['trial']}: status {r['status']}  {r.get('note', '')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pick", "handover"], default="pick")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--out", default=None)
    ap.add_argument("--summary", nargs="*", default=None)
    a = ap.parse_args()
    if a.summary:
        summary(a.summary)
        return

    from config import PORT, HOME_XYZ, CALIB_FILE, GRIPPER_OPEN, DETECTOR
    from camera import Camera
    from arm import Arm
    from my_ik import ik
    from main import run
    from handover import handover
    out = a.out or f"trials_{a.mode}_{datetime.now():%Y%m%d_%H%M}.jsonl"
    calib = json.load(open(CALIB_FILE))
    cam, arm = Camera(), Arm(PORT, ik)
    try:
        arm.move_to(*HOME_XYZ)
        for i in range(1, a.n + 1):
            msg = ("put the cube somewhere NEW on the table (spot + rotation)" if a.mode == "pick"
                   else "get ready to hold the cube on a flat palm under the arm")
            if input(f"\n[{i}/{a.n}] {msg}, then Enter (q = stop): ").strip().lower() == "q":
                break
            log_lines = []
            log = lambda *x: (print(*x), log_lines.append(" ".join(map(str, x))))  # noqa: E731
            t0 = time.time()
            res = run(arm, cam, calib, log=log) if a.mode == "pick" else handover(arm, cam, calib, log=log)
            secs = time.time() - t0
            truth = input("Is the cube really in the gripper? y/n: ").strip().lower() == "y"
            note = input("Note (optional, e.g. 'grabbed corner'): ").strip()
            row = dict(trial=i, mode=a.mode, detector=DETECTOR, time=datetime.now().isoformat(timespec="seconds"),
                       believed=bool(res["success"]), truth=truth, seconds=round(secs, 1),
                       attempts=res.get("attempts"), status=res.get("status"),
                       heights_mm=res.get("heights_mm"), note=note, log=log_lines)
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            input("Take the cube out of the gripper (it opens when you press Enter): ")
            arm.set_gripper(GRIPPER_OPEN)
            arm.move_to(*HOME_XYZ)
    finally:
        arm.close()
        cam.release()
    summary([out])


if __name__ == "__main__":
    main()
