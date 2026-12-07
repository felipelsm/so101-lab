# tracking/ablate.py
# Runs one tracker with each setting changed one at a time and scores every run, so the
# report's ablation table is one command:
#
#   python -m tracking.ablate --tracker sort --seqs sim_mot/*/ --dets det_yolo.txt \
#       --vary use_kalman=True,False --vary max_age=1,3,5,10 --vary iou_threshold=0.1,0.3,0.5 \
#       --min-scores 0.25,0.5,0.7
#
# Each --vary is changed alone (others at their defaults) - a one-factor-at-a-time ablation.
# --min-scores repeats the default tracker with detections thresholded at each score
# (what a stricter / looser detector does to tracking).
# --dets-list det_yolo.txt,det_hsv.txt compares detectors with the same tracker.
import argparse
import glob
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking.interface import make_tracker  # noqa: E402
from tracking.run_tracker import run_sequence, parse_params  # noqa: E402
from tracking.mot_io import write_results  # noqa: E402
from tracking.evaluate import evaluate, table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracker", default="sort")
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--dets", default="det_yolo.txt")
    ap.add_argument("--dets-list", default=None)
    ap.add_argument("--vary", action="append", default=[], help="name=v1,v2,...")
    ap.add_argument("--min-scores", default=None)
    ap.add_argument("--half", default="all", choices=["all", "first", "second"])
    ap.add_argument("--min-vis", type=float, default=0.0)
    ap.add_argument("--out", default="results/ablation")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    seqs = [p for s in a.seqs for p in sorted(glob.glob(s)) if Path(p).is_dir()]

    runs = [("default", {}, a.dets, -1e9)]
    for v in a.vary:
        name, vals = v.split("=", 1)
        for val in vals.split(","):
            p = parse_params([f"{name}={val}"])
            runs.append((f"{name}={val}", p, a.dets, -1e9))
    if a.min_scores:
        for s in a.min_scores.split(","):
            runs.append((f"min_score={s}", {}, a.dets, float(s)))
    if a.dets_list:
        for d in a.dets_list.split(","):
            runs.append((f"dets={d}", {}, d, -1e9))

    dirs = []
    for label, params, dets, ms in runs:
        tr = make_tracker(a.tracker, **params)
        d = Path(a.out) / f"{a.tracker}__{label}"
        for seq in seqs:
            res, _ = run_sequence(tr, seq, dets, a.half, ms, need_frames=(a.tracker == "colorlk"))
            write_results(d / f"{Path(seq).name}.txt", res)
        dirs.append(str(d))
        print(f"ran {label}")
    rows, _ = evaluate(dirs, seqs, a.half, a.min_vis)
    print(table(rows))
    if a.csv:
        import pandas as pd
        pd.DataFrame({n: r for n, r in rows}).T.to_csv(a.csv)
        print("saved", a.csv)


if __name__ == "__main__":
    main()
