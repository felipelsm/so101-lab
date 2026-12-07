# tracking/evaluate.py
# Scores tracker result files against ground truth with py-motmetrics (pip install motmetrics):
#   MOTA   1 - (misses + false positives + id switches) / ground-truth boxes
#   IDF1   how well ids are kept over time (F1 of identity-matched boxes)
#   IDs    id switches        Frag  times a track is interrupted
#   MT/ML  objects tracked for >80% / <20% of their life
#   MOTP   average (1 - IoU) of matched boxes (lower = tighter boxes)
#
#   python -m tracking.evaluate --results results/sort_det_yolo results/nearest_det_yolo \
#                               --seqs sim_mot/*/ [--half second] [--min-vis 0.25] [--switches]
#
# One row per results folder (all sequences combined), plus --per-seq for a row per sequence.
# --switches lists the frames where each id switch happens: go look at those in visualize.py,
# they are your failure cases for the report.
# Note: MOT17 numbers here use the standard pedestrian filter but not every detail of the
# official devkit (TrackEval). Report them as "our evaluation", or run TrackEval on the same
# result files if you need leaderboard-comparable numbers (and HOTA).
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

# py-motmetrics 1.4 still calls np.asfarray, which NumPy 2 removed. Put it back.
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking.mot_io import seq_info, read_gt, read_results  # noqa: E402
from tracking.run_tracker import frame_range, is_mot17  # noqa: E402

METRICS = ["mota", "idf1", "num_switches", "num_fragmentations", "num_false_positives",
           "num_misses", "mostly_tracked", "mostly_lost", "precision", "recall", "motp",
           "num_unique_objects"]
NAMES = {"mota": "MOTA", "idf1": "IDF1", "num_switches": "IDs", "num_fragmentations": "Frag",
         "num_false_positives": "FP", "num_misses": "FN", "mostly_tracked": "MT",
         "mostly_lost": "ML", "precision": "Prec", "recall": "Rec", "motp": "MOTP",
         "num_unique_objects": "GT ids"}


def _xywh(boxes):
    return np.array([[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in boxes]).reshape(-1, 4)


def accumulate(seq, results_file, half="all", min_vis=0.0):
    import motmetrics as mm
    info = seq_info(seq)
    gt = read_gt(Path(seq) / "gt" / "gt.txt", min_visibility=min_vis, mot17_pedestrians=is_mot17(seq))
    hyp = read_results(results_file)
    acc = mm.MOTAccumulator(auto_id=False)
    k0, k1 = frame_range(info, half)
    for k in range(k0, k1 + 1):
        g, h = gt.get(k, []), hyp.get(k, [])
        dist = mm.distances.iou_matrix(_xywh([b for _, b in g]), _xywh([b for _, b in h]), max_iou=0.5)
        acc.update([i for i, _ in g], [i for i, _ in h], dist, frameid=k)
    return acc


def evaluate(results_dirs, seqs, half="all", min_vis=0.0, per_seq=False):
    import motmetrics as mm
    mh = mm.metrics.create()
    rows, accs_all = [], {}
    for rd in results_dirs:
        accs, names = [], []
        for seq in seqs:
            f = Path(rd) / f"{Path(seq).name}.txt"
            if not f.exists():
                print(f"  (missing {f}, skipped)")
                continue
            accs.append(accumulate(seq, f, half, min_vis))
            names.append(Path(seq).name)
        if not accs:
            continue
        accs_all[rd] = dict(zip(names, accs))
        s = mh.compute_many(accs, metrics=METRICS, names=names, generate_overall=True)
        if per_seq:
            for n in names:
                rows.append((f"{Path(rd).name} / {n}", s.loc[n]))
        rows.append((Path(rd).name, s.loc["OVERALL"]))
    return rows, accs_all


def table(rows):
    cols = [NAMES[m] for m in METRICS]
    out = ["| tracker | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, r in rows:
        vals = []
        for m in METRICS:
            v = r[m]
            vals.append(f"{100 * v:.1f}" if m in ("mota", "idf1", "precision", "recall")
                        else f"{v:.3f}" if m == "motp" else f"{int(v)}")
        out.append(f"| {name} | " + " | ".join(vals) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True, help="results/<tag> folders (globs ok)")
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--half", default="all", choices=["all", "first", "second"])
    ap.add_argument("--min-vis", type=float, default=0.0,
                    help="ignore ground truth less visible than this (0.25 is common)")
    ap.add_argument("--per-seq", action="store_true")
    ap.add_argument("--switches", action="store_true", help="list the frames of every id switch")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    seqs = [p for s in a.seqs for p in sorted(glob.glob(s)) if Path(p).is_dir()]
    rdirs = [p for r in a.results for p in sorted(glob.glob(r)) if Path(p).is_dir()]
    rows, accs = evaluate(rdirs, seqs, a.half, a.min_vis, a.per_seq)
    print(table(rows))
    print("MOTA/IDF1/Prec/Rec in %, MOTP = mean (1 - IoU)")
    if a.csv:
        import pandas as pd
        pd.DataFrame({n: r for n, r in rows}).T.to_csv(a.csv)
        print("saved", a.csv)
    if a.switches:
        for rd, by_seq in accs.items():
            for seq, acc in by_seq.items():
                ev = acc.mot_events
                sw = ev[ev.Type == "SWITCH"]
                if len(sw):
                    frames = sorted(set(int(i[0]) for i in sw.index))
                    print(f"{Path(rd).name} / {seq}: id switches at frames {frames}")


if __name__ == "__main__":
    main()
