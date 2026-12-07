# tracking/run_tracker.py
# Runs a tracker over sequences and writes MOTChallenge result files:
#   results/<tag>/<sequence>.txt       (tag = tracker name + its non-default parameters)
#
#   python -m tracking.run_tracker --tracker sort --seqs sim_mot/*/ --dets det_yolo.txt
#   python -m tracking.run_tracker --tracker sort --seqs MOT17/train/*FRCNN/ --dets det.txt --half second
#   python -m tracking.run_tracker --tracker sort --param use_kalman=False --seqs ...
#
# --dets       which detection file in <seq>/det/ (MOT17 ships det.txt; detect_clip.py makes det_yolo.txt)
# --min-score  drop detections below this score before tracking (a detector threshold ablation)
# --half       first / second / all: MOT17 has no public test labels, so the proposal's plan
#              is to tune on the first half of each training sequence and report on the second.
import argparse
import glob
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking.interface import make_tracker, TRACKERS  # noqa: E402
from tracking.mot_io import seq_info, read_dets, read_gt, write_results, frame_path  # noqa: E402


def frame_range(info, half):
    n = info["seqLength"]
    mid = n // 2
    return {"all": (1, n), "first": (1, mid), "second": (mid + 1, n)}[half]


def is_mot17(seq):
    return Path(seq).name.startswith("MOT17")


def run_sequence(tracker, seq, dets_file, half="all", min_score=-1e9, need_frames=False):
    """Returns ({frame: [Track]}, frames_per_second)."""
    info = seq_info(seq)
    dets = read_dets(Path(seq) / "det" / dets_file, min_score)
    gt = read_gt(Path(seq) / "gt" / "gt.txt", mot17_pedestrians=is_mot17(seq))
    k0, k1 = frame_range(info, half)
    tracker.reset()
    out, t0 = {}, time.time()
    for k in range(k0, k1 + 1):
        img = cv2.imread(str(frame_path(seq, k, info))) if need_frames else None
        out[k] = tracker.update(dets.get(k, []), frame=img, gt=gt.get(k, []))
    fps = (k1 - k0 + 1) / max(time.time() - t0, 1e-9)
    return out, fps


def tag_for(name, params, defaults, dets, min_score):
    extra = [f"{k}={v}" for k, v in params.items() if defaults.get(k) != v]
    if min_score > -1e9:
        extra.append(f"minscore={min_score}")
    return "_".join([name, Path(dets).stem] + extra)


def parse_params(items):
    out = {}
    for p in items:
        k, v = p.split("=", 1)
        try:
            out[k] = eval(v, {}, {})
        except Exception:
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracker", required=True, choices=TRACKERS)
    ap.add_argument("--seqs", nargs="+", required=True)
    ap.add_argument("--dets", default="det_yolo.txt")
    ap.add_argument("--param", action="append", default=[])
    ap.add_argument("--min-score", type=float, default=-1e9)
    ap.add_argument("--half", default="all", choices=["all", "first", "second"])
    ap.add_argument("--results", default="results")
    a = ap.parse_args()

    params = parse_params(a.param)
    tracker = make_tracker(a.tracker, **params)
    tag = tag_for(a.tracker, tracker.params, type(tracker).DEFAULTS, a.dets, a.min_score)
    if a.half != "all":
        tag += f"_{a.half}half"
    seqs = [p for s in a.seqs for p in sorted(glob.glob(s)) if Path(p).is_dir()]
    for seq in seqs:
        res, fps = run_sequence(tracker, seq, a.dets, a.half, a.min_score,
                                need_frames=(a.tracker == "colorlk"))
        out = Path(a.results) / tag / f"{Path(seq).name}.txt"
        write_results(out, res)
        print(f"{Path(seq).name}: {sum(len(v) for v in res.values())} track boxes, {fps:.0f} fps -> {out}")
    print(f"results tag: {tag}")


if __name__ == "__main__":
    main()
