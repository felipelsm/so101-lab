# tracking/visualize.py
# Draws tracker output on the frames: each id gets its own colour and a short trail, ground
# truth is drawn thin and grey, and frames with an id switch get a red banner. Use it to find
# and screenshot failure cases for the report.
#
#   python -m tracking.visualize --seq sim_mot/sim-cross-00 --results results/sort_det_yolo \
#                                --out sort_cross.mp4 [--dets det_yolo.txt] [--start 40 --end 80]
import argparse
import sys
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking.mot_io import seq_info, read_gt, read_results, read_dets, frame_path  # noqa: E402
from tracking.evaluate import accumulate  # noqa: E402


def colour(i):
    rng = np.random.default_rng(i * 7919)
    h = int(rng.integers(0, 180))
    c = cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(v) for v in c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--results", required=True, help="results/<tag> folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dets", default=None, help="also draw raw detections (small dots)")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--fps", type=int, default=None)
    a = ap.parse_args()
    info = seq_info(a.seq)
    name = Path(a.seq).name
    res = read_results(Path(a.results) / f"{name}.txt")
    gt = read_gt(Path(a.seq) / "gt" / "gt.txt")
    dets = read_dets(Path(a.seq) / "det" / a.dets) if a.dets else {}
    switches = set()
    if gt:
        ev = accumulate(a.seq, Path(a.results) / f"{name}.txt").mot_events
        switches = set(int(i[0]) for i in ev[ev.Type == "SWITCH"].index)
    end = a.end or info["seqLength"]
    trails = defaultdict(lambda: deque(maxlen=20))
    writer = None
    for k in range(a.start, end + 1):
        img = cv2.imread(str(frame_path(a.seq, k, info)))
        if img is None:
            continue
        for _, (x1, y1, x2, y2) in gt.get(k, []):
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (160, 160, 160), 1)
        for d in dets.get(k, []):
            cx, cy = d.center
            cv2.circle(img, (int(cx), int(cy)), 3, (255, 255, 255), -1)
        for tid, (x1, y1, x2, y2) in res.get(k, []):
            c = colour(tid)
            trails[tid].append((int((x1 + x2) / 2), int((y1 + y2) / 2)))
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
            cv2.putText(img, f"id {tid}", (int(x1), int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
            pts = np.array(trails[tid], np.int32)
            if len(pts) > 1:
                cv2.polylines(img, [pts], False, c, 1)
        bar = f"{name}  frame {k}  {Path(a.results).name}"
        cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 200) if k in switches else (0, 0, 0), -1)
        cv2.putText(img, bar + ("   ID SWITCH" if k in switches else ""), (6, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        if writer is None:
            writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps or info["frameRate"],
                                     (img.shape[1], img.shape[0]))
        writer.write(img)
    if writer:
        writer.release()
    print(f"wrote {a.out}; id switches at frames {sorted(switches) or 'none'}")


if __name__ == "__main__":
    main()
