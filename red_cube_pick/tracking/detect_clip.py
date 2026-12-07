# tracking/detect_clip.py
# Runs a cube detector over every frame of one or more sequences ONCE and saves the boxes
# (det/det_<detector>.txt, MOT det format). Tracker experiments then just read the file,
# so trying 20 tracker settings doesn't mean running YOLO 20 times.
#
#   python -m tracking.detect_clip --seqs sim_mot/*/ --detector yolo
#   python -m tracking.detect_clip --seqs sim_mot/*/ --detector hsv
#   python -m tracking.detect_clip --video clip.mp4 --to-seq real_mot/clip01    # your recordings
#
# --video turns a recorded wrist-camera video into a sequence folder first (img1/ + seqinfo),
# which is also the layout CVAT's "MOT 1.1" export uses, so labels drop straight in as gt/gt.txt.
# Use --conf 0.05 to save low-confidence boxes too; the tracker / ablation can threshold later.
import argparse
import glob
import os
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking.interface import Detection  # noqa: E402
from tracking.mot_io import seq_info, frame_path, write_dets, write_seqinfo  # noqa: E402


def video_to_seq(video, seq):
    seq = Path(seq)
    (seq / "img1").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = int(round(cap.get(cv2.CAP_PROP_FPS) or 30))
    k = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        k += 1
        cv2.imwrite(str(seq / "img1" / f"{k:06d}.jpg"), f, [cv2.IMWRITE_JPEG_QUALITY, 95])
    h, w = f.shape[:2] if k else (0, 0)
    write_seqinfo(seq, seq.name, k, fps, w, h)
    print(f"{video} -> {seq} ({k} frames, {fps} fps)")
    return seq


def detect_seq(seq, detector, conf):
    os.environ["CUBE_DETECTOR"] = detector
    if detector == "yolo":
        import yolo_detect
        find = lambda img: yolo_detect.find_all_cubes(img, conf=conf)  # noqa: E731
    else:
        import detect
        find = detect.find_all_cubes
    info = seq_info(seq)
    dets = {}
    for k in range(1, info["seqLength"] + 1):
        img = cv2.imread(str(frame_path(seq, k, info)))
        if img is None:
            continue
        dets[k] = [Detection(*d["box"], score=d.get("conf", 1.0), angle=d.get("angle", 0.0))
                   for d in find(img)]
    out = Path(seq) / "det" / f"det_{detector}.txt"
    write_dets(out, dets)
    n = sum(len(v) for v in dets.values())
    print(f"{seq}: {len(dets)} frames, {n} detections -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", nargs="*", default=[], help="sequence folders (globs ok)")
    ap.add_argument("--video", default=None)
    ap.add_argument("--to-seq", default=None, help="with --video: sequence folder to create")
    ap.add_argument("--detector", default="yolo", choices=["yolo", "hsv"])
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO: lowest confidence to keep")
    a = ap.parse_args()
    seqs = [p for s in a.seqs for p in sorted(glob.glob(s)) if Path(p).is_dir()]
    if a.video:
        seqs.append(video_to_seq(a.video, a.to_seq or Path(a.video).with_suffix("")))
    if not seqs:
        raise SystemExit("no sequences")
    for s in seqs:
        detect_seq(s, a.detector, a.conf)


if __name__ == "__main__":
    main()
