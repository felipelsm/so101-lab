# tracking/mot_io.py
# Reads and writes the MOTChallenge text formats, so the same files work for MOT17, CVAT
# exports ("MOT 1.1"), the sim clips (sim/record_clip.py) and TrackEval.
#
# A sequence is a folder:
#   seq/
#     img1/000001.jpg ...       frames, numbered from 1
#     seqinfo.ini               name, frameRate, seqLength, imWidth, imHeight
#     gt/gt.txt                 ground truth   (MOT17, CVAT export, sim)
#     det/det.txt               detections     (MOT17 public ones, or detect_clip.py output)
#
# Line formats (comma separated, boxes are left, top, width, height in pixels):
#   gt:      frame, id, left, top, w, h, consider, class, visibility
#   det:     frame, -1, left, top, w, h, score, -1, -1, -1
#   results: frame, id, left, top, w, h, score, -1, -1, -1
import configparser
from collections import defaultdict
from pathlib import Path

import numpy as np

from tracking.interface import Detection


def _rows(path):
    p = Path(path)
    if not p.exists() or p.stat().st_size == 0:
        return np.zeros((0, 10))
    a = np.loadtxt(p, delimiter=",", ndmin=2)
    if a.shape[1] < 10:
        a = np.hstack([a, -np.ones((a.shape[0], 10 - a.shape[1]))])
    return a


def seq_info(seq):
    seq = Path(seq)
    ini = seq / "seqinfo.ini"
    info = dict(name=seq.name, frameRate=30, seqLength=None, imWidth=None, imHeight=None,
                imDir="img1", imExt=".jpg")
    if ini.exists():
        c = configparser.ConfigParser()
        c.read(ini)
        s = c["Sequence"]
        info.update(name=s.get("name", seq.name), frameRate=int(s.get("frameRate", 30)),
                    seqLength=int(s.get("seqLength", 0)) or None,
                    imWidth=int(s.get("imWidth", 0)) or None, imHeight=int(s.get("imHeight", 0)) or None,
                    imDir=s.get("imDir", "img1"), imExt=s.get("imExt", ".jpg"))
    if info["seqLength"] is None:
        info["seqLength"] = len(list((seq / info["imDir"]).glob("*" + info["imExt"])))
    return info


def write_seqinfo(seq, name, n_frames, fps, w, h):
    Path(seq).mkdir(parents=True, exist_ok=True)
    (Path(seq) / "seqinfo.ini").write_text(
        f"[Sequence]\nname={name}\nimDir=img1\nframeRate={fps}\nseqLength={n_frames}\n"
        f"imWidth={w}\nimHeight={h}\nimExt=.jpg\n")


def frame_path(seq, k, info=None):
    info = info or seq_info(seq)
    return Path(seq) / info["imDir"] / f"{k:06d}{info['imExt']}"


def read_dets(path, min_score=-1e9):
    """{frame: [Detection, ...]}"""
    out = defaultdict(list)
    for r in _rows(path):
        if r[6] >= min_score:
            l, t, w, h = r[2:6]
            out[int(r[0])].append(Detection(l, t, l + w, t + h, score=float(r[6])))
    return out


def read_gt(path, min_visibility=0.0, mot17_pedestrians=False):
    """{frame: [(id, (x1, y1, x2, y2)), ...]}.
    MOT17: keep only rows marked 'consider' (col 7 = 1) with class 1 (pedestrian), like the
    official evaluation. Our own files: every row (class / consider columns are ignored)."""
    out = defaultdict(list)
    for r in _rows(path):
        if mot17_pedestrians and (r[6] == 0 or int(r[7]) != 1):
            continue
        if r[8] >= 0 and r[8] < min_visibility:
            continue
        l, t, w, h = r[2:6]
        out[int(r[0])].append((int(r[1]), (l, t, l + w, t + h)))
    return out


def write_dets(path, dets_by_frame):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for k in sorted(dets_by_frame):
            for d in dets_by_frame[k]:
                f.write(f"{k},-1,{d.x1:.2f},{d.y1:.2f},{d.x2 - d.x1:.2f},{d.y2 - d.y1:.2f},"
                        f"{d.score:.4f},-1,-1,-1\n")


def write_results(path, tracks_by_frame):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for k in sorted(tracks_by_frame):
            for t in tracks_by_frame[k]:
                f.write(f"{k},{t.id},{t.x1:.2f},{t.y1:.2f},{t.x2 - t.x1:.2f},{t.y2 - t.y1:.2f},"
                        f"{t.score:.4f},-1,-1,-1\n")


def write_gt(path, gt_by_frame):
    """gt_by_frame: {frame: [(id, (x1, y1, x2, y2), visibility), ...]}"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for k in sorted(gt_by_frame):
            for gid, (x1, y1, x2, y2), vis in gt_by_frame[k]:
                f.write(f"{k},{gid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},1,1,{vis:.3f}\n")


def read_results(path):
    """{frame: [(id, (x1, y1, x2, y2)), ...]} from a results file."""
    out = defaultdict(list)
    for r in _rows(path):
        l, t, w, h = r[2:6]
        out[int(r[0])].append((int(r[1]), (l, t, l + w, t + h)))
    return out
