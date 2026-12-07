# yolo_detect.py
# Deep-learning cube detector: a YOLO11-nano ORIENTED-box model fine-tuned on red cubes
# (train_yolo.py). Same functions and same output dicts as detect.py (the HSV baseline), so
# servo / align / calibrate / main don't care which one runs:
#   find_all_cubes(bgr) -> [dict(u, v, area, angle, box, corners, conf), ...]
#   find_cube(bgr, near=None) -> (dict or None, None)
#   detect_stable(cam, n=3, near=None) -> median of n looks, or None
#
# What the network returns for each cube: centre (cx, cy), width, height, rotation, and a
# confidence score. 'box' (axis-aligned x1, y1, x2, y2) is what a SORT tracker would use.
from pathlib import Path
import numpy as np
from config import YOLO_WEIGHTS, YOLO_CONF, YOLO_IMGSZ, GATE_PX

_model = None


def _get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        path = Path(YOLO_WEIGHTS)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        _model = YOLO(str(path), task="obb")
    return _model


def _square_angle(angle_deg):
    """Rotation of a square mapped into (-45, 45] (a square looks the same every 90 deg)."""
    a = angle_deg % 90.0
    return a - 90.0 if a > 45.0 else a


def find_all_cubes(bgr, conf=YOLO_CONF):
    r = _get_model().predict(bgr, imgsz=YOLO_IMGSZ, conf=conf, verbose=False)[0]
    dets = []
    if r.obb is None or len(r.obb) == 0:
        return dets
    xywhr = r.obb.xywhr.cpu().numpy()
    corners = r.obb.xyxyxyxy.cpu().numpy()
    scores = r.obb.conf.cpu().numpy()
    for (cx, cy, w, h, rot), c, s in zip(xywhr, corners, scores):
        x1, y1 = c.min(axis=0)
        x2, y2 = c.max(axis=0)
        # Checked in the sim: with this sign the angle matches detect.py's convention, so the
        # same ALIGN_SIGN works for both detectors.
        dets.append(dict(u=float(cx), v=float(cy), area=float(w * h),
                         angle=_square_angle(np.degrees(rot)),
                         box=(int(x1), int(y1), int(x2), int(y2)),
                         corners=c.astype(np.int32), conf=float(s)))
    return dets


def find_cube(bgr, near=None):
    """Highest-confidence cube, or (near=(u, v)) the one closest to that pixel within GATE_PX."""
    dets = find_all_cubes(bgr)
    if not dets:
        return None, None
    if near is None:
        return max(dets, key=lambda d: d["conf"]), None
    dist = [np.hypot(d["u"] - near[0], d["v"] - near[1]) for d in dets]
    k = int(np.argmin(dist))
    return (dets[k] if dist[k] <= GATE_PX else None), None


def detect_stable(cam, n=3, near=None):
    hits = [d for d in (find_cube(cam.fresh_frame(), near)[0] for _ in range(n)) if d is not None]
    if len(hits) < (n + 1) // 2:
        return None
    return dict(u=float(np.median([h["u"] for h in hits])),
                v=float(np.median([h["v"] for h in hits])),
                area=float(np.median([h["area"] for h in hits])),
                angle=float(np.median([h["angle"] for h in hits])),
                conf=float(np.median([h["conf"] for h in hits])))
