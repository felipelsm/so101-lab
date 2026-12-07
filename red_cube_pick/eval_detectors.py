# eval_detectors.py
# Compares the two cube detectors on a labeled image folder (e.g. the sim validation split):
#   HSV colour segmentation (detect.py, the baseline) vs YOLO (yolo_detect.py, the main method).
# A detection counts as correct if its axis-aligned box overlaps a ground-truth cube box with
# IoU >= 0.5 (the usual detection rule). Each ground-truth box can be matched only once.
#   python red_cube_pick/eval_detectors.py --images dataset/images/val --labels dataset/labels/val
import argparse
from pathlib import Path
import numpy as np
import cv2

import detect
import yolo_detect


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return inter / (area(a) + area(b) - inter + 1e-9)


def gt_boxes(label_file, W, H):
    boxes = []
    for line in Path(label_file).read_text().split("\n"):
        if line.strip():
            c = np.array(line.split()[1:], float).reshape(4, 2) * [W, H]
            boxes.append((*c.min(0), *c.max(0)))
    return boxes


def score(name, find, images, labels):
    tp = fp = fn = 0
    centre_err = []
    for img_path in images:
        img = cv2.imread(str(img_path))
        H, W = img.shape[:2]
        gts = gt_boxes(labels / (img_path.stem + ".txt"), W, H)
        used = set()
        for d in find(img):
            best, k = 0.0, None
            for i, g in enumerate(gts):
                if i not in used and iou(d["box"], g) > best:
                    best, k = iou(d["box"], g), i
            if best >= 0.5:
                tp += 1
                used.add(k)
                g = gts[k]
                centre_err.append(np.hypot(d["u"] - (g[0] + g[2]) / 2, d["v"] - (g[1] + g[3]) / 2))
            else:
                fp += 1
        fn += len(gts) - len(used)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    print(f"{name:5s}  precision {p:.3f}  recall {r:.3f}  F1 {f1:.3f}   "
          f"(TP {tp}, false alarms {fp}, missed {fn})   median centre error {np.median(centre_err):.1f} px")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    a = ap.parse_args()
    images = sorted(Path(a.images).glob("*.jpg"))
    labels = Path(a.labels)
    print(f"{len(images)} images")
    score("HSV", detect.find_all_cubes, images, labels)
    score("YOLO", yolo_detect.find_all_cubes, images, labels)
