# add_real_data.py
# Puts your hand-labeled REAL camera frames into the training dataset, and keeps some of them
# aside as a real test set the model never trains on.
#
# Workflow:
#   1. Collect frames:   python red_cube_pick/live_view.py   (press r to auto-save, s for one)
#   2. Label in CVAT: one label called red_cube, draw a ROTATED box on every red cube
#      (or a normal box - both work). Export as "Ultralytics YOLO Oriented Bounding Boxes"
#      (or "YOLO 1.1" for normal boxes) and unzip it.
#   3. python red_cube_pick/add_real_data.py --export cvat_export/ --dataset red_cube_dataset
#   4. Retrain:   python red_cube_pick/train_yolo.py --data red_cube_dataset/data.yaml
#   5. Real-camera numbers (frames the model never saw):
#      python red_cube_pick/eval_detectors.py --images red_cube_dataset/images/real_test \
#                                             --labels red_cube_dataset/labels/real_test
#
# --repeat copies each real training frame a few times so ~150 real frames still count
# next to ~1100 sim frames (YOLO's augmentation makes every copy look a bit different).
import argparse
import random
import shutil
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def convert_line(line, class_id):
    """CVAT label line -> our OBB line (class 0), or None if it's another class."""
    p = line.split()
    if not p or int(float(p[0])) != class_id:
        return None
    v = [float(x) for x in p[1:]]
    if len(v) == 8:                                   # already 4 corners (oriented box)
        return "0 " + " ".join(f"{x:.6f}" for x in v)
    if len(v) == 4:                                   # axis-aligned cx cy w h -> 4 corners
        cx, cy, w, h = v
        c = [cx - w / 2, cy - h / 2, cx + w / 2, cy - h / 2,
             cx + w / 2, cy + h / 2, cx - w / 2, cy + h / 2]
        return "0 " + " ".join(f"{x:.6f}" for x in c)
    raise ValueError(f"don't understand label line: {line!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", required=True, help="unzipped CVAT export folder")
    ap.add_argument("--dataset", required=True, help="dataset folder with data.yaml")
    ap.add_argument("--class-id", type=int, default=0, help="red_cube's class number in the export")
    ap.add_argument("--test-frac", type=float, default=0.25, help="share of frames kept for testing")
    ap.add_argument("--repeat", type=int, default=3, help="copies of each real training frame")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    export, ds = Path(a.export), Path(a.dataset)
    labels = {p.stem: p for p in export.rglob("*.txt") if p.parent.name != "." and "label" in str(p.parent).lower()}
    images = sorted(p for p in export.rglob("*") if p.suffix.lower() in IMG_EXT)
    pairs = []
    for img in images:
        lines = []
        if img.stem in labels:
            for ln in labels[img.stem].read_text().splitlines():
                c = convert_line(ln, a.class_id)
                if c:
                    lines.append(c)
        pairs.append((img, lines))   # frames with no cube are kept too: they teach "nothing here"
    if not pairs:
        raise SystemExit(f"no images found under {export}")

    random.Random(a.seed).shuffle(pairs)
    n_test = max(1, round(len(pairs) * a.test_frac))
    test, train = pairs[:n_test], pairs[n_test:]

    def put(split, items, copies):
        (ds / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img, lines in items:
            for k in range(copies):
                stem = f"real_{img.stem}" + (f"_c{k}" if copies > 1 else "")
                shutil.copy(img, ds / "images" / split / f"{stem}{img.suffix.lower()}")
                (ds / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    put("train", train, a.repeat)
    put("real_test", test, 1)
    for cache in ds.glob("labels/*.cache"):          # stale YOLO caches would hide the new files
        cache.unlink()
    n_boxes = sum(len(l) for _, l in pairs)
    print(f"{len(pairs)} real frames ({n_boxes} cubes): {len(train)} -> train (x{a.repeat}), "
          f"{len(test)} -> real_test")
    print(f"labels found for {sum(1 for p, _ in pairs if p.stem in labels)} frames")


if __name__ == "__main__":
    main()
