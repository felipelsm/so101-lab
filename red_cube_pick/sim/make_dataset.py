# make_dataset.py
# Renders wrist-camera images from the sim with labels made automatically, in the format
# Ultralytics YOLO expects for ORIENTED boxes (OBB): one line per red cube,
#     0 x1 y1 x2 y2 x3 y3 x4 y4      (class 0 = red_cube, corners normalized to 0..1)
# An oriented box gives the cube's centre AND its rotation, which align.py needs.
#
# How a label is made (no hand labeling):
#   1. MuJoCo renders a SEGMENTATION image: every pixel holds the id of the geom it shows.
#   2. The pixels belonging to a red cube = what the camera actually sees of it (so a cube
#      half hidden behind a finger gets a box around the visible half only).
#   3. cv2.minAreaRect around those pixels -> the 4 corners of the oriented box.
#
# Domain randomization (so the detector doesn't just memorise one scene): arm pose and wrist
# roll, look height, light brightness / direction / colour, table shade, exact red shade,
# 0-3 red cubes, coloured cubes, and RED NON-CUBES (puck, ball, bar, tape strip) as negatives,
# plus sensor noise and blur.
#
#   python red_cube_pick/sim/make_dataset.py --out dataset --n 1100 --split train --seed 0
#   python red_cube_pick/sim/make_dataset.py --out dataset --n 200  --split val   --seed 99999
# After calibrate_lens.py, add  --camera red_cube_pick/camera_intrinsics.json  so the images
# (and labels) are bent the same way as your real lens bends them.
import argparse
from pathlib import Path

from sim_core import SimWorld, place_cube_between_fingers   # first: picks the GL backend
import numpy as np
import cv2
import mujoco
from sim_world import set_free_body
from so101_mujoco_utils import convert_to_list
from my_ik import ik

RED_CUBES = ["red_cube", "red_cube_2", "red_cube_3"]
NEGATIVES = ["red_puck", "red_ball", "red_bar", "blue_cube", "orange_cube", "green_cube"]
PARK = {n: (1.5 + 0.1 * k, 0.8) for k, n in enumerate(RED_CUBES + NEGATIVES)}
MIN_VISIBLE_PX = 60


def randomize_look(w, rng):
    lights = w.m.light_diffuse
    lights[0] = rng.uniform(0.3, 0.9) * np.array([1.0, rng.uniform(0.9, 1.0), rng.uniform(0.8, 1.0)])
    lights[1] = rng.uniform(0.0, 0.5)
    d = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), -1.0])
    w.m.light_dir[0] = d / np.linalg.norm(d)
    w.m.vis.headlight.ambient[:] = rng.uniform(0.15, 0.5)
    t = w.m.material("table").id
    w.m.mat_rgba[t, :3] = np.clip(rng.uniform(0.6, 1.1) * (1 + rng.uniform(-0.08, 0.08, 3)), 0, 1)
    for n in RED_CUBES:
        w.m.geom_rgba[w.m.geom(n + "_geom").id, :3] = [rng.uniform(0.6, 1.0), rng.uniform(0, 0.15),
                                                     rng.uniform(0, 0.15)]


def make_scene(w, rng):
    """Random arm pose + objects. Returns nothing; the scene is left in w.d."""
    m, d = w.m, w.d
    for n, xy in PARK.items():
        set_free_body(m, d, n, xy)
    while True:
        x, y = rng.uniform(140, 260), rng.uniform(-80, 80)
        low = rng.random() < 0.15                       # 15%: down at grasp height, cube between fingers
        z = rng.uniform(5, 30) if low else rng.uniform(35, 75)
        q = ik(x, y, z)
        if q is not None:
            break
    q["wrist_roll"] += rng.uniform(-45, 45)
    d.qpos[:6] = convert_to_list({**q, "gripper": rng.uniform(5, 25) if not low else 25})
    mujoco.mj_forward(m, d)

    placed = []
    jaw = np.array([x + 11, y]) / 1000
    if low:
        placed.append(place_cube_between_fingers(w, "red_cube"))
        reds = RED_CUBES[1:rng.integers(1, 3)]
    else:
        reds = RED_CUBES[:rng.choice([0, 1, 1, 1, 1, 1, 2, 2, 3])]
    others = [n for n in NEGATIVES if rng.random() < 0.35]
    strip = m.body("red_strip").id                          # tape strip is fixed: move it in the model
    sxy = jaw + rng.uniform(-0.1, 0.1, 2) if rng.random() < 0.5 else np.array([1.4, 0.8])
    a = np.radians(rng.uniform(0, 180))
    m.body_pos[strip] = [sxy[0], sxy[1], 0.0006]
    m.body_quat[strip] = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
    for n in reds + others:
        for _ in range(100):
            xy = jaw + rng.uniform([-0.09, -0.11], [0.12, 0.11])
            far_from_jaws = low or z > 45 or np.linalg.norm(xy - jaw) > 0.035
            if far_from_jaws and all(np.linalg.norm(xy - p) > 0.04 for p in placed):
                set_free_body(m, d, n, xy, rng.uniform(0, 90))
                placed.append(xy)
                break
    mujoco.mj_forward(m, d)


def render_with_labels(w, rng):
    img = w.render("wrist_cam")
    ids = w.render_geom_ids()
    H, W = img.shape[:2]
    lines, boxes = [], []
    for n in RED_CUBES:
        gid = w.m.geom(n + "_geom").id
        mask = (ids == gid).astype(np.uint8)
        if mask.sum() < MIN_VISIBLE_PX:
            continue
        pts = cv2.findNonZero(mask)
        corners = cv2.boxPoints(cv2.minAreaRect(pts))
        corners = np.clip(corners, 0, [W - 1, H - 1])
        boxes.append(corners)
        lines.append("0 " + " ".join(f"{cx / W:.6f} {cy / H:.6f}" for cx, cy in corners))
    # sensor-ish noise and blur, applied after labeling (labels don't move)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.5))
    img = img.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15)
    img = np.clip(img + rng.normal(0, rng.uniform(0, 6), img.shape), 0, 255).astype(np.uint8)
    return img, lines, boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--split", default="train")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--previews", type=int, default=6, help="also save this many images with boxes drawn")
    ap.add_argument("--camera", default=None,
                    help="camera_intrinsics.json from calibrate_lens.py: render through your real lens")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "images" / a.split).mkdir(parents=True, exist_ok=True)
    (out / "labels" / a.split).mkdir(parents=True, exist_ok=True)
    (out / "previews").mkdir(parents=True, exist_ok=True)
    w = SimWorld(distractors=True, extras=True, lens=a.camera)
    rng = np.random.default_rng(a.seed)
    n_obj = 0
    for i in range(a.n):
        randomize_look(w, rng)
        make_scene(w, rng)
        img, lines, boxes = render_with_labels(w, rng)
        name = f"{a.split}_{a.seed}_{i:05d}"
        cv2.imwrite(str(out / "images" / a.split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (out / "labels" / a.split / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_obj += len(lines)
        if i < a.previews:
            p = img.copy()
            for b in boxes:
                cv2.polylines(p, [b.astype(int)], True, (0, 255, 0), 2)
            cv2.imwrite(str(out / "previews" / f"{name}.jpg"), p)
        if (i + 1) % 100 == 0:
            print(f"{a.split}: {i + 1}/{a.n} images, {n_obj} red cubes labeled", flush=True)
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: red_cube\n")
    print(f"done: {a.n} images, {n_obj} labeled red cubes -> {out}")


if __name__ == "__main__":
    main()
