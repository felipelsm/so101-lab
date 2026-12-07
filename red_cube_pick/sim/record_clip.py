# record_clip.py
# Makes a TRACKING sequence in the sim: wrist-camera video of red cubes being moved around,
# with exact ground-truth tracks, written in MOTChallenge format (same as MOT17 / CVAT MOT 1.1):
#
#   <out>/<name>/img1/000001.jpg ...   frames
#   <out>/<name>/gt/gt.txt             frame, id, left, top, w, h, 1, 1, visibility
#   <out>/<name>/seqinfo.ini
#   <out>/<name>.mp4                   preview with the ground truth drawn
#
# Ground truth comes from MuJoCo's segmentation image, rendered twice per frame:
#   * cubes only (nothing in front)  -> the cube's FULL box (what MOT ground truth uses)
#   * the normal scene               -> how much of it is actually visible
#   visibility = visible pixels / full pixels   (0 = completely hidden this frame)
#
# Scenarios (each one stresses something specific for the report):
#   cross     two cubes slide past each other; one is lifted over the other (boxes overlap)
#   occlude   a skin-coloured bar sweeps across and hides the cubes for a few frames
#   crowd     three cubes + red non-cubes (puck, ball, bar) moving around
#   camera    like crowd, but the arm (camera) slowly moves during the clip
#
#   python red_cube_pick/sim/record_clip.py --scenario cross --seed 0 --out sim_mot
#   for s in cross occlude crowd camera; do for k in 0 1; do
#       python red_cube_pick/sim/record_clip.py --scenario $s --seed $k --out sim_mot; done; done
import argparse
from pathlib import Path

from sim_core import SimWorld   # first: picks the GL backend
import numpy as np
import cv2
import mujoco
from sim_world import set_free_body
from so101_mujoco_utils import convert_to_list
from my_ik import ik

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tracking.mot_io import write_gt, write_seqinfo  # noqa: E402

CUBES = ["red_cube", "red_cube_2", "red_cube_3"]
DISTRACT = ["red_puck", "red_ball", "red_bar", "blue_cube", "orange_cube", "green_cube"]
PARK = {n: (1.5 + 0.1 * k, 0.9) for k, n in enumerate(CUBES + DISTRACT)}


def smooth(t):
    """0..1 -> 0..1 with zero speed at both ends (people start and stop smoothly)."""
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def path(p0, p1, t0, t1, t):
    return np.asarray(p0) + (np.asarray(p1) - np.asarray(p0)) * smooth((t - t0) / (t1 - t0))


def scenario(name, rng, T, centre):
    """Returns f(t) -> {body: (x, y, z, yaw_deg)} and the arm look pose over time."""
    cx, cy = centre
    j = lambda s=0.01: rng.uniform(-s, s, 2)  # noqa: E731
    yaw0 = {c: rng.uniform(0, 90) for c in CUBES}
    look = lambda t: (cx * 1000 - 11, cy * 1000)  # noqa: E731  (arm stays still)

    if name == "cross":
        a0, a1 = np.array([cx - 0.07, cy + 0.02]) + j(), np.array([cx + 0.07, cy - 0.01]) + j()
        b0, b1 = np.array([cx + 0.06, cy - 0.04]) + j(), np.array([cx - 0.06, cy + 0.04]) + j()
        def f(t):
            pa = path(a0, a1, 0.1 * T, 0.6 * T, t)
            pb = path(b0, b1, 0.35 * T, 0.9 * T, t)
            # lift cube B over cube A when they get close (like carrying it over)
            hop = 0.05 * np.exp(-((np.linalg.norm(pa - pb)) / 0.03) ** 2)
            return {"red_cube": (*pa, None, yaw0["red_cube"]),
                    "red_cube_2": (*pb, hop, yaw0["red_cube_2"] + 40 * smooth(t / T))}
        return f, look, ["red_cube", "red_cube_2"]

    if name == "occlude":
        a, b = np.array([cx - 0.03, cy + 0.03]) + j(), np.array([cx + 0.03, cy - 0.04]) + j()
        a1 = a + np.array([0.04, -0.01])
        def f(t):
            occ_x = cx - 0.16 + 0.32 * smooth((t - 0.2 * T) / (0.6 * T))
            return {"red_cube": (*path(a, a1, 0.1 * T, 0.9 * T, t), None, yaw0["red_cube"]),
                    "red_cube_2": (*b, None, yaw0["red_cube_2"]),
                    "occluder": (occ_x, cy + 0.01, 0.055, 80.0)}
        return f, look, ["red_cube", "red_cube_2"]

    if name in ("crowd", "camera"):
        starts = [np.array([cx + dx, cy + dy]) + j() for dx, dy in [(-0.06, 0.05), (0.06, 0.04), (0.0, -0.06)]]
        ends = [np.array([cx + dx, cy + dy]) + j() for dx, dy in [(0.05, -0.04), (-0.05, -0.05), (0.0, 0.06)]]
        windows = [(0.05, 0.55), (0.3, 0.8), (0.5, 0.95)]
        d_pos = [np.array([cx + dx, cy + dy]) for dx, dy in [(-0.08, -0.07), (0.08, -0.08), (0.09, 0.08)]]
        def f(t):
            out = {}
            for c, s, e, (w0, w1) in zip(CUBES, starts, ends, windows):
                out[c] = (*path(s, e, w0 * T, w1 * T, t), None, yaw0[c] + 30 * smooth(t / T))
            for n, p in zip(["red_puck", "red_ball", "red_bar"], d_pos):
                out[n] = (*p, None, 20.0)
            return out
        if name == "camera":
            look = lambda t: (cx * 1000 - 11 + 25 * np.sin(2 * np.pi * t / T),  # noqa: E731
                              cy * 1000 + 25 * np.sin(4 * np.pi * t / T))
        return f, look, CUBES

    raise ValueError(name)


def place(w, body, x, y, z, yaw):
    g = w.m.geom(body + "_geom")
    if z is None:
        set_free_body(w.m, w.d, body, (x, y), yaw)
    else:
        if body in CUBES:
            z = z + g.size[2]
        set_free_body(w.m, w.d, body, (x, y), yaw, z=z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="cross", choices=["cross", "occlude", "crowd", "camera"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--out", default="sim_mot")
    ap.add_argument("--noise", type=float, default=3.0, help="pixel noise std on the frames")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    name = f"sim-{a.scenario}-{a.seed:02d}"
    seq = Path(a.out) / name
    (seq / "img1").mkdir(parents=True, exist_ok=True)

    w = SimWorld(distractors=True, extras=True)
    m, d = w.m, w.d
    for n, xy in PARK.items():
        set_free_body(m, d, n, xy)
    set_free_body(m, d, "occluder", (1.9, 0.9), z=0.05)
    strip = m.body("red_strip").id
    m.body_pos[strip] = [1.4, 0.9, 0.0006]

    centre = (0.21 + rng.uniform(-0.01, 0.01), rng.uniform(-0.02, 0.02))
    T = a.seconds
    f, look, used = scenario(a.scenario, rng, T, centre)
    n_frames = int(T * a.fps)
    gt, cube_ids = {}, {c: i + 1 for i, c in enumerate(CUBES)}
    gids = {c: m.geom(c + "_geom").id for c in CUBES}
    prev = None
    vw = cv2.VideoWriter(str(Path(a.out) / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (640, 480))

    for k in range(1, n_frames + 1):
        t = (k - 1) / a.fps
        lx, ly = look(t)
        q = ik(lx, ly, 50.0)
        d.qpos[:6] = convert_to_list({**q, "gripper": 20})
        for body, (x, y, z, yaw) in f(t).items():
            place(w, body, x, y, z, yaw)
        mujoco.mj_forward(m, d)

        img = w.render("wrist_cam")
        vis_ids = w.render_geom_ids()
        full_ids = w.render_geom_ids(only_group=1)
        rows = []
        for c in used:
            full = full_ids == gids[c]
            n_full = int(full.sum())
            if n_full < 30:                      # out of view this frame
                continue
            ys, xs = np.nonzero(full)
            vis = float((vis_ids == gids[c]).sum()) / n_full
            rows.append((cube_ids[c], (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1), min(vis, 1.0)))
        gt[k] = rows

        if a.noise > 0:
            img = np.clip(img + rng.normal(0, a.noise, img.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(seq / "img1" / f"{k:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        prev_img = img.copy()
        for gid_, (x1, y1, x2, y2), vis in rows:
            col = (0, 255, 0) if vis > 0.5 else (0, 165, 255) if vis > 0 else (0, 0, 255)
            cv2.rectangle(prev_img, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
            cv2.putText(prev_img, f"id {gid_} vis {vis:.2f}", (int(x1), int(y1) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        vw.write(prev_img)

    vw.release()
    write_gt(seq / "gt" / "gt.txt", gt)
    write_seqinfo(seq, name, n_frames, a.fps, 640, 480)
    n_boxes = sum(len(r) for r in gt.values())
    hidden = sum(1 for r in gt.values() for _, _, v in r if v < 0.25)
    print(f"{seq}: {n_frames} frames, {n_boxes} ground-truth boxes ({hidden} mostly hidden, vis < 0.25)")


if __name__ == "__main__":
    main()
