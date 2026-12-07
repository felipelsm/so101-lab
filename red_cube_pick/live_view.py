# live_view.py
# Step 1 on the real camera: see what the cube detector finds, live, and collect frames.
#
#   python red_cube_pick/live_view.py                      # YOLO (config.DETECTOR)
#   CUBE_DETECTOR=hsv python red_cube_pick/live_view.py    # HSV baseline
#   python red_cube_pick/live_view.py --source clip.mp4    # run on a recorded video instead
#   python red_cube_pick/live_view.py --source clip.mp4 --headless --out annotated.mp4
#
# Keys (window mode):
#   s  save the current frame (raw, no drawing) to real_frames/ for labeling
#   r  start/stop auto-saving one frame every --every seconds
#   u  toggle lens undistortion (needs camera_intrinsics.json from calibrate_lens.py)
#   q  quit
# The top bar shows how many cubes were found, the best confidence and the frame rate.
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from config import CAMERA_INDEX, FRAME_W, FRAME_H, DETECTOR
import detector

HERE = Path(__file__).resolve().parent


def open_source(src):
    cap = cv2.VideoCapture(int(src) if str(src).isdigit() else str(src))
    if not cap.isOpened():
        raise RuntimeError(f"could not open {src}")
    if str(src).isdigit():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def undistort_maps(path):
    """Maps that remove lens distortion (same image size, same K), or None."""
    if not Path(path).exists():
        return None
    c = json.load(open(path))
    K, D, size = np.array(c["K"]), np.array(c["D"]), tuple(c["image_size"])
    if c["model"] == "fisheye":
        return cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K, size, cv2.CV_16SC2)
    return cv2.initUndistortRectifyMap(K, D, None, K, size, cv2.CV_16SC2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(CAMERA_INDEX), help="camera index or video file")
    ap.add_argument("--save-dir", default="real_frames")
    ap.add_argument("--every", type=float, default=0.5, help="auto-save period in seconds")
    ap.add_argument("--intrinsics", default=str(HERE / "camera_intrinsics.json"))
    ap.add_argument("--headless", action="store_true", help="no window (for a video file)")
    ap.add_argument("--out", default=None, help="write an annotated video here")
    a = ap.parse_args()

    cap = open_source(a.source)
    save_dir = Path(a.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    maps = undistort_maps(a.intrinsics)
    use_undistort, auto, last_auto = False, False, 0.0
    writer, n_frames, n_found, t_prev = None, 0, 0, time.time()
    fps = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if use_undistort and maps is not None:
            frame = cv2.remap(frame, maps[0], maps[1], cv2.INTER_LINEAR)
        raw = frame.copy()

        dets = detector.find_all_cubes(frame)
        best = max(dets, key=lambda d: d.get("conf", d["area"])) if dets else None
        detector.draw(frame, best, None, dets)
        n_frames += 1
        n_found += bool(dets)

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-3)
        t_prev = now
        conf = f"  best conf {best['conf']:.2f}" if best is not None and "conf" in best else ""
        bar = (f"{DETECTOR}  cubes: {len(dets)}{conf}  {fps:4.1f} fps"
               f"{'  [REC]' if auto else ''}{'  [undistorted]' if use_undistort else ''}")
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(frame, bar, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        if auto and now - last_auto >= a.every:
            cv2.imwrite(str(save_dir / f"real_{int(now * 1000)}.jpg"), raw)
            last_auto = now

        if a.out:
            if writer is None:
                writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), 20,
                                         (frame.shape[1], frame.shape[0]))
            writer.write(frame)
        if a.headless:
            continue
        cv2.imshow("cube detector (s save, r record, u undistort, q quit)", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord("s"):
            p = save_dir / f"real_{int(now * 1000)}.jpg"
            cv2.imwrite(str(p), raw)
            print("saved", p)
        if k == ord("r"):
            auto = not auto
            print("auto-save", "ON" if auto else "OFF")
        if k == ord("u"):
            if maps is None:
                print("no camera_intrinsics.json yet - run calibrate_lens.py first")
            else:
                use_undistort = not use_undistort

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()
    print(f"{n_frames} frames, cube found in {n_found} ({n_found / max(n_frames, 1):.0%})")


if __name__ == "__main__":
    main()
