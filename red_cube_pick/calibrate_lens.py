# calibrate_lens.py
# Measures the real camera's intrinsics (focal length, centre) and lens distortion from
# photos of a printed checkerboard, and saves them to camera_intrinsics.json.
#
# Why: the innomaker lens is ~130 deg wide, so straight lines bend near the edges. The sim
# camera is a perfect pinhole. With these numbers, make_dataset.py --camera can bend the sim
# images the same way, and live_view.py can show an undistorted view.
#
# Checkerboard: print one with known square size and count INNER corners (where 4 squares
# meet). A 10 x 7-square board has 9 x 6 inner corners. Tape it flat to something stiff.
#
#   python red_cube_pick/calibrate_lens.py --cols 9 --rows 6 --square 25
#   python red_cube_pick/calibrate_lens.py --cols 9 --rows 6 --square 25 --fisheye
#   python red_cube_pick/calibrate_lens.py --images board_photos/ --cols 9 --rows 6 --square 25
#
# Live mode keys: SPACE = grab this view (only if the board was found), c = calibrate, q = quit.
# Grab 15-25 views: tilt the board, move it to every corner and edge of the image (distortion
# is strongest there), near and far. Keep it still when you grab.
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from config import CAMERA_INDEX, FRAME_W, FRAME_H

HERE = Path(__file__).resolve().parent
CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)


def find_corners(gray, pattern):
    ok, c = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH +
                                      cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK)
    if ok:
        c = cv2.cornerSubPix(gray, c, (5, 5), (-1, -1), CRIT)
    return ok, c


def calibrate(obj_pts, img_pts, size, fisheye):
    if fisheye:
        K, D = np.zeros((3, 3)), np.zeros((4, 1))
        flags = (cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW)
        rms, K, D, _, _ = cv2.fisheye.calibrate(
            [o.reshape(-1, 1, 3) for o in obj_pts], [i.reshape(-1, 1, 2) for i in img_pts],
            size, K, D, flags=flags, criteria=CRIT)
    else:
        rms, K, D, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return rms, K, D


def save(path, model, K, D, size, rms, n):
    w, h = size
    out = dict(model=model, image_size=[w, h], K=K.tolist(), D=D.ravel().tolist(),
               rms_px=float(rms), views=n,
               fov_x_deg=float(np.degrees(2 * np.arctan(w / 2 / K[0, 0]))),
               fov_y_deg=float(np.degrees(2 * np.arctan(h / 2 / K[1, 1]))))
    json.dump(out, open(path, "w"), indent=2)
    print(json.dumps(out, indent=2))
    print(f"saved {path}")
    print("rms below ~0.5 px is good; above ~1 px means bad views (blurry, board not flat) "
          "or the wrong model (try --fisheye).")
    print("Note: fov_x/fov_y above are for the CENTRE of a pinhole model; with strong distortion "
          "the real edge-to-edge view is wider.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cols", type=int, required=True, help="inner corners across")
    ap.add_argument("--rows", type=int, required=True, help="inner corners down")
    ap.add_argument("--square", type=float, required=True, help="square size in mm")
    ap.add_argument("--fisheye", action="store_true", help="use OpenCV's fisheye model")
    ap.add_argument("--images", default=None, help="folder of board photos instead of live")
    ap.add_argument("--out", default=str(HERE / "camera_intrinsics.json"))
    a = ap.parse_args()

    pattern = (a.cols, a.rows)
    board = np.zeros((a.cols * a.rows, 3), np.float32)
    board[:, :2] = np.mgrid[0:a.cols, 0:a.rows].T.reshape(-1, 2) * a.square
    obj_pts, img_pts, size = [], [], None

    if a.images:
        files = sorted(p for p in Path(a.images).iterdir() if p.suffix.lower() in (".jpg", ".png"))
        for f in files:
            gray = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2GRAY)
            size = gray.shape[::-1]
            ok, c = find_corners(gray, pattern)
            print(f"{f.name}: {'board found' if ok else 'no board'}")
            if ok:
                obj_pts.append(board.copy()); img_pts.append(c)
    else:
        cap = cv2.VideoCapture(CAMERA_INDEX)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            size = gray.shape[::-1]
            found, c = find_corners(gray, pattern)
            view = frame.copy()
            if found:
                cv2.drawChessboardCorners(view, pattern, c, found)
            for c_old in img_pts:                       # show coverage so far
                for p in c_old[::4]:
                    cv2.circle(view, tuple(int(v) for v in p.ravel()), 2, (255, 0, 255), -1)
            cv2.putText(view, f"views: {len(img_pts)}  SPACE grab, c calibrate, q quit",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.imshow("calibrate lens", view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" ") and found:
                obj_pts.append(board.copy()); img_pts.append(c)
                print(f"grabbed view {len(img_pts)}")
            elif k == ord("c"):
                break
            elif k == ord("q"):
                return
        cap.release()
        cv2.destroyAllWindows()

    if size != (FRAME_W, FRAME_H):
        print(f"WARNING: images are {size}, config says {(FRAME_W, FRAME_H)}. Calibrate at the "
              f"resolution you will run at.")
    if len(img_pts) < 8:
        raise SystemExit(f"only {len(img_pts)} usable views - need at least 8 (15-25 is better)")
    rms, K, D = calibrate(obj_pts, img_pts, size, a.fisheye)
    save(a.out, "fisheye" if a.fisheye else "standard", K, D, size, rms, len(img_pts))


if __name__ == "__main__":
    main()
