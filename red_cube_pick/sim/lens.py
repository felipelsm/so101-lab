# lens.py
# Makes the sim wrist camera look through YOUR real lens.
#
# MuJoCo renders a perfect pinhole image. A real wide lens bends it: points far from the
# centre get pulled inwards (barrel distortion). Given the K and D that calibrate_lens.py
# measured, this builds a lookup table: for every pixel of the REAL (distorted) image, which
# pixel of a pinhole render shows the same direction in space. cv2.remap then turns any
# render into what the real camera would see. The same table is applied to the segmentation
# image, so dataset labels follow the bent cube exactly.
#
# For each real pixel p:
#   1. undistort p with (K, D)  ->  a direction (x, y) = (X/Z, Y/Z) in the camera
#   2. find that direction in a pinhole render with focal length f and centre (W/2, H/2):
#        u = W/2 + f * x,   v = H/2 + f * y
# f is chosen so the render covers ~99.5% of the real field of view; the few outermost
# corner pixels of a very wide lens come out black, like the vignetting of a real fisheye.
import json
from pathlib import Path

import cv2
import numpy as np


def load_intrinsics(path):
    c = json.load(open(path))
    return c["model"], np.array(c["K"], float), np.array(c["D"], float), tuple(c["image_size"])


def build_maps(path, W, H):
    """Returns (render_fovy_deg, map_x, map_y) for rendering at W x H."""
    model, K, D, size = load_intrinsics(path)
    if size != (W, H):                       # scale K if calibrated at another resolution
        sx, sy = W / size[0], H / size[1]
        K = K.copy()
        K[0] *= sx
        K[1] *= sy
    us, vs = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    pts = np.stack([us.ravel(), vs.ravel()], axis=1).reshape(-1, 1, 2)
    if model == "fisheye":
        norm = cv2.fisheye.undistortPoints(pts, K, D.reshape(-1, 1))
    else:
        norm = cv2.undistortPoints(pts, K, D)
    x, y = norm[:, 0, 0], norm[:, 0, 1]
    f = min((W / 2) / np.quantile(np.abs(x), 0.995), (H / 2) / np.quantile(np.abs(y), 0.995))
    map_x = (W / 2 + f * x).reshape(H, W).astype(np.float32)
    map_y = (H / 2 + f * y).reshape(H, W).astype(np.float32)
    fovy = float(np.degrees(2 * np.arctan((H / 2) / f)))
    if fovy > 170:
        raise ValueError("lens is too wide for a pinhole render - check the calibration")
    return fovy, map_x, map_y


def distort(img, maps, nearest=False):
    _, mx, my = maps
    return cv2.remap(img, mx, my, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)


if __name__ == "__main__":
    import sys
    fovy, mx, my = build_maps(sys.argv[1], 640, 480)
    print(f"render the sim camera at fovy = {fovy:.1f} deg, then remap")
    print(Path(sys.argv[1]).resolve())
