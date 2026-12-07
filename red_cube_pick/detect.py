# detect.py
# Finds red cubes in a BGR image. Same steps as the guidance:
# blur -> HSV -> two red hue ranges -> open/close -> contours -> shape filter -> moment centroid.
#
# Two additions:
#   find_all_cubes() returns EVERY red cube as a box, which is what a tracker needs.
#   find_cube(..., near=(u, v)) picks the candidate closest to the last position instead of
#   the largest one, so the servo loop can't jump to a second red cube mid-approach.
import cv2
import numpy as np
from config import (RED_LOW_1, RED_HIGH_1, RED_LOW_2, RED_HIGH_2,
                    MIN_AREA_PX, MAX_AREA_PX, MIN_FILL, MIN_ASPECT, GATE_PX)

_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def red_mask(bgr):
    """Binary image: 255 where the pixel is 'red enough', 0 elsewhere."""
    blur = cv2.GaussianBlur(bgr, (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, RED_LOW_1, RED_HIGH_1) | cv2.inRange(hsv, RED_LOW_2, RED_HIGH_2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, _KERNEL)                 # remove specks
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, _KERNEL, iterations=2)  # fill highlight holes
    return m


def _square_angle(angle_deg):
    """minAreaRect angle -> rotation of a square in (-45, 45]."""
    a = angle_deg % 90.0
    return a - 90.0 if a > 45.0 else a


def find_all_cubes(bgr, mask=None):
    """Every red blob that passes the shape filter.
    Each detection: u, v (centroid px), area, angle, box (x1, y1, x2, y2), contour."""
    if mask is None:
        mask = red_mask(bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dets = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (MIN_AREA_PX <= area <= MAX_AREA_PX):
            continue
        (_, _), (w, h), ang = cv2.minAreaRect(c)
        if w < 1 or h < 1:
            continue
        fill = area / (w * h)
        aspect = min(w, h) / max(w, h)
        if fill < MIN_FILL or aspect < MIN_ASPECT:
            continue
        M = cv2.moments(c)
        x, y, bw, bh = cv2.boundingRect(c)
        dets.append(dict(u=M["m10"] / M["m00"], v=M["m01"] / M["m00"], area=area,
                         angle=_square_angle(ang), box=(x, y, x + bw, y + bh), contour=c))
    return dets


def find_cube(bgr, near=None):
    """Return (one detection or None, mask).
    near=None: the largest candidate. near=(u, v): the candidate closest to that pixel,
    and only if it is within GATE_PX (otherwise None)."""
    mask = red_mask(bgr)
    dets = find_all_cubes(bgr, mask)
    if not dets:
        return None, mask
    if near is None:
        return max(dets, key=lambda d: d["area"]), mask
    dist = [np.hypot(d["u"] - near[0], d["v"] - near[1]) for d in dets]
    k = int(np.argmin(dist))
    return (dets[k] if dist[k] <= GATE_PX else None), mask


def detect_stable(cam, n=3, near=None):
    """Look n times; return the median-centred detection, or None if seen in < half the frames."""
    hits = [d for d in (find_cube(cam.fresh_frame(), near)[0] for _ in range(n)) if d is not None]
    if len(hits) < (n + 1) // 2:
        return None
    u = float(np.median([h["u"] for h in hits]))
    v = float(np.median([h["v"] for h in hits]))
    area = float(np.median([h["area"] for h in hits]))
    angle = float(np.median([h["angle"] for h in hits]))
    return dict(u=u, v=v, area=area, angle=angle)


def draw(frame, det, target=None, all_dets=()):
    """Debug overlay: every candidate (thin), the chosen cube, the target pixel, the error arrow."""
    for d in all_dets:
        x1, y1, x2, y2 = d["box"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 255), 1)
    if det is not None and "contour" in det:
        cv2.drawContours(frame, [det["contour"]], -1, (0, 255, 0), 2)
    if det is not None and "corners" in det:
        cv2.polylines(frame, [det["corners"].reshape(-1, 1, 2)], True, (0, 255, 0), 2)
        if "conf" in det:
            cv2.putText(frame, f"{det['conf']:.2f}", (int(det["u"]) + 8, int(det["v"]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    if det is not None:
        cv2.circle(frame, (int(det["u"]), int(det["v"])), 5, (0, 255, 0), -1)
    if target is not None:
        tu, tv = int(target[0]), int(target[1])
        cv2.drawMarker(frame, (tu, tv), (255, 0, 255), cv2.MARKER_CROSS, 20, 2)
        if det is not None:
            cv2.arrowedLine(frame, (int(det["u"]), int(det["v"])), (tu, tv), (255, 0, 255), 1)
    return frame


if __name__ == "__main__":
    # Live test on the real camera: image + mask side by side.
    import json
    import os
    from camera import Camera
    from config import CALIB_FILE
    target = json.load(open(CALIB_FILE))["grasp_px"] if os.path.exists(CALIB_FILE) else None
    cam = Camera()
    while True:
        f = cam.fresh_frame(flush=0)
        det, mask = find_cube(f)
        draw(f, det, target, find_all_cubes(f, mask))
        cv2.imshow("detect", np.hstack([f, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
