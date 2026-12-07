# tracking/baselines.py   (the two baselines from the proposal)
#
# ---------------------------------------------------------------------------------------------
# AI-GENERATED CODE - DISCLOSURE (ECE 4580 course AI policy)
#   First version written by Claude (Anthropic, model claude-opus-5-5) on 2026-12-07.
#   The untouched original is kept in ai_original/tracking/baselines.py, so
#       diff -u ai_original/tracking/baselines.py tracking/baselines.py
#   shows every change made since. Record what you changed and why in AI_USE.md.
# ---------------------------------------------------------------------------------------------
#
# NearestBoxTracker ("frame-by-frame" baseline)
#   No motion model, no memory beyond the previous frame, no assignment solver: detection /
#   previous-box pairs are taken greedily, closest centres first, if within max_dist_px; any
#   detection left over gets a new id. Expected test results: it FAILS the 3-frame-gap test
#   (no memory of missed frames) and the one-frame false-alarm test (no min_hits). That is
#   the point: it shows what prediction + global matching + track management buy you.
#
# ColorLKTracker ("colour segmentation + Lucas-Kanade" baseline)
#   Meant for HSV detections:  run_tracker --tracker colorlk --dets det_hsv.txt
#   Each track keeps up to n_points Shi-Tomasi corners inside its box. Every frame:
#     a. move each track's box by the median sparse optical-flow displacement of its points
#        (cv2.calcOpticalFlowPyrLK, previous grey frame -> this grey frame, forward-backward
#        checked). Without an image (frame=None) the box coasts on its last velocity,
#        measured from detection to detection.
#     b. match detections to the moved boxes by IoU (Hungarian, like SORT so the comparison
#        is about the motion model, not the solver); matched boxes snap to the detection and
#        re-seed their corners.
#     c. unmatched detections start tracks; tracks unmatched for more than max_age frames die.
#   Reporting: confirmed tracks (min_hits matches) that were matched this frame, plus - if
#   report_flow - confirmed tracks the flow is still following without a detection.
#
# Check:  python -m tracking.test_trackers nearest
#         python -m tracking.test_trackers colorlk      (no images in the tests: flow is off)
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from tracking.interface import Tracker, Track, Detection, iou  # noqa: F401


def _centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


# =============================================================================================
class NearestBoxTracker(Tracker):
    DEFAULTS = dict(max_dist_px=60.0)

    def reset(self):
        self.prev = []            # [(id, box, vx, vy)] from the previous frame
        self._next_id = 1

    def update(self, detections, frame=None, gt=None):
        maxd = self.params["max_dist_px"]
        pairs = []
        for i, d in enumerate(detections):
            cx, cy = d.center
            for j, (_, pb, _, _) in enumerate(self.prev):
                px, py = _centre(pb)
                dist = np.hypot(cx - px, cy - py)
                if dist <= maxd:
                    pairs.append((dist, i, j))
        pairs.sort()

        taken_d, taken_p, assigned = set(), set(), {}
        for _, i, j in pairs:                       # greedy: closest pairs first
            if i not in taken_d and j not in taken_p:
                taken_d.add(i)
                taken_p.add(j)
                assigned[i] = j

        out, new_prev = [], []
        for i, d in enumerate(detections):
            if i in assigned:
                tid, pb, _, _ = self.prev[assigned[i]]
                (ox, oy), (nx, ny) = _centre(pb), d.center
                vx, vy = nx - ox, ny - oy
            else:
                tid, vx, vy = self._next_id, None, None
                self._next_id += 1
            out.append(Track(tid, *d.box, score=d.score, vx=vx, vy=vy, hits=1))
            new_prev.append((tid, d.box, vx, vy))
        self.prev = new_prev
        return out


# =============================================================================================
class _LKTrack:
    def __init__(self, tid, det):
        self.id = tid
        self.box = det.box
        self.score = det.score
        self.points = None          # (N, 1, 2) float32 corners inside the box
        self.vx = self.vy = 0.0
        self.hits = 1
        self.time_since_update = 0
        self.flow_ok = False        # did optical flow follow it this frame?
        self.last_det_box = det.box # last matched detection (velocity fallback without images)
        self.frames_since_det = 0

    def to_track(self):
        return Track(self.id, *self.box, score=self.score, vx=self.vx, vy=self.vy,
                     hits=self.hits, time_since_update=self.time_since_update)


class ColorLKTracker(Tracker):
    DEFAULTS = dict(
        max_age=5,           # frames a track survives without a detection
        iou_threshold=0.3,   # minimum IoU for a detection-track match
        n_points=30,         # corners tracked per box
        min_hits=3,          # matches before a track is reported (same rule as SORT)
        min_flow_points=4,   # fewer surviving points than this = flow lost
        fb_max_px=1.0,       # forward-backward error limit for a flow point
        report_flow=True,    # report confirmed tracks the flow follows without a detection
    )

    LK = dict(winSize=(15, 15), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))

    def reset(self):
        self.tracks = []
        self.prev_gray = None
        self.frame_count = 0
        self._next_id = 1

    # ---------------------------------------------------------------- helpers
    def _seed(self, tr, gray):
        """Pick corners inside the track's box (shrunk a little to stay off the background)."""
        tr.points = None
        if gray is None:
            return
        h, w = gray.shape
        x1, y1, x2, y2 = tr.box
        mx, my = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        x1, y1 = int(max(0, x1 + mx)), int(max(0, y1 + my))
        x2, y2 = int(min(w, x2 - mx)), int(min(h, y2 - my))
        if x2 - x1 < 3 or y2 - y1 < 3:
            return
        mask = np.zeros_like(gray)
        mask[y1:y2, x1:x2] = 255
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=self.params["n_points"], qualityLevel=0.01,
                                      minDistance=3, mask=mask)
        if pts is None or len(pts) < self.params["min_flow_points"]:
            # a flat red face has few corners: fall back to a small grid
            xs = np.linspace(x1, x2 - 1, 4)
            ys = np.linspace(y1, y2 - 1, 4)
            pts = np.array([[[x, y]] for y in ys for x in xs], np.float32)
        tr.points = pts.astype(np.float32)

    def _flow(self, gray):
        """Move every track's box by the median LK displacement of its points."""
        p = self.params
        for tr in self.tracks:
            tr.flow_ok = False
            if gray is None or self.prev_gray is None or tr.points is None:
                # no images: coast on the last velocity
                x1, y1, x2, y2 = tr.box
                tr.box = (x1 + tr.vx, y1 + tr.vy, x2 + tr.vx, y2 + tr.vy)
                continue
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, tr.points, None, **self.LK)
            p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **self.LK)
            fb = np.linalg.norm((tr.points - p0r).reshape(-1, 2), axis=1)
            good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < p["fb_max_px"])
            if good.sum() < p["min_flow_points"]:
                tr.points = None
                tr.vx = tr.vy = 0.0
                continue
            d = np.median((p1 - tr.points).reshape(-1, 2)[good], axis=0)
            tr.vx, tr.vy = float(d[0]), float(d[1])
            x1, y1, x2, y2 = tr.box
            tr.box = (x1 + tr.vx, y1 + tr.vy, x2 + tr.vx, y2 + tr.vy)
            tr.points = p1[good].reshape(-1, 1, 2)
            tr.flow_ok = True

    # ---------------------------------------------------------------- main step
    def update(self, detections, frame=None, gt=None):
        p = self.params
        self.frame_count += 1
        gray = None
        if frame is not None:
            gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for tr in self.tracks:
            tr.time_since_update += 1
            tr.frames_since_det += 1
        self._flow(gray)

        # associate detections with the flowed boxes
        matched_d, matched_t = set(), set()
        if detections and self.tracks:
            m = np.array([[iou(d.box, t.box) for t in self.tracks] for d in detections])
            rows, cols = linear_sum_assignment(-m)
            for i, j in zip(rows, cols):
                if m[i, j] >= p["iou_threshold"]:
                    tr, d = self.tracks[j], detections[i]
                    if not tr.flow_ok:
                        # no flow this frame: velocity = detection displacement per frame
                        (ox, oy), (nx, ny) = _centre(tr.last_det_box), d.center
                        n = max(tr.frames_since_det, 1)
                        tr.vx = 0.5 * tr.vx + 0.5 * (nx - ox) / n
                        tr.vy = 0.5 * tr.vy + 0.5 * (ny - oy) / n
                    tr.last_det_box, tr.frames_since_det = d.box, 0
                    tr.box, tr.score = d.box, d.score
                    tr.hits += 1
                    tr.time_since_update = 0
                    self._seed(tr, gray)
                    matched_d.add(i)
                    matched_t.add(j)

        for i, d in enumerate(detections):
            if i not in matched_d:
                tr = _LKTrack(self._next_id, d)
                self._next_id += 1
                self._seed(tr, gray)
                self.tracks.append(tr)

        out = []
        warmup = self.frame_count <= p["min_hits"]
        for tr in self.tracks:
            confirmed = tr.hits >= p["min_hits"] or warmup
            if not confirmed:
                continue
            if tr.time_since_update == 0:
                out.append(tr.to_track())
            elif p["report_flow"] and tr.flow_ok and tr.time_since_update <= p["max_age"]:
                out.append(tr.to_track())

        self.tracks = [t for t in self.tracks if t.time_since_update <= p["max_age"]]
        self.prev_gray = gray
        return out
