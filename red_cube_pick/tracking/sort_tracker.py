# tracking/sort_tracker.py
#
# ---------------------------------------------------------------------------------------------
# AI-GENERATED CODE - DISCLOSURE (ECE 4580 course AI policy)
#   First version written by Claude (Anthropic, model claude-opus-5-5) on 2026-12-07.
#   The untouched original is kept in ai_original/tracking/sort_tracker.py, so
#       diff -u ai_original/tracking/sort_tracker.py tracking/sort_tracker.py
#   shows every change made since. Record what you changed and why in AI_USE.md.
# ---------------------------------------------------------------------------------------------
#
# SORT (Bewley et al., "Simple Online and Realtime Tracking", ICIP 2016):
#   1. predict every track one frame ahead with a constant-velocity Kalman filter
#   2. cost = 1 - IoU(predicted box, detection); solve the assignment with the Hungarian
#      algorithm (scipy.optimize.linear_sum_assignment); drop pairs with IoU < iou_threshold
#   3. matched tracks: Kalman correction with the detection
#      unmatched detections: start a new (tentative) track
#      unmatched tracks: keep predicting; delete after max_age frames without a match
#   4. report a track only once it has min_hits consecutive matches (except during the first
#      min_hits frames of a sequence), and only if it was matched this frame.
#
# Kalman state (7):  x = [u, v, s, r, du, dv, ds]
#   u, v = box centre (px), s = area (px^2), r = aspect ratio w/h (assumed constant),
#   du, dv, ds = their per-frame rates. Measurement z = [u, v, s, r].
# Track.vx / Track.vy = du, dv (px/frame) - the handover "held still" check uses them.
#
# use_kalman=False (ablation): no motion model. "Prediction" is the last matched box and the
# velocity is a smoothed frame-to-frame difference of box centres (only for reporting).
#
# Check:  python -m tracking.test_trackers sort
#         python -m tracking.test_trackers sort --param use_kalman=False
import numpy as np
from scipy.optimize import linear_sum_assignment

from tracking.interface import Tracker, Track, Detection, iou  # noqa: F401


# ------------------------------------------------------------------ box <-> state conversions
def box_to_z(box):
    """(x1, y1, x2, y2) -> measurement [u, v, s, r] as a (4, 1) column."""
    x1, y1, x2, y2 = box
    w, h = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
    return np.array([[x1 + w / 2], [y1 + h / 2], [w * h], [w / h]])


def x_to_box(x):
    """Kalman state (first 4 entries) -> (x1, y1, x2, y2)."""
    u, v, s, r = (float(x[i, 0]) for i in range(4))
    s, r = max(s, 1e-6), max(r, 1e-6)
    w = np.sqrt(s * r)
    h = s / w
    return (u - w / 2, v - h / 2, u + w / 2, v + h / 2)


# ------------------------------------------------------------------ Kalman filter
class BoxKalman:
    """Constant-velocity Kalman filter on [u, v, s, r, du, dv, ds].
    Noise settings follow the original SORT implementation."""

    def __init__(self, box):
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0      # u += du, v += dv, s += ds
        self.H = np.zeros((4, 7))
        self.H[:4, :4] = np.eye(4)

        self.R = np.eye(4)
        self.R[2:, 2:] *= 10.0                                 # area / ratio measurements are noisier

        self.P = np.eye(7) * 10.0
        self.P[4:, 4:] *= 1000.0                               # velocities unknown at the start

        self.Q = np.eye(7)
        self.Q[-1, -1] *= 0.01
        self.Q[4:, 4:] *= 0.01                                 # velocities change slowly

        self.x = np.zeros((7, 1))
        self.x[:4] = box_to_z(box)

    def predict(self):
        # keep the area from going negative when it is shrinking fast
        if self.x[2, 0] + self.x[6, 0] <= 0:
            self.x[6, 0] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return x_to_box(self.x)

    def update(self, box):
        z = box_to_z(box)
        y = z - self.H @ self.x                                # innovation
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)               # Kalman gain
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    @property
    def box(self):
        return x_to_box(self.x)

    @property
    def velocity(self):
        return float(self.x[4, 0]), float(self.x[5, 0])


# ------------------------------------------------------------------ one track
class _SortTrack:
    def __init__(self, tid, det, use_kalman):
        self.id = tid
        self.use_kalman = use_kalman
        self.kf = BoxKalman(det.box) if use_kalman else None
        self.last_box = det.box
        self.score = det.score
        self.hits = 1                 # total matches
        self.hit_streak = 1           # consecutive matches
        self.age = 0                  # frames since birth
        self.time_since_update = 0
        self.vx, self.vy = (0.0, 0.0) if not use_kalman else self.kf.velocity

    def predict(self):
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0       # missed last frame: streak broken
        self.time_since_update += 1
        if self.use_kalman:
            return self.kf.predict()
        return self.last_box          # no motion model: stay where it was

    def update(self, det, smooth=0.5):
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.score = det.score
        if self.use_kalman:
            self.kf.update(det.box)
            self.vx, self.vy = self.kf.velocity
        else:
            (ox, oy), (nx, ny) = _centre(self.last_box), _centre(det.box)
            self.vx = smooth * self.vx + (1 - smooth) * (nx - ox)
            self.vy = smooth * self.vy + (1 - smooth) * (ny - oy)
            self.last_box = det.box

    @property
    def box(self):
        return self.kf.box if self.use_kalman else self.last_box

    def to_track(self):
        return Track(self.id, *self.box, score=self.score, vx=self.vx, vy=self.vy,
                     hits=self.hits, time_since_update=self.time_since_update)


def _centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


# ------------------------------------------------------------------ association
def associate(det_boxes, trk_boxes, iou_threshold):
    """Hungarian matching on 1 - IoU.
    Returns (matches [(det_i, trk_j)], unmatched_dets, unmatched_trks)."""
    if not det_boxes or not trk_boxes:
        return [], list(range(len(det_boxes))), list(range(len(trk_boxes)))
    iou_m = np.array([[iou(d, t) for t in trk_boxes] for d in det_boxes])
    rows, cols = linear_sum_assignment(-iou_m)                # maximise total IoU
    matches = [(i, j) for i, j in zip(rows, cols) if iou_m[i, j] >= iou_threshold]
    md = {i for i, _ in matches}
    mt = {j for _, j in matches}
    return (matches,
            [i for i in range(len(det_boxes)) if i not in md],
            [j for j in range(len(trk_boxes)) if j not in mt])


# ------------------------------------------------------------------ the tracker
class SortTracker(Tracker):
    DEFAULTS = dict(
        max_age=3,          # frames a track survives without a match
        min_hits=3,         # matches needed before a track is reported
        iou_threshold=0.3,  # minimum IoU for a detection-track match
        use_kalman=True,    # False = no motion model (ablation)
        report_predicted=False,  # True = also report confirmed tracks that missed this frame
    )

    def reset(self):
        self.tracks = []
        self.frame_count = 0
        self._next_id = 1

    def update(self, detections, frame=None, gt=None):
        p = self.params
        self.frame_count += 1

        # 1. predict; drop tracks whose prediction became invalid (NaN)
        predicted, alive = [], []
        for t in self.tracks:
            b = t.predict()
            if np.all(np.isfinite(b)):
                predicted.append(b)
                alive.append(t)
        self.tracks = alive

        # 2. associate
        matches, unmatched_dets, _ = associate([d.box for d in detections], predicted,
                                               p["iou_threshold"])

        # 3. correct matched tracks, start new ones
        for i, j in matches:
            self.tracks[j].update(detections[i])
        for i in unmatched_dets:
            self.tracks.append(_SortTrack(self._next_id, detections[i], p["use_kalman"]))
            self._next_id += 1

        # 4. report, then delete stale tracks
        out = []
        warmup = self.frame_count <= p["min_hits"]
        for t in self.tracks:
            confirmed = t.hit_streak >= p["min_hits"] or warmup
            if t.time_since_update == 0 and confirmed:
                out.append(t.to_track())
            elif (p["report_predicted"] and t.hits >= p["min_hits"]
                  and 0 < t.time_since_update <= p["max_age"]):
                out.append(t.to_track())
        self.tracks = [t for t in self.tracks if t.time_since_update <= p["max_age"]]
        return out
