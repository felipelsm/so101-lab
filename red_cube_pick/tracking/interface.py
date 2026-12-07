# tracking/interface.py
# The contract every tracker follows, so the same runner, evaluation, ablations and the arm's
# handover code work with any of them:
#
#   tracker = make_tracker("sort", max_age=3)      # or "nearest", "colorlk", "oracle", "noid"
#   tracker.reset()                                # at the start of every sequence
#   for each frame:
#       tracks = tracker.update(detections, frame) # detections: list[Detection]
#       # tracks: list[Track] - only CONFIRMED tracks that were matched (or predicted) this frame
#
# Coordinates are pixels, boxes are (x1, y1, x2, y2). Frame numbers start at 1 (MOT convention).
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0
    cls: int = 0
    angle: float = 0.0          # cube rotation from the OBB detector (deg), 0 if unknown

    @property
    def box(self):
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def center(self):
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


@dataclass
class Track:
    id: int
    x1: float
    y1: float
    x2: float
    y2: float
    score: float = 1.0
    # Box-centre velocity in px/frame. Trackers with a motion model (SORT's Kalman filter)
    # should fill these in; the arm's handover check uses them to decide "held still".
    vx: Optional[float] = None
    vy: Optional[float] = None
    hits: int = 0                # how many frames this track has been matched
    time_since_update: int = 0   # 0 = matched to a detection this frame

    @property
    def box(self):
        return (self.x1, self.y1, self.x2, self.y2)

    @property
    def center(self):
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)


class Tracker:
    """Base class. Subclasses set DEFAULTS and implement update()."""
    DEFAULTS: dict = {}

    def __init__(self, **params):
        unknown = set(params) - set(self.DEFAULTS)
        if unknown:
            raise TypeError(f"{type(self).__name__}: unknown parameter(s) {sorted(unknown)}; "
                            f"known: {sorted(self.DEFAULTS)}")
        self.params = {**self.DEFAULTS, **params}
        self.reset()

    def reset(self):
        """Forget all tracks (new sequence). Track ids may restart at 1."""
        raise NotImplementedError

    def update(self, detections, frame=None, gt=None):
        """One frame in, current tracks out.
        detections: list[Detection]
        frame:      the BGR image (only image-based trackers like Lucas-Kanade need it)
        gt:         ground truth [(id, box), ...] - only the oracle bound uses it
        returns:    list[Track]"""
        raise NotImplementedError


def make_tracker(name, **params):
    if name == "sort":
        from tracking.sort_tracker import SortTracker
        return SortTracker(**params)
    if name == "nearest":
        from tracking.baselines import NearestBoxTracker
        return NearestBoxTracker(**params)
    if name == "colorlk":
        from tracking.baselines import ColorLKTracker
        return ColorLKTracker(**params)
    if name == "oracle":
        from tracking.bounds import OracleTracker
        return OracleTracker(**params)
    if name == "noid":
        from tracking.bounds import NoIdTracker
        return NoIdTracker(**params)
    raise ValueError(f"unknown tracker {name!r}")


TRACKERS = ["sort", "nearest", "colorlk", "oracle", "noid"]


def iou(a, b):
    """IoU of two (x1, y1, x2, y2) boxes. Shared helper (not tracking logic)."""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0
