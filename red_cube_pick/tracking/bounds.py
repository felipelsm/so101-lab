# tracking/bounds.py
# Two reference "trackers" that are NOT tracking methods: they bracket your results.
#
#   OracleTracker   cheats: gives each detection the id of the ground-truth object it overlaps.
#                   Its score is the best ANY tracker could do with these detections, so
#                   (oracle - SORT) = what association costs you, and (100% - oracle) = what
#                   the detector costs you. This is the "oracle substitution" experiment.
#   NoIdTracker     gives every detection a brand-new id every frame: the floor for IDF1 and
#                   the ceiling for id switches.
from tracking.interface import Tracker, Track, iou


class OracleTracker(Tracker):
    DEFAULTS = dict(min_iou=0.5)

    def reset(self):
        self._next_fake = 10 ** 6       # ids for detections that match no ground truth

    def update(self, detections, frame=None, gt=None):
        if gt is None:
            raise ValueError("OracleTracker needs gt=[(id, box), ...] (only works on labeled data)")
        pairs = sorted(((iou(d.box, b), i, gid) for i, d in enumerate(detections) for gid, b in gt),
                       reverse=True)
        used_d, used_g, ids = set(), set(), {}
        for v, i, gid in pairs:
            if v < self.params["min_iou"]:
                break
            if i not in used_d and gid not in used_g:
                used_d.add(i); used_g.add(gid); ids[i] = gid
        out = []
        for i, d in enumerate(detections):
            if i not in ids:
                self._next_fake += 1
                ids[i] = self._next_fake
            out.append(Track(ids[i], *d.box, score=d.score, hits=1))
        return out


class NoIdTracker(Tracker):
    DEFAULTS = {}

    def reset(self):
        self._next = 0

    def update(self, detections, frame=None, gt=None):
        out = []
        for d in detections:
            self._next += 1
            out.append(Track(self._next, *d.box, score=d.score, hits=1))
        return out
