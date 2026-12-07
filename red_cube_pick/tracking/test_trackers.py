# tracking/test_trackers.py
# Behaviour tests for YOUR tracker on small synthetic scenes with known answers. They test
# what the tracker must do (keep ids, survive short gaps, ignore one-frame false alarms...),
# not how. Run from red_cube_pick/:
#
#   python -m tracking.test_trackers sort
#   python -m tracking.test_trackers sort --param use_kalman=False   (see what breaks)
#   python -m tracking.test_trackers nearest
#   python -m tracking.test_trackers oracle      (self-check: passes all but the false-alarm
#                                                 test, since the oracle has no min_hits rule)
#
# Scenes use 40x40 px boxes. "obj" = a ground-truth object; a reported track belongs to the
# object it overlaps with IoU > 0.5.
import argparse
from collections import defaultdict

from tracking.interface import Detection, make_tracker, iou

SIZE = 40


def box(cx, cy):
    return (cx - SIZE / 2, cy - SIZE / 2, cx + SIZE / 2, cy + SIZE / 2)


def run(tracker, frames):
    """frames: list of [(obj_id or None, box), ...] per frame (None = false alarm).
    Returns {frame: [(track_id, obj_id or None, track)]}"""
    tracker.reset()
    out = {}
    for k, objs in enumerate(frames, start=1):
        dets = [Detection(*b) for _, b in objs]
        gt = [(o, b) for o, b in objs if o is not None]
        tracks = tracker.update(dets, frame=None, gt=gt)
        rows = []
        for t in tracks:
            best = max(((iou(t.box, b), o) for o, b in objs), default=(0, None))
            rows.append((t.id, best[1] if best[0] > 0.5 else None, t))
        out[k] = rows
    return out


def ids_of(result, obj):
    return [tid for rows in result.values() for tid, o, _ in rows if o == obj]


# ---------------- scenes ----------------
def scene_straight(n=30, v=8):
    return [[(1, box(60 + v * k, 200))] for k in range(n)]


def scene_gap(n=30, v=8, gap=(12, 13, 14)):
    return [[] if k + 1 in gap else [(1, box(60 + v * k, 200))] for k in range(n)]


def scene_crossing(n=40, v=8):
    # two objects moving toward each other, 15 px apart vertically, overlapping mid-way
    return [[(1, box(60 + v * k, 200)), (2, box(60 + v * (n - 1) - v * k, 215))] for k in range(n)]


def scene_false_alarm(n=30, v=8):
    fr = scene_straight(n, v)
    fr[9] = fr[9] + [(None, box(500, 400))]          # one-frame false alarm at frame 10
    return fr


def scene_leave_return(n=40):
    # object visible frames 1-15, gone 16-25, a different object appears at the same spot 26-40
    return [[(1, box(300, 200))] if k < 15 else ([] if k < 25 else [(2, box(300, 200))])
            for k in range(n)]


def check(name, ok, why):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {why}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tracker")
    ap.add_argument("--param", action="append", default=[], help="name=value, e.g. max_age=5")
    a = ap.parse_args()
    params = {}
    for p in a.param:
        k, v = p.split("=")
        params[k] = eval(v, {}, {})          # numbers / True / False
    try:
        t = make_tracker(a.tracker, **params)
    except NotImplementedError as e:
        raise SystemExit(f"{e}  -> write it first (see the comments in that file)")
    print(f"tracker {a.tracker} {t.params}")
    passed = []

    r = run(t, scene_straight())
    ids = ids_of(r, 1)
    passed.append(check("straight line", len(set(ids)) == 1 and len(ids) >= 25,
                        f"one object for 30 frames -> ids {sorted(set(ids))}, reported in {len(ids)} frames "
                        f"(want exactly 1 id, >= 25 frames)"))

    r = run(t, scene_gap())
    before = set(tid for k, rows in r.items() if k < 12 for tid, o, _ in rows if o == 1)
    after = set(tid for k, rows in r.items() if k > 14 for tid, o, _ in rows if o == 1)
    passed.append(check("3-frame gap", len(before) == 1 and before == after,
                        f"detections missing frames 12-14 while moving 8 px/frame -> ids before {sorted(before)}, "
                        f"after {sorted(after)} (want the same single id; needs prediction + max_age >= 3)"))

    r = run(t, scene_crossing())
    i1, i2 = set(ids_of(r, 1)), set(ids_of(r, 2))
    passed.append(check("crossing", len(i1) == 1 and len(i2) == 1 and not (i1 & i2),
                        f"two objects pass each other -> obj1 ids {sorted(i1)}, obj2 ids {sorted(i2)} "
                        f"(want one id each, different)"))

    r = run(t, scene_false_alarm())
    fa = [tid for rows in r.values() for tid, o, _ in rows if o is None]
    passed.append(check("one-frame false alarm", not fa,
                        f"a detection that appears in a single frame -> reported tracks {fa or 'none'} "
                        f"(want none; that's what min_hits is for)"))

    r = run(t, scene_leave_return())
    i1, i2 = set(ids_of(r, 1)), set(ids_of(r, 2))
    passed.append(check("leave and new object", i1 and i2 and not (i1 & i2),
                        f"object gone for 10 frames, a new one appears in the same place -> ids {sorted(i1)} "
                        f"then {sorted(i2)} (want a NEW id: old track deleted after max_age)"))

    r = run(t, scene_straight())
    vel = [tr.vx for rows in r.values() for _, o, tr in rows if o == 1 and tr.vx is not None]
    if not vel:
        print("  [INFO] velocity: Track.vx is not filled in (the handover check needs it)")
    else:
        passed.append(check("velocity", abs(vel[-1] - 8) < 1.5,
                            f"object moves +8 px/frame -> last reported vx = {vel[-1]:.2f}"))

    all_ids = defaultdict(set)
    for scene in (scene_crossing(), scene_leave_return()):
        r = run(t, scene)
        for rows in r.values():
            for tid, o, _ in rows:
                if o is not None:
                    all_ids[tid].add(o)
    passed.append(check("ids never reused", all(len(v) == 1 for v in all_ids.values()),
                        "an id never jumps to a different object"))

    print(f"\n{sum(passed)}/{len(passed)} passed")


if __name__ == "__main__":
    main()
