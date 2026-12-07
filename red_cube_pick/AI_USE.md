# AI use disclosure (ECE 4580 course AI policy)

> "It is acceptable for students to use generative AI in the making of their programs/algorithms
> if they make this use evident and explicit, and show how it was later changed to achieve the
> final refactoring, which is of their own intellectual property."

This file covers both parts of that policy. Section 1 says what the AI wrote. Section 2 is where
you record how you changed it.

## 1. What was generated with AI

Tool: Claude (Anthropic), claude.ai, December 2026.

| Part | Files | AI role |
|---|---|---|
| Tracker (Track C core) | `tracking/sort_tracker.py` | Entire first version: Kalman filter, IoU + Hungarian association, track birth/death, `min_hits`, velocity output, `use_kalman` / `report_predicted` switches |
| Baselines | `tracking/baselines.py` | Entire first version of `NearestBoxTracker` and `ColorLKTracker` |
| Tracking harness | `tracking/` (all other files), `sim/record_clip.py` | Interface, MOT I/O, runner, evaluation wrapper, ablations, visualisation, tests, oracle/no-id bounds, sim clip recorder |
| Detection | `sim/make_dataset.py`, `train_yolo.py`, `yolo_detect.py`, `eval_detectors.py`, `add_real_data.py` | Dataset generator, training script, detector wrapper, evaluation |
| Robotics | `servo.py`, `align.py`, `pick.py`, `handover.py`, `arm.py`, `arm_test.py`, `calibrate*.py`, `live_view.py`, `sim/` | Look-then-move pick loop, bring-up and calibration tools, simulator glue |

Not AI-generated: your IK/FK and MuJoCo model (`simulation_code/`), your hardware setup
(`hardware_code/`).

The AI versions of the tracker files are saved unchanged in `ai_original/tracking/`.
**Do not edit those copies.** They are the "before" that your changes are measured against.

## 2. How to show your changes

See every change:

```bash
diff -u ai_original/tracking/sort_tracker.py tracking/sort_tracker.py
diff -u ai_original/tracking/baselines.py    tracking/baselines.py
```

Better: commit the AI version first and each refactor separately, so the history shows each step:

```bash
git add tracking/ ai_original/ AI_USE.md && git commit -m "AI-generated first version of trackers (see AI_USE.md)"
# ...your change...
git commit -am "Refactor: <what and why>"
```

Run the tests after every change: `python -m tracking.test_trackers sort` (AI version: 7/7).

### Change log (fill in as you go)

| # | Date | File / function | What you changed | Why | Effect (tests, MOTA/IDF1) |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |

Changes that make the algorithm your own, beyond renaming and moving code:

* Re-derive the Kalman model yourself and justify `Q`, `R` and `P` for 15 fps wrist-camera cubes;
  the AI copied SORT's pedestrian values.
* Change the association step, for example add a centre-distance gate or a second matching round
  for low-confidence detections (ByteTrack-style).
* Use the OBB angle (`Detection.angle`) in the state or in the cost.
* Add your own ablations (add the parameter to `DEFAULTS`, then `ablate.py --vary`).

## 3. AI version results (for the "before" column)

Sim clips (8 sequences, YOLO detections unless noted, min visibility 0.25). These were computed
with a stand-in scorer while motmetrics was unavailable. Re-run `tracking/evaluate.py` and use
its numbers in the report.

| Tracker | MOTA | IDF1 | ID switches |
|---|---|---|---|
| Oracle (ceiling) | 95.8 | 97.9 | 0 |
| SORT | 95.6 | 80.5 | 9 |
| SORT, Kalman off | 95.2 | 75.3 | 11 |
| Nearest box | 95.4 | 73.3 | 12 |
| Colour + LK (HSV dets) | 42.6 | 39.4 | 29 |
| No ids (floor) | 0.1 | 0.7 | 2822 |
