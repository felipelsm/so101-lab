# red_cube_pick

Two projects share this folder:
* **Robotics:** a wrist-camera SO-101 that finds a red cube, centres over it with a
  look-then-move loop and picks it up, from the table (`main.py`) or from a person's flat
  palm (`handover.py`).
* **ECE 4580 Track C (tracking):** detect red cubes in wrist-camera video and track them with
  consistent ids. Everything is here (`tracking/`), including a first version of the tracker
  (`tracking/sort_tracker.py`) and the two baselines (`tracking/baselines.py`). **Those three
  classes are AI-generated**: under the course AI policy you disclose that and document how you
  changed them. See `AI_USE.md`; the untouched AI versions are in `ai_original/tracking/`.

The arm picks up a red cube with a look-then-move loop. Runs in MuJoCo with your own IK (`simulation_code/so101_inverse_kinematics.py`)
and the hex-nut wrist camera mount, and has real-arm versions of the camera and arm classes.

**The cube detector is a deep-learning model:** YOLO11-nano with oriented boxes, fine-tuned on
red cubes. The HSV colour detector is kept as the baseline (the "colour segmentation" baseline
from the proposal). Switch with `config.DETECTOR` or `CUBE_DETECTOR=hsv`.

## How it fits together

```
camera frame -> detector (YOLO or HSV) -> cube centre + rotation
             -> servo.py   look-move loop: step = -GAIN * J^-1 * (pixel - grasp pixel)
             -> align.py   turn the wrist square to the cube, re-centre
             -> pick.py    open, descend, close, lift, check the gripper reading
```

| Real arm | Sim | Same methods |
|---|---|---|
| `camera.py` (`Camera`) | `sim/sim_core.py` (`SimCamera`) | `fresh_frame()` |
| `arm.py` (uses your `hardware_code/so101_utils.py`) | `sim/sim_core.py` (`SimArm`) | `move_to`, `move_xy`, `set_gripper`, `gripper_pos`, `cmd`, `roll` |

## Files

| File | What it does |
|---|---|
| `config.py` | Every tunable number, plus `DETECTOR` ("yolo" or "hsv") |
| `detector.py` | Picks the detector; everything else imports from here |
| `yolo_detect.py` | **Deep-learning detector.** Oriented boxes: centre, size, rotation, confidence |
| `detect.py` | HSV baseline: red mask, shape filter, centroid |
| `models/red_cube_obb.pt` | Trained YOLO weights (5.6 MB) |
| `train_yolo.py` | Fine-tunes pretrained `yolo11n-obb.pt` on the dataset |
| `eval_detectors.py` | Precision / recall of both detectors on a labeled folder |
| `my_ik.py` | Wraps your IK: mm in, degrees out, `None` if unreachable |
| `servo.py`, `align.py`, `pick.py` | The loop, the wrist alignment, the pick routine |
| `calibrate.py`, `main.py` | Grasp pixel + J calibration, and the full SEARCH-CENTER-ALIGN-PICK sequence |
| `tune_hsv.py` | HSV threshold sliders (baseline only) |
| `live_view.py` | Real camera: live detections, save/record frames for labeling, undistorted view |
| `calibrate_lens.py` | Real camera: checkerboard lens calibration -> `camera_intrinsics.json` |
| `add_real_data.py` | Merge a CVAT export into the dataset, keep a real test split |
| `arm_test.py` | Real arm: step-by-step bring-up, finds `GRIPPER_EMPTY_BELOW` and `GRASP_Z` |
| `sim/lens.py` | Bends sim images (and labels) through your calibrated lens |
| `sim/make_dataset.py` | Renders randomized wrist-camera images with automatic oriented-box labels |
| `sim/sim_world.py`, `sim/sim_core.py` | Scene, sim camera, sim arm, ground-truth boxes |
| `sim/sim_calibrate.py`, `sim/sim_main.py`, `sim/sim_trials.py` | Calibration, one run (with video), many runs |
| `handover.py` | Handover from a flat palm: watch until offered, centre, measure height, grab, wait for release |
| `sim/sim_handover.py` | Handover in the sim (a palm brings the cube in, holds it, lets go) |
| `real_trials.py` | Real arm: run + log N trials (what the robot believed vs what really happened) |
| `collect_results.py` | Results tables (Markdown) + figures (PNG) from trial logs and tracking scores |
| `sim/record_clip.py` | Tracking clips with exact ground-truth tracks (MOT format), 4 scenarios |
| `tracking/interface.py` | `Detection`, `Track`, `Tracker` contract, `make_tracker()` |
| `tracking/sort_tracker.py` | SORT tracker: Kalman filter + Hungarian matching (AI first version, see `AI_USE.md`) |
| `tracking/baselines.py` | Baselines: nearest-box and colour + Lucas-Kanade (AI first version, see `AI_USE.md`) |
| `ai_original/tracking/` | Untouched AI versions of the two files above, to diff against |
| `AI_USE.md` | AI-use disclosure and the log of your changes (course AI policy) |
| `tracking/test_trackers.py` | Behaviour tests for your tracker on synthetic scenes |
| `tracking/bounds.py` | Oracle (perfect association) and no-id bounds to compare against |
| `tracking/mot_io.py` | MOTChallenge files: sequences, gt, detections, results |
| `tracking/detect_clip.py` | Runs YOLO / HSV over sequences once and caches the detections; video -> sequence |
| `tracking/run_tracker.py` | Runs a tracker over sequences -> result files (MOT17 half-split supported) |
| `tracking/evaluate.py` | MOTA, IDF1, id switches, ... (py-motmetrics); lists the frames of each id switch |
| `tracking/ablate.py` | One-factor-at-a-time ablations -> one table |
| `tracking/visualize.py` | Video of tracks with ids, trails, ground truth, red banner on id switches |

## How the training data is made (no hand labeling)

`sim/make_dataset.py` puts the arm in a random look pose and scatters 0-3 red cubes plus
negatives: red puck, red ball, red bar, red tape strip, blue / orange / green cubes. It
randomizes lighting, table shade, the exact red, wrist roll and look height, and adds noise
and blur. MuJoCo then renders a **segmentation image** (each pixel = which object it shows),
so the pixels of each red cube are known exactly, including when a finger hides part of it.
`cv2.minAreaRect` around those pixels gives the oriented-box label. 1100 training + 200
validation images took about 6 minutes.

## Running it

From the repo root:

```bash
pip install mujoco opencv-python numpy ultralytics
# (optional) regenerate data and retrain - minutes on a GPU, ~50 min on a 2-core CPU
python red_cube_pick/sim/make_dataset.py --out dataset --n 1100 --split train --seed 1
python red_cube_pick/sim/make_dataset.py --out dataset --n 200 --split val --seed 99999
python red_cube_pick/train_yolo.py --data dataset/data.yaml --epochs 30
cp runs/red_cube/weights/best.pt red_cube_pick/models/red_cube_obb.pt

python red_cube_pick/sim/sim_calibrate.py                         # writes sim/sim_calib_yolo.json
python red_cube_pick/sim/sim_main.py --seed 300 --hard --video run.mp4
python red_cube_pick/sim/sim_trials.py --n 20 --hard
CUBE_DETECTOR=hsv python red_cube_pick/sim/sim_trials.py --n 20 --hard   # baseline
python red_cube_pick/eval_detectors.py --images dataset/images/val --labels dataset/labels/val
```

## Results (sim)

**Detection on the 200 validation images** (randomized lighting, red shades, red non-cubes;
a hit = box IoU >= 0.5 with a labeled cube), from `eval_detectors.py`:

| Detector | Precision | Recall | F1 | False alarms | Missed | Median centre error |
|---|---|---|---|---|---|---|
| HSV (baseline) | 0.614 | 0.709 | 0.658 | 118 | 77 | 1.2 px |
| **YOLO** | **0.981** | **0.955** | **0.967** | 5 | 12 | 1.2 px |

YOLO training (Ultralytics val, oriented boxes): precision 0.985, recall 0.971,
mAP50 0.978, mAP50-95 0.792 after 16 epochs on CPU.

**Full pick, 20 random trials each** (cube rotated up to +/-45 deg, blue + orange cubes, red tape):

| Scene | HSV | YOLO |
|---|---|---|
| Normal (seeds 200-219) | 20/20 (84-100%) | 20/20 (84-100%) |
| Hard: + 50 mm red disc + red ball nearby (seeds 300-319) | **7/20 (18-57%)**, grabbed the ball twice | **20/20 (84-100%)**, never grabbed a non-cube |

(Brackets: 95% Wilson interval.) In the hard scene the HSV filter accepts the round red
objects, because a circle passes the fill (0.79) and aspect (1.0) tests. The learned
detector tells a cube from a disc or ball. Caveat: all of these are sim images; real-camera
numbers have to come from real frames.

## Things the sim taught us (and that change the real-arm setup)

1. **Look height is 50 mm.** Your IK keeps the gripper pointing straight down and `wrist_flex`
   tops out around 94.5 deg, so the tool point can't go above about 80 mm.
2. **Gripper open = 25.** At 50 the moving jaw swings out horizontally.
3. **Rotated cubes need the wrist alignment step** (5/10 picks without it, 20/20 with it).
4. **One calibration works everywhere:** the grasp pixel moves less than about 1 px across the
   workspace because your IK sets `wrist_roll = shoulder_pan`.
5. **Sim-only physics fixes** in `sim_world.py` (finger pads, stiffer contacts, grasp settings).

## Tracking (ECE 4580 Track C)

```
sequences (img1/ + gt/gt.txt)          sim/record_clip.py, CVAT "MOT 1.1" export, MOT17
   -> detections cached once           tracking/detect_clip.py   (det/det_yolo.txt, det_hsv.txt)
   -> tracker                          tracking/run_tracker.py   (sort / nearest / colorlk)
   -> scores, ablations, videos        tracking/evaluate.py, ablate.py, visualize.py
   -> report tables + figures          collect_results.py
```

Commands, from `red_cube_pick/`:

```bash
pip install motmetrics
# 1. data: sim clips with ground truth (4 scenarios x 2 seeds, ~1 min each on CPU)
for s in cross occlude crowd camera; do for k in 0 1; do
  python sim/record_clip.py --scenario $s --seed $k --out ../sim_mot; done; done
#    your own clips: record with live_view.py (r), turn into a sequence, label as TRACKS
#    in CVAT, export "MOT 1.1", put its gt.txt in <seq>/gt/
python -m tracking.detect_clip --video clip01.mp4 --to-seq ../real_mot/clip01
#    MOT17: download from motchallenge.net, use the train sequences (they have gt)

# 2. cache detections
python -m tracking.detect_clip --seqs "../sim_mot/sim-*" --detector yolo
python -m tracking.detect_clip --seqs "../sim_mot/sim-*" --detector hsv

# 3. your tracker
python -m tracking.test_trackers sort                     # behaviour tests, aim for all PASS
python -m tracking.run_tracker --tracker sort --seqs "../sim_mot/sim-*" --dets det_yolo.txt
python -m tracking.run_tracker --tracker nearest --seqs "../sim_mot/sim-*" --dets det_yolo.txt
python -m tracking.run_tracker --tracker colorlk --seqs "../sim_mot/sim-*" --dets det_hsv.txt
python -m tracking.run_tracker --tracker oracle --seqs "../sim_mot/sim-*" --dets det_yolo.txt   # ceiling

# 4. scores, failure cases, ablations
python -m tracking.evaluate --results "results/*" --seqs "../sim_mot/sim-*" --min-vis 0.25 --switches --csv sim_eval.csv
python -m tracking.visualize --seq ../sim_mot/sim-cross-00 --results results/sort_det_yolo --out sort_cross.mp4
python -m tracking.ablate --tracker sort --seqs "../sim_mot/sim-*" --vary use_kalman=True,False \
    --vary max_age=1,3,5,10 --vary iou_threshold=0.1,0.3,0.5 --min-scores 0.25,0.5,0.7 \
    --dets-list det_yolo.txt,det_hsv.txt --csv ablation.csv

# 5. MOT17 (public FRCNN detections, tune on the first half, report the second half)
python -m tracking.run_tracker --tracker sort --seqs "MOT17/train/*FRCNN" --dets det.txt --half second
python -m tracking.evaluate --results "results/*secondhalf" --seqs "MOT17/train/*FRCNN" --half second
```

Reference numbers on the 8 sim clips (ground truth with visibility >= 0.25). Your SORT should
land between the floor and the ceiling; how close it gets to the oracle is the result:

| | MOTA | IDF1 | id switches | FP | FN |
|---|---|---|---|---|---|
| oracle, YOLO detections (ceiling) | 95.8 | 97.9 | 0 | 17 | 107 |
| oracle, HSV detections | 42.8 | 69.7 | 0 | 677 | 1010 |
| no ids, YOLO detections (floor) | 0.1 | 0.7 | 2822 | 17 | 107 |

What the scenarios test: `cross` one cube is lifted over another (boxes overlap: id swaps),
`occlude` a hand-sized bar hides the cubes for ~25 frames (track survival, `max_age`),
`crowd` three cubes + red non-cubes (false detections), `camera` the camera moves (motion model).

MOTP note: YOLO's boxes are the corners of a rotated box, so their axis-aligned box is a bit
bigger than the ground-truth box for a rotated cube. That raises MOTP (0.17 vs HSV 0.05) but
not the matching (IoU stays well above 0.5).

## Handover

`handover.py`: the arm looks down at `HANDOVER_XY`, the person brings the cube in on a flat palm
and holds it still. "Offered" = cube staying within `STILL_RADIUS_PX` of its average position over `HOLD_S`
(your tracker's velocity once it exists; a single-cube motion check until then). The arm then
centres, turns the wrist, measures the cube's height from its apparent size
(h = D0 (1 - s0 / s), with s0 and D0 from calibration step C), descends to `GRASP_Z + h`,
closes, waits `RELEASE_WAIT_S` for the hand to let go and lifts.

**Limit from the IK:** the gripper always points straight down and the tool can't go above
~80 mm, so the palm must be near table level (about 15 mm at most). A mid-air handover
needs an IK target with a tilted wrist (horizontal approach).
(`HANDOVER_MAX_H_MM` is 20 because the estimate reads ~5 mm high; the real limit is ~15 mm.)

Sim results (`sim/sim_handover.py --trials 10`, palm 5-12 mm up, cube rotated up to 35 deg,
1 mm hand tremor, 3 px camera noise): **10/10 handovers** (95% Wilson 72-100%), all on the first
attempt. The height estimate reads about 5 mm high (median error 5.0 mm), which the grasp
tolerates (the fingers just close a bit higher on the cube); `HANDOVER_MAX_H_MM` = 20 allows for it.
An earlier version that required every single frame to be "still" missed one offer because of
one noisy frame; checking the spread over the whole hold time fixed that.

## Real trials and the report

```bash
python real_trials.py --mode pick --n 20 --out trials_pick.jsonl          # you answer y/n per trial
python real_trials.py --mode handover --n 20 --out trials_handover.jsonl
python collect_results.py --out report_results \
    --trials "real pick=trials_pick.jsonl" "real handover=trials_handover.jsonl" \
    --tracking "sim clips=sim_eval.csv" "ablation=ablation.csv"
```

## Going to the real camera and arm

Run everything from the repo root. Each step has a check; don't move on until it passes.

| # | Do | Command | Check |
|---|---|---|---|
| 1 | Look at the camera | `python red_cube_pick/live_view.py` | Cube found most of the time? Note the confidence. |
| 2 | Calibrate the lens (checkerboard) | `python red_cube_pick/calibrate_lens.py --cols 9 --rows 6 --square 25` (add `--fisheye` if rms > 1 px) | rms < ~0.5 px; `u` in live_view shows straight lines |
| 3 | Collect real frames | `live_view.py`, press `r` while you move the cube around, different lighting, other objects in view | 150-250 frames |
| 4 | Label them | CVAT: label `red_cube`, rotated boxes, export "Ultralytics YOLO Oriented Bounding Boxes" | every red cube boxed |
| 5 | Add to the dataset | `python red_cube_pick/add_real_data.py --export cvat_export/ --dataset red_cube_dataset` | prints train / real_test counts |
| 6 | (optional) Remake sim data through your lens | `make_dataset.py ... --camera red_cube_pick/camera_intrinsics.json` | previews look bent like your camera |
| 7 | Retrain | `python red_cube_pick/train_yolo.py --data red_cube_dataset/data.yaml`, copy `best.pt` to `models/red_cube_obb.pt` | |
| 8 | Real-camera numbers | `python red_cube_pick/eval_detectors.py --images red_cube_dataset/images/real_test --labels red_cube_dataset/labels/real_test` | YOLO precision / recall on frames it never trained on |
| 9 | Arm bring-up | `python red_cube_pick/arm_test.py` | HOME within ~1 cm, directions right, sets `GRIPPER_EMPTY_BELOW` and `GRASP_Z` |
| 10 | Calibrate grasp pixel + J | `python red_cube_pick/calibrate.py` | repeatability < ~5 px, column angle ~90 deg |
| 11 | Run | `python red_cube_pick/main.py` | after `align`, the logged cube angle should be near 0. If it doubled, flip `ALIGN_SIGN` |
| 12 | Log trials | `python red_cube_pick/real_trials.py --mode pick --n 20` (then `--mode handover`) | the success table for the report |

Calibration (step 10) now also measures the camera's distance to the cube (step C, needed by
the handover). Re-run it if your `calib_*.json` is older than that.

Real-arm safety built in (`arm.py`): joints never turn faster than `MAX_JOINT_SPEED_DEG_S`
(60 deg/s), targets below `MIN_Z_MM` are refused, and closing the program keeps the motors
holding (the arm doesn't drop). `arm.close(release=True)` turns torque off; hold the arm first.

Tested here: lens calibration recovers a known synthetic lens (focal 330.3 vs 330 px,
k1 -0.321 vs -0.32); sim data and labels through that lens; the full sim pick through that
lens (3/3, hard scene); `add_real_data.py` on a fake CVAT export; `live_view.py` on a recorded
clip (28 fps on CPU); `arm_test.py` against a fake motor bus. **Not tested: anything on your
actual camera or motors.**
