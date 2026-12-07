# detector.py
# Picks which cube detector the rest of the code uses (config.DETECTOR):
#   "yolo" -> yolo_detect.py (deep learning, the main method)
#   "hsv"  -> detect.py      (colour segmentation, the baseline)
# Both expose find_all_cubes / find_cube / detect_stable with the same output format.
from config import DETECTOR

if DETECTOR == "yolo":
    from yolo_detect import find_all_cubes, find_cube, detect_stable  # noqa: F401
elif DETECTOR == "hsv":
    from detect import find_all_cubes, find_cube, detect_stable  # noqa: F401
else:
    raise ValueError(f"DETECTOR must be 'yolo' or 'hsv', got {DETECTOR!r}")

from detect import draw  # noqa: E402,F401  (overlay works for both)
