# my_ik.py
# Thin wrapper around YOUR geometric IK (simulation_code/so101_inverse_kinematics.py).
# The red-cube code works in mm; your IK works in meters and returns NaN when the
# triangle can't close. This converts units and turns "unreachable" into None.
import sys
from pathlib import Path
import numpy as np

_SIM_CODE = Path(__file__).resolve().parents[1] / "simulation_code"
if str(_SIM_CODE) not in sys.path:
    sys.path.insert(0, str(_SIM_CODE))
from so101_inverse_kinematics import get_inverse_kinematics  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# Joint limits in degrees (same numbers as your data_analysis/workspace_analysis.py)
JOINT_LIMITS = {
    "shoulder_pan": (-109.95, 109.95),
    "shoulder_lift": (-99.69, 99.69),
    "elbow_flex": (-96.83, 96.83),
    "wrist_flex": (-94.54, 94.54),
    "wrist_roll": (-157.0, 162.7),
}


def ik(x, y, z):
    """(x, y, z) in mm, base frame -> {joint: degrees} with the gripper pointing down, or None."""
    with np.errstate(invalid="ignore"):
        q = get_inverse_kinematics([x / 1000.0, y / 1000.0, z / 1000.0])
    out = {}
    for j in JOINTS:
        a = float(q[j])
        lo, hi = JOINT_LIMITS[j]
        if np.isnan(a) or not (lo <= a <= hi):
            return None
        out[j] = a
    return out
