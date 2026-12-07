# arm.py (real arm)
# The rest of the code only calls: move_to(x, y, z), move_xy(dx, dy), set_gripper(v),
# gripper_pos(), cmd (last commanded xyz in mm), close().
# The sim version (sim/sim_arm.py) has exactly the same methods.
#
# This version uses YOUR hardware code (hardware_code/so101_utils.py: load_calibration and
# setup_motors on a FeetechMotorsBus in degrees), not LeRobot's SO101Follower class.
# Not tested on hardware from here: run arm_test.py first, it walks through every method.
#
# Safety: every move is slowed down so no joint turns faster than MAX_JOINT_SPEED_DEG_S, and
# targets below MIN_Z_MM are refused. close() keeps the motors holding by default; pass
# release=True only when you are holding the arm (with torque off it drops).
import math
import sys
import time
from pathlib import Path
import numpy as np
from config import (INTERP_STEPS, STEP_DT, JOINT_TOL_DEG, MOVE_TIMEOUT, SETTLE_S,
                    GRIPPER_OPEN, ROBOT_NAME, MAX_JOINT_SPEED_DEG_S, MIN_Z_MM)

_HW = Path(__file__).resolve().parents[1] / "hardware_code"
if str(_HW) not in sys.path:
    sys.path.insert(0, str(_HW))

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


class Arm:
    def __init__(self, port, ik_fn):
        from so101_utils import load_calibration, setup_motors
        self.bus = setup_motors(load_calibration(ROBOT_NAME), port)
        self.ik = ik_fn          # (x, y, z) mm -> {joint: deg} or None
        self.cmd = None          # last commanded (x, y, z), mm
        self.roll = 0.0          # extra wrist_roll (deg) on top of your IK (set by align.py)
        self.grip = GRIPPER_OPEN

    # ---------- low level ----------
    def _read(self):
        return self.bus.sync_read("Present_Position")

    def joints(self):
        p = self._read()
        return {j: float(p[j]) for j in JOINTS}

    def gripper_pos(self):
        return float(self._read()["gripper"])

    def _send(self, q, grip):
        goal = {j: float(q[j]) for j in JOINTS}
        goal["gripper"] = float(grip)
        self.bus.sync_write("Goal_Position", goal, normalize=True)

    def _send_smooth(self, q_target, grip_target):
        q0, g0 = self.joints(), self.gripper_pos()
        # enough steps that the biggest joint change stays under the speed limit
        biggest = max(abs(q_target[j] - q0[j]) for j in JOINTS)
        steps = max(INTERP_STEPS, math.ceil(biggest / (MAX_JOINT_SPEED_DEG_S * STEP_DT)))
        for k in range(1, steps + 1):
            s = k / steps
            self._send({j: q0[j] + s * (q_target[j] - q0[j]) for j in JOINTS},
                       g0 + s * (grip_target - g0))
            time.sleep(STEP_DT)

    def _wait(self, q_target):
        t0 = time.time()
        while time.time() - t0 < MOVE_TIMEOUT:
            cur = self.joints()
            if all(abs(cur[j] - q_target[j]) < JOINT_TOL_DEG for j in JOINTS):
                break
            time.sleep(0.03)
        time.sleep(SETTLE_S)

    # ---------- what the rest of the code uses ----------
    def _ik(self, x, y, z):
        q = self.ik(x, y, z)
        if q is not None:
            q = dict(q, wrist_roll=q["wrist_roll"] + self.roll)
        return q

    def move_to(self, x, y, z):
        if z < MIN_Z_MM:
            raise ValueError(f"refusing z = {z:.1f} mm (below MIN_Z_MM = {MIN_Z_MM})")
        q = self._ik(x, y, z)
        if q is None:
            raise ValueError(f"IK: unreachable target {(x, y, z)}")
        self._send_smooth(q, self.grip)
        self._wait(q)
        self.cmd = np.array([x, y, z], dtype=float)

    def move_xy(self, dx, dy):
        x, y, z = self.cmd
        self.move_to(x + dx, y + dy, z)

    def set_gripper(self, value, wait=0.8):
        self.grip = float(value)
        # before any move_to there is no commanded pose yet: hold the joints where they are
        q = self._ik(*self.cmd) if self.cmd is not None else self.joints()
        self._send_smooth(q, self.grip)
        time.sleep(wait)

    def wait(self, seconds):
        time.sleep(seconds)

    def close(self, release=False):
        """Disconnect. release=False keeps the motors holding the current pose (safe);
        release=True turns torque off, so the arm goes limp and falls - hold it first."""
        if release:
            self.bus.disable_torque()
        try:
            self.bus.disconnect(disable_torque=release)
        except TypeError:                     # older LeRobot without that argument
            if release:
                self.bus.disconnect()
