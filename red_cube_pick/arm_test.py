# arm_test.py
# Step-by-step hardware bring-up for the red-cube pick. Run it BEFORE calibrate.py / main.py.
# It checks the pieces one at a time and tells you which config.py numbers to change.
#
#   python red_cube_pick/arm_test.py            # all steps, in order
#   python red_cube_pick/arm_test.py --step 4   # just one step
#
# Steps
#   1  connect, read the joints, and where your FK says the tool is
#   2  move to HOME (slowly) - check with a ruler that the tool is where it should be
#   3  +x / +y test moves - check the arm moves the direction the code thinks
#   4  gripper readings: open, closed on nothing, closed on the cube -> GRIPPER_EMPTY_BELOW
#   5  grasp height: lower the open gripper step by step next to the cube -> GRASP_Z
#
# Before you start: clear the table, keep a hand near the power switch, and have the cube
# and a ruler ready. Ctrl+C stops the script; the motors keep holding their last position.
import argparse
import sys
from pathlib import Path

import numpy as np

from config import (PORT, HOME_XYZ, LOOK_Z, GRIPPER_OPEN, GRIPPER_CLOSED, APPROACH_MM,
                    GRASP_Z, MIN_Z_MM)
from my_ik import ik

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation_code"))
from so101_forward_kinematics import get_forward_kinematics  # noqa: E402  (your FK)


def ask(msg):
    return input(f"\n>>> {msg} ").strip().lower()


def tool_mm(arm):
    q = arm.joints()
    q["gripper"] = arm.gripper_pos()
    p, _ = get_forward_kinematics(q)
    return np.asarray(p).ravel() * 1000


def step1(arm):
    print("\n=== 1. connection ===")
    q = arm.joints()
    for j, v in q.items():
        print(f"  {j:14s} {v:8.2f} deg")
    print(f"  {'gripper':14s} {arm.gripper_pos():8.2f} (0-100)")
    print(f"  your FK puts the tool point at {tool_mm(arm).round(1)} mm")


def step2(arm):
    print("\n=== 2. move to HOME ===")
    print(f"HOME = {HOME_XYZ} mm (x forward from the base, y to the left, z up from the table)")
    if ask("Arm will move slowly to HOME. Press Enter to go, s to skip:") == "s":
        return
    arm.move_to(*HOME_XYZ)
    print(f"  commanded {np.array(HOME_XYZ)}   FK from measured joints {tool_mm(arm).round(1)}")
    print("  Now measure with a ruler: tool point height above the table should be "
          f"~{HOME_XYZ[2]:.0f} mm and it should be ~{HOME_XYZ[0]:.0f} mm in front of the base.")
    print("  If it's off by more than ~1 cm, fix that before calibrating (your FK/IK offsets).")


def step3(arm):
    print("\n=== 3. direction test ===")
    if arm.cmd is None:
        arm.move_to(*HOME_XYZ)
    x0, y0, z0 = arm.cmd
    for name, dx, dy in [("+x (away from the base)", 30, 0), ("+y (to the robot's left)", 0, 30)]:
        if ask(f"Move 30 mm {name} and back? Enter = go, s = skip:") == "s":
            continue
        arm.move_to(x0 + dx, y0 + dy, z0)
        ok = ask(f"Did it move {name}? y/n:")
        arm.move_to(x0, y0, z0)
        if ok != "y":
            print("  -> The code's axes don't match the arm. Check your IK's sign for that axis "
                  "before running calibrate.py.")


def step4(arm):
    print("\n=== 4. gripper readings ===")
    if arm.cmd is None:
        arm.move_to(*HOME_XYZ)
    arm.set_gripper(GRIPPER_OPEN)
    g_open = arm.gripper_pos()
    print(f"  open ({GRIPPER_OPEN}) reads {g_open:.1f}")
    ask("Make sure NOTHING is between the fingers, then Enter to close:")
    arm.set_gripper(GRIPPER_CLOSED, wait=1.0)
    g_empty = arm.gripper_pos()
    print(f"  closed on nothing reads {g_empty:.1f}")
    arm.set_gripper(GRIPPER_OPEN)
    ask("Hold the cube between the open fingers (keep your fingers clear!), then Enter:")
    arm.set_gripper(GRIPPER_CLOSED, wait=1.0)
    g_cube = arm.gripper_pos()
    print(f"  closed on the cube reads {g_cube:.1f}")
    ask("Take the cube back - the gripper will open when you press Enter:")
    arm.set_gripper(GRIPPER_OPEN)
    if g_cube - g_empty < 3:
        print("  -> The two readings are too close to tell apart. Check the cube really was "
              "between the fingers, or that GRIPPER_CLOSED really closes.")
    else:
        print(f"  -> set GRIPPER_EMPTY_BELOW = {(g_empty + g_cube) / 2:.1f} in config.py "
              f"(halfway between {g_empty:.1f} and {g_cube:.1f})")
    if g_open < GRIPPER_OPEN - 10:
        print("  -> open reading is much lower than commanded - the jaw may be hitting something")


def step5(arm):
    print("\n=== 5. grasp height ===")
    print("Put the cube on the table. The arm goes above a spot NEXT to it; you lower it until "
          "the fingertips are ~5 mm above the table.")
    x, y = HOME_XYZ[0], HOME_XYZ[1]
    z = max(GRASP_Z + APPROACH_MM, MIN_Z_MM)
    arm.move_to(x, y, z)
    arm.set_gripper(GRIPPER_OPEN)
    while True:
        r = ask(f"z = {z:.1f} mm. Type a new z (e.g. {z - 5:.0f}), or Enter to accept:")
        if r == "":
            break
        try:
            znew = float(r)
        except ValueError:
            continue
        if znew < MIN_Z_MM:
            print(f"  refusing: below MIN_Z_MM = {MIN_Z_MM}")
            continue
        z = znew
        arm.move_to(x, y, z)
    print(f"  -> set GRASP_Z = {z:.1f} in config.py")
    arm.move_to(x, y, LOOK_Z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=None, help="run only this step (1-5)")
    a = ap.parse_args()
    from arm import Arm
    arm = Arm(PORT, ik)
    steps = [step1, step2, step3, step4, step5]
    try:
        for i, f in enumerate(steps, 1):
            if a.step is None or a.step == i:
                f(arm)
        if arm.cmd is not None:
            arm.move_to(*HOME_XYZ)
    except KeyboardInterrupt:
        print("\nstopped - motors are still holding")
    finally:
        arm.close()           # keeps torque on, so the arm doesn't drop
    print("\ndone. Next: calibrate.py (grasp pixel + J), then main.py")


if __name__ == "__main__":
    main()
