# pick.py
# Fixed routine relative to the current (x, y): open, descend in two stages, close, lift,
# then check the gripper reading (closed all the way = nothing inside).
# z_offset raises the whole thing (handover: the cube sits on a palm, h mm above the table).
# release_wait pauses after closing so a person can let go before the arm lifts.
from config import (GRIPPER_OPEN, GRIPPER_CLOSED, GRIPPER_EMPTY_BELOW, APPROACH_MM, LOOK_Z)


def pick(arm, calib, log=print, z_offset=0.0, release_wait=0.0, sleep=None):
    x, y, _ = arm.cmd
    gz = calib["grasp_z"] + z_offset
    arm.set_gripper(GRIPPER_OPEN)
    arm.move_to(x, y, gz + APPROACH_MM)
    arm.move_to(x, y, gz)
    arm.set_gripper(GRIPPER_CLOSED, wait=1.0)
    if release_wait > 0:
        log(f"[pick] holding - waiting {release_wait:.1f} s for the hand to let go")
        (sleep or arm.wait)(release_wait)
    arm.move_to(x, y, LOOK_Z)
    g = arm.gripper_pos()
    ok = g > GRIPPER_EMPTY_BELOW
    log(f"[pick] gripper reads {g:.1f} -> {'HOLDING' if ok else 'EMPTY'}")
    return ok
