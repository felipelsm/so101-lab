# camera.py (real camera)
# OpenCV keeps a small frame buffer, so a frame read right after the arm stops can be from
# DURING the move. fresh_frame() throws a few buffered frames away first.
# The sim version (sim/sim_camera.py) has the same fresh_frame() method.
#
# Live view while the robot runs (any script: main.py, handover.py, calibrate.py, real_trials.py):
#   CAMERA_VIEW=1 python red_cube_pick/main.py                  # window with the detections drawn
#   CAMERA_RECORD=run1.mp4 python red_cube_pick/main.py         # also/instead save it as a video
# The picture updates every time the code takes a frame (while looking/centring/watching);
# it holds still while the arm is moving, because no frames are read then.
import os

import cv2
import numpy as np
from config import CAMERA_INDEX, FRAME_W, FRAME_H

SHOW = os.environ.get("CAMERA_VIEW", "") not in ("", "0")
RECORD = os.environ.get("CAMERA_RECORD") or None


class Camera:
    def __init__(self, index=CAMERA_INDEX):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # not all drivers obey this
        self.writer = None

    def fresh_frame(self, flush=4):
        """Discard `flush` buffered frames, then return a current one (BGR numpy array)."""
        for _ in range(flush):
            self.cap.grab()
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Camera read failed")
        if SHOW or RECORD:
            self._show(frame)
        return frame          # the robot code always gets the clean frame, not the drawing

    def _show(self, frame):
        import detector                    # here, not at the top, so camera.py has no extra deps
        img = frame.copy()
        dets = detector.find_all_cubes(frame)
        for d in dets:
            if d.get("corners") is not None:
                cv2.polylines(img, [np.asarray(d["corners"], np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 2)
            cv2.circle(img, (int(d["u"]), int(d["v"])), 4, (0, 255, 0), -1)
            if "conf" in d:
                cv2.putText(img, f"{d['conf']:.2f}", (int(d["u"]) + 6, int(d["v"]) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        h, w = img.shape[:2]
        cv2.drawMarker(img, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 20, 1)
        cv2.putText(img, f"{len(dets)} cube(s)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if RECORD:
            if self.writer is None:
                self.writer = cv2.VideoWriter(RECORD, cv2.VideoWriter_fourcc(*"mp4v"), 10, (w, h))
            self.writer.write(img)
        if SHOW:
            cv2.imshow("wrist camera", img)
            cv2.waitKey(1)

    def release(self):
        self.cap.release()
        if self.writer is not None:
            self.writer.release()
        if SHOW:
            cv2.destroyAllWindows()