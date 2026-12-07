# camera.py (real camera)
# OpenCV keeps a small frame buffer, so a frame read right after the arm stops can be from
# DURING the move. fresh_frame() throws a few buffered frames away first.
# The sim version (sim/sim_camera.py) has the same fresh_frame() method.
import cv2
from config import CAMERA_INDEX, FRAME_W, FRAME_H


class Camera:
    def __init__(self, index=CAMERA_INDEX):
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # not all drivers obey this

    def fresh_frame(self, flush=4):
        """Discard `flush` buffered frames, then return a current one (BGR numpy array)."""
        for _ in range(flush):
            self.cap.grab()
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Camera read failed")
        return frame

    def release(self):
        self.cap.release()
