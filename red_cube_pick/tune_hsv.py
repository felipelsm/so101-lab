# tune_hsv.py (real camera)
# Sliders for the red thresholds; click on the cube to print that pixel's HSV.
# Press q to print lines you can paste into config.py.
import cv2
import numpy as np
from camera import Camera

cam = Camera()
win = "tune (click = print HSV, q = quit)"
cv2.namedWindow(win)
for name, init, mx in [("H1_high", 8, 179), ("H2_low", 170, 179), ("S_low", 120, 255), ("V_low", 70, 255)]:
    cv2.createTrackbar(name, win, init, mx, lambda _: None)

state = {"hsv": None}


def on_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN and state["hsv"] is not None and x < state["hsv"].shape[1]:
        print("HSV at", (x, y), "=", state["hsv"][y, x])


cv2.setMouseCallback(win, on_click)

while True:
    frame = cam.fresh_frame(flush=0)
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    state["hsv"] = hsv
    g = lambda n: cv2.getTrackbarPos(n, win)  # noqa: E731
    lo1, hi1 = (0, g("S_low"), g("V_low")), (g("H1_high"), 255, 255)
    lo2, hi2 = (g("H2_low"), g("S_low"), g("V_low")), (179, 255, 255)
    mask = cv2.inRange(hsv, lo1, hi1) | cv2.inRange(hsv, lo2, hi2)
    cv2.imshow(win, np.hstack([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)]))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        print(f"RED_LOW_1, RED_HIGH_1 = {lo1}, {hi1}")
        print(f"RED_LOW_2, RED_HIGH_2 = {lo2}, {hi2}")
        break
cam.release()
cv2.destroyAllWindows()
