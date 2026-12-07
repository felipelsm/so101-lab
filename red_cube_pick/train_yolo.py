# train_yolo.py
# Fine-tunes a pretrained YOLO11-nano ORIENTED-box model on the red-cube images from
# sim/make_dataset.py (and any real labeled frames you add to the same folders).
#
# Transfer learning, like Lecture 22: start from weights already trained on another dataset
# (DOTA aerial images, 15 classes), replace the class head with 1 class (red_cube), and
# train everything on our data. The early layers already know edges/corners/textures, so a
# small dataset is enough.
#
#   python red_cube_pick/train_yolo.py --data dataset/data.yaml --epochs 30
# On a laptop GPU this takes minutes; on CPU it is slow, so --hours caps the training time.
# The best weights end up in runs/red_cube/weights/best.pt -> copy to
# red_cube_pick/models/red_cube_obb.pt (the path config.YOLO_WEIGHTS points at).
import argparse
from pathlib import Path
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--imgsz", type=int, default=416)   # cubes are ~30-60 px at 640x480; 416 keeps them visible
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--hours", type=float, default=None, help="stop after this much wall time")
ap.add_argument("--device", default=None, help="'cpu', '0' for the first GPU, ...")
a = ap.parse_args()

model = YOLO("yolo11n-obb.pt")                      # pretrained oriented-box nano model
model.train(
    data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
    time=a.hours, patience=10, project=str(Path("runs").resolve()), name="red_cube", exist_ok=True,
    # augmentation: keep hue shifts tiny (red must stay red), allow the rest
    hsv_h=0.01, hsv_s=0.5, hsv_v=0.4, degrees=10, fliplr=0.5, mosaic=1.0,
    workers=2, plots=True,
)
metrics = model.val()
print(f"val mAP50 = {metrics.box.map50:.3f}   mAP50-95 = {metrics.box.map:.3f}")
