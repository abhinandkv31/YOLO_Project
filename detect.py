# run detection on one image

from pathlib import Path
from ultralytics import YOLO

# change this path to your image or folder
image_path = "samples"

model = YOLO("runs/train_vehicle/weights/best.pt")

results = model.predict(
    source=image_path,
    conf=0.35,
    save=True,
    project="runs",
    name="detect_one",
    exist_ok=True,
)

for r in results:
    if r.boxes is None or len(r.boxes) == 0:
        print("no objects found")
        continue
    for box in r.boxes:
        name = r.names[int(box.cls[0])]
        conf = float(box.conf[0])
        print(name, round(conf, 2))

print("saved in runs/detect_one")
