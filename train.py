# fine tune yolo on my dataset

from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.train(
    data="data.yaml",
    epochs=20,
    imgsz=640,
    batch=8,
    project="runs",
    name="train_vehicle",
    exist_ok=True,
)

print("done. model: runs/train_vehicle/weights/best.pt")
