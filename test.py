# test my fine tuned model

from ultralytics import YOLO

model = YOLO("runs/train_vehicle/weights/best.pt")

# check score
metrics = model.val(data="data.yaml")
print("mAP50:", round(float(metrics.box.map50), 4))

# save some result images
model.predict(
    source="datasets/vehicle/images/val",
    conf=0.35,
    save=True,
    project="runs",
    name="test_vehicle",
    exist_ok=True,
)

print("results in runs/test_vehicle")
