# YOLO car and bike detection

Fine tuned YOLO to detect car, motorcycle, bicycle and person.

## Setup

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

## Data

Downloaded a small public dataset from GitHub and kept it in `datasets/vehicle`.
Classes: person, bicycle, car, motorcycle.

## Train

python train.py

Model saved at: `runs/train_vehicle/weights/best.pt`

## Test

python test.py

## Detect on one image

Open `detect.py`, change the image path, then run:

python detect.py

Result is saved in `runs/detect_one`

## Results

I tested the model on some road images from Kerala.

### Kerala highway

![India highway](runs/detect_one/Kerala%20highway.jpg)

### Kerala main road

![India main road](runs/detect_one/Kerala%20main%20road.jpg)

### Kerala traffic

![India traffic](runs/detect_one/Kerala%20traffic.jpg)
