# Real-Time AI Object Detection and Tracking

Custom YOLO26s model that detects person, mobile_phone, laptop, bottle,
cup and book, with object tracking and line-crossing counting for people.
Built with Python, OpenCV and Ultralytics.

## Setup (Windows, Python 3.12)
```
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```
The PyTorch line is for NVIDIA GPUs. Skip it to run on CPU (slower).

## Run
```
python app.py
```
Needs a webcam. Press `q` to quit. The trained model is `best.pt`.

## Dataset and training
Subset of COCO 2017: 3,368 train, 1,434 validation and 1,434 test images.
Fine-tuned from pretrained weights, up to 50 epochs, image size 640,
on an RTX 3050 (4GB).

## Test results

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| YOLO26n | 0.618 | 0.427 | 0.477 | 0.342 |
| YOLO26s | 0.619 | 0.472 | 0.510 | 0.368 |

## Limitations
- Book detection is weak (mAP50 0.17).
- Small or hidden objects are often missed.
- Tracking IDs can change, so ID totals are not exact object counts.

## Rebuild and retrain (optional)
Extract the COCO 2017 Train/Val annotations into `annotations/`, then:
```
python select_images.py
python build_dataset.py
python train.py
```