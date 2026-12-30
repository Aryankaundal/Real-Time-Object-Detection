from collections import Counter
from pathlib import Path
from threading import Lock
from fastapi import WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from ultralytics import YOLO
import shutil
import tempfile

MODEL_PATH = Path(__file__).parent / "best.pt"
MAX_VIDEO_BYTES = 100 * 1024 * 1024
MAX_BYTES = 10 * 1024 * 1024  
DEVICE = 0 if torch.cuda.is_available() else "cpu"

# Loaded once at startup, not on every request
model = YOLO(str(MODEL_PATH))
model_lock = Lock()  # one prediction at a time

app = FastAPI(title="Six-Class Object Detection API")

app.add_middleware(CORSMiddleware,allow_origins=["http://localhost:5173","http://127.0.0.1:5500",],allow_methods=["GET","POST"],allow_headers=["*"],)

@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": "gpu" if DEVICE == 0 else "cpu",
        "classes": list(model.names.values()),
    }


@app.post("/detect")
def detect(
    file: UploadFile = File(...),
    conf: float = Query(0.35, ge=0.01, le=1.0),
):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image is larger than 10 MB")
    if not data:
        raise HTTPException(400, "The file is empty")

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "The file is not a readable image")

    with model_lock:
        result = model.predict(image, conf=conf, device=DEVICE, verbose=False)[0]

    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        detections.append({
            "class_id": int(box.cls),
            "class_name": model.names[int(box.cls)],
            "confidence": round(float(box.conf), 3),
            "box": {"x1": round(x1), "y1": round(y1),
                    "x2": round(x2), "y2": round(y2)},
        })

    height, width = image.shape[:2]
    return {
        "image": {"width": width, "height": height},
        "total": len(detections),
        "counts": Counter(d["class_name"] for d in detections),
        "detections": detections,
    }

@app.post("/detect-video")
def detect_video(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".mp4", ".avi", ".mov", ".mkv"}:
        raise HTTPException(400, "Upload an mp4, avi, mov or mkv file")
    if file.size and file.size > MAX_VIDEO_BYTES:
        raise HTTPException(413, "Video is larger than 100 MB")

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"input{suffix}"
        with path.open("wb") as out:
            shutil.copyfileobj(file.file, out)

        cap = cv2.VideoCapture(str(path))
        tracker = YOLO(str(MODEL_PATH))  # fresh IDs for each video
        counter = LineCounter()
        unique_ids = {}
        frames = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames += 1
                with model_lock:
                    result = tracker.track(frame, persist=True, conf=0.35,
                                           device=DEVICE, verbose=False)[0]
                line_x = frame.shape[1] // 2
                for box in result.boxes:
                    if box.id is None:
                        continue
                    name = tracker.names[int(box.cls)]
                    track_id = int(box.id)
                    unique_ids.setdefault(name, set()).add(track_id)
                    if name == "person":
                        counter.update(track_id, float(box.xywh[0][0]), line_x)
        finally:
            cap.release()

    if frames == 0:
        raise HTTPException(400, "Could not read any frames from the video")

    return {
        "frames": frames,
        "unique_ids": {name: len(ids) for name, ids in unique_ids.items()},
        "left_to_right": counter.left_to_right,
        "right_to_left": counter.right_to_left,
    }

class LineCounter:
    def __init__(self, margin=30):
        self.margin = margin
        self.last_side = {}
        self.left_to_right = 0
        self.right_to_left = 0

    def update(self, track_id, cx, line_x):
        if cx < line_x - self.margin:
            side = "left"
        elif cx > line_x + self.margin:
            side = "right"
        else:
            return  # inside the dead zone
        previous = self.last_side.get(track_id)
        if previous == "left" and side == "right":
            self.left_to_right += 1
        elif previous == "right" and side == "left":
            self.right_to_left += 1
        self.last_side[track_id] = side


def run_tracking(tracker, counter, data):
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return {"error": "Unreadable frame"}
    with model_lock:
        result = tracker.track(image, persist=True, conf=0.35,
                               device=DEVICE, verbose=False)[0]
    detections = []
    for box in result.boxes:
        detections.append({
            "track_id": None if box.id is None else int(box.id),
            "class_name": tracker.names[int(box.cls)],
            "confidence": round(float(box.conf), 3),
            "box": [round(v) for v in box.xyxy[0].tolist()],
        })
    line_x = image.shape[1] // 2
    for d in detections:
        if d["class_name"] == "person" and d["track_id"] is not None:
            x1, _, x2, _ = d["box"]
            counter.update(d["track_id"], (x1 + x2) / 2, line_x)

    return {
        "detections": detections,
        "line_x": line_x,
        "left_to_right": counter.left_to_right,
        "right_to_left": counter.right_to_left,
    }


@app.websocket("/ws/track")
async def track_socket(ws: WebSocket):
    await ws.accept()
    tracker = await run_in_threadpool(YOLO, str(MODEL_PATH))
    counter = LineCounter()
    try:
        while True:
            data = await ws.receive_bytes()
            await ws.send_json(await run_in_threadpool(run_tracking, tracker,counter,  data))
    except WebSocketDisconnect:
        pass

@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "frontend" / "index.html")