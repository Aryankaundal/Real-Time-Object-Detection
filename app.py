from collections import Counter, defaultdict
import cv2
from ultralytics import YOLO

model = YOLO("runs/detect/six_class_small/weights/best.pt")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

unique_ids = defaultdict(set) 
last_side = {}                 
left_to_right = right_to_left = 0
MARGIN = 30 

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)  # mirror view
    H, W = frame.shape[:2]
    line_x = W // 2

    result = model.track(frame, persist=True, conf=0.15, device=0, verbose=False)[0]
    view = result.plot()
    visible = Counter()

    if result.boxes.id is not None:
        for box in result.boxes:
            name = model.names[int(box.cls)]
            track_id = int(box.id)
            visible[name] += 1
            unique_ids[name].add(track_id)

            if name != "person":
                continue
            cx = float(box.xywh[0][0])
            if cx < line_x - MARGIN:
                side = "left"
            elif cx > line_x + MARGIN:
                side = "right"
            else:
                continue
            previous = last_side.get(track_id)
            if previous == "left" and side == "right":
                left_to_right += 1
            elif previous == "right" and side == "left":
                right_to_left += 1
            last_side[track_id] = side

    cv2.imshow("Object detection and tracking (q = quit)", view)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()