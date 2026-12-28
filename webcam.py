import time
from pathlib import Path
import cv2
from ultralytics import YOLO

best = max(Path("runs").rglob("best.pt"), key = lambda p: p.stat().st_mtime)
model = YOLO(str(best))

cap = cv2.VideoCapture(0,cv2.CAP_DSHOW)
prev = time.time()

while True:
    ok, frame = cap.read()
    if not ok:
        print("Could not read from webcam")
        break
    
    result = model.predict(frame, imgsz = 640, conf = 0.15, device=0, verbose= False)[0]
    view = result.plot()
    
    now = time.time()
    cv2.putText(view, f"FPS:{1/max(now - prev, 1e-6):.1f}", (10,30),cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
    prev = now
    
    cv2.imshow("Six - class detector (s = save, q = quit)", view)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        cv2.imwrite(f"webcam_{int(now)}.jpg", view)
    elif key == ord("q"):
        break
    
cap.release()
cv2.destroyAllWindows()