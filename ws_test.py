import json
import cv2
from websockets.sync.client import connect

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

with connect("ws://127.0.0.1:8000/ws/track") as ws:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ws.send(cv2.imencode(".jpg", frame)[1].tobytes())
        reply = json.loads(ws.recv())
        for d in reply.get("detections", []):
            x1, y1, x2, y2 = d["box"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{d['class_name']} id:{d['track_id']}",
                        (x1, max(y1 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)
        print(f"L->R: {reply.get('left_to_right')}  R->L: {reply.get('right_to_left')}", end="\r")
        if "line_x" in reply:
            cv2.line(frame, (reply["line_x"], 0),
                (reply["line_x"], frame.shape[0]), (0, 255, 255), 2)
        cv2.imshow("API test (q = quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()