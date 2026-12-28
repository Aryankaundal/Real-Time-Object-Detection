import random
from pathlib import Path
import cv2

NAMES = ["person", "mobile_phone", "laptop", "bottle", "cup", "book"]
COLORS = [(0, 255, 0), (0, 0, 255), (255, 0, 0),
          (0, 255, 255), (255, 0, 255), (255, 255, 0)]

images = list(Path("dataset/images/train").glob("*.jpg"))

for path in random.sample(images, 30):
    img = cv2.imread(str(path))
    H, W = img.shape[:2]
    label = Path("dataset/labels/train") / f"{path.stem}.txt"

    for line in label.read_text().splitlines():
        cls, xc, yc, w, h = line.split()
        cls = int(cls)
        xc, yc, w, h = float(xc) * W, float(yc) * H, float(w) * W, float(h) * H
        p1 = (int(xc - w / 2), int(yc - h / 2))
        p2 = (int(xc + w / 2), int(yc + h / 2))
        cv2.rectangle(img, p1, p2, COLORS[cls], 2)
        cv2.putText(img, NAMES[cls], (p1[0], max(p1[1] - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[cls], 2)

    cv2.imshow("Label check (any key = next, q = quit)", img)
    if cv2.waitKey(0) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()