from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":
    best = max(Path("runs").rglob("best.pt"),key = lambda p: p.stat().st_mtime)
    print("Evaluating:", best)
    
    model = YOLO(str(best))
    model.val(data = "data.yaml", split = "test", imgsz = 640, batch =  8, device = 0, plots = True, name="test_eval")