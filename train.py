from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo26s.pt")
    model.train(
        data="data.yaml",
        epochs=50,
        batch=8,
        imgsz=640,
        device=0,
        workers=4,
        patience=15,
        name="six_class_small",
    )