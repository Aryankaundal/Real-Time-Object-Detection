from ultralytics import YOLO

model = YOLO("runs/detect/six_class_small/weights/best.pt")

results = model.track(
    source="input.mp4",
    conf=0.35,
    device=0,
    show=True,      # watch while it processes
    save=True,      # save the annotated video
    stream=True,    # one frame at a time, saves memory
    verbose=False,
)

for r in results:
    pass  # looping is what processes the video

print("Done. Check the runs folder for the saved video.")