from ultralytics import YOLO


model = YOLO(r"runs\detect\YOLO\videos\avenger_v2\weights\best.pt")
model.info()
results = model(
    r"YOLO\videos\endgame.mp4",
    conf=0.25,
    stream=True,
    show=True,
    save=True,                    # Lưu thành 1 file clip hoàn chỉnh
    project=r"YOLO\outputs",      # Thư mục cha nơi lưu
    name="manualTrainclip",          
)
for r in results:
    pass
