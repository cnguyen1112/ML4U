from ultralytics import YOLO


model = YOLO(r"YOLO\weights\yolo11n.pt")
model.info()
results = model(
    r"YOLO\videos\avenger.mp4",
    conf=0.25,
    stream=True,
    show=True,
    save=True,                    # Lưu thành 1 file clip hoàn chỉnh
    project=r"YOLO\outputs",      # Thư mục cha nơi lưu
    name="clip_ket_qua",          
)
for r in results:
    pass
