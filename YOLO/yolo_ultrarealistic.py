from ultralytics import YOLO


model = YOLO(r"YOLO\weights\yolo11n.pt")
model.info()
results = model(r"YOLO\images\avenger.png", conf=0.25)
results[0].show()
