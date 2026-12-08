from ultralytics import YOLO


if __name__ == "__main__":
    model = YOLO(r"YOLO\weights\yolo11n.pt")
    model.train(
        data=r"YOLO\avenger.v1i.yolov11\data.yaml",
        epochs=30,
        imgsz=512,
        batch=8,
        project=r"YOLO\videos",
        name="avenger_v2",
    )
