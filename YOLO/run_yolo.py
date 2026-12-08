import argparse
from collections import Counter
from pathlib import Path
from ultralytics import YOLO


YOLO_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGES_DIR = YOLO_DIR / "images"
DEFAULT_OUTPUTS_DIR = YOLO_DIR / "outputs"
DEFAULT_WEIGHTS_DIR = YOLO_DIR / "weights"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_yolo_model(model_name="yolo11n.pt"):
    """Nạp model Ultralytics YOLO (lưu file .pt gọn vào thư mục YOLO/weights/)."""
    DEFAULT_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = Path(model_name)
    if not model_path.is_absolute() and not model_path.exists():
        model_path = DEFAULT_WEIGHTS_DIR / model_name

    model = YOLO(str(model_path))
    print(f"=== Da nap model: {model_path.name} ===")
    model.info(detailed=False)
    return model


def predict_images(model, source_path, outputs_dir=DEFAULT_OUTPUTS_DIR, conf=0.25, show=False):
    """Chạy YOLO phát hiện vật thể trên 1 ảnh hoặc cả thư mục ảnh, lưu kết quả vào outputs/."""
    outputs_dir.mkdir(parents=True, exist_ok=True)
    src = Path(source_path)

    if src.is_file():
        image_files = [src]
    elif src.is_dir():
        image_files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    else:
        raise FileNotFoundError(f"Khong tim thay duong dan anh: {src}")

    if not image_files:
        print(f"Thu muc {src} dang trong. Hay bo anh (.jpg/.png) vao roi chay lai.")
        return

    for img_path in image_files:
        results = model.predict(source=str(img_path), conf=conf, verbose=False)
        res = results[0]

        out_file = outputs_dir / f"pred_{img_path.name}"
        res.save(filename=str(out_file))

        # Tổng hợp các vật thể phát hiện được
        labels = []
        print(f"\n--- Anh: {img_path.name} -> Da luu: {out_file.name} ---")
        if len(res.boxes) == 0:
            print("  Khong phat hien vat the nao dat nguong conf.")
        for box in res.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            score = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            labels.append(label)
            print(
                f"  + {label:<12} | conf={score*100:5.1f}% | "
                f"box=[{x1:4.0f}, {y1:4.0f}, {x2:4.0f}, {y2:4.0f}]"
            )

        if labels:
            summary = ", ".join(f"{cnt} {name}" for name, cnt in Counter(labels).items())
            print(f"  => Tong ket: {summary}")

        if show:
            res.show()


def predict_webcam_or_video(model, source, conf=0.25, show=True):
    """Chạy YOLO trực tiếp trên Video (.mp4) hoặc Webcam (source='0')."""
    src = 0 if str(source) == "0" else str(source)
    model.predict(
        source=src,
        conf=conf,
        show=show,
        save=True,
        project=str(DEFAULT_OUTPUTS_DIR),
        name="stream",
        exist_ok=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chay thuc te Ultralytics YOLO tren anh/video/webcam")
    parser.add_argument("--model", default="yolo11n.pt", help="Ten model: yolo11n.pt, yolov8n.pt, yolo26n.pt...")
    parser.add_argument("--source", default=str(DEFAULT_IMAGES_DIR), help="Anh, thu muc anh, video, hoac 0 cho webcam")
    parser.add_argument("--conf", type=float, default=0.25, help="Nguong do tu tin (0..1)")
    parser.add_argument("--show", action="store_true", help="Hien cua so anh ket qua")
    args = parser.parse_args()

    yolo_model = load_yolo_model(args.model)

    src_str = str(args.source)
    if src_str == "0" or Path(src_str).suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        predict_webcam_or_video(yolo_model, src_str, conf=args.conf, show=True)
    else:
        predict_images(yolo_model, src_str, conf=args.conf, show=args.show)
