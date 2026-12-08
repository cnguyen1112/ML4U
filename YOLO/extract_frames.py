from pathlib import Path
import cv2


YOLO_DIR = Path(__file__).resolve().parent
VIDEO_PATH = YOLO_DIR / "videos" / "avenger.mp4"
OUT_DIR = YOLO_DIR / "raw_frames"


def extract_frames(video_path, out_dir, step=30):
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")

    frame_idx = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % step == 0:
            saved_count += 1
            out_file = out_dir / f"frame_{saved_count:04d}.jpg"
            cv2.imwrite(str(out_file), frame)

    cap.release()
    print(f"Tong frame da doc: {frame_idx} | Da luu {saved_count} anh vao: {out_dir}")
    return saved_count


if __name__ == "__main__":
    extract_frames(VIDEO_PATH, OUT_DIR, step=6)
