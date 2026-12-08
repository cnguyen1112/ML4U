import torch
import torch.nn as nn


class TinyYOLO(nn.Module):
    """
    Mô hình YOLO tối giản bằng PyTorch thuần để minh họa bản chất:
    - Backbone CNN giảm ảnh (B, 3, 64, 64) xuống lưới 8x8 ô.
    - Head dùng Conv2d 1x1 (không Flatten) để mỗi ô xuất ra [tx, ty, tw, th, conf, class_logits...].
    """

    def __init__(self, num_classes=3):
        super().__init__()
        self.num_classes = num_classes

        # 1. Backbone: trích xuất đặc trưng không gian 2D
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 64x64 -> 32x32
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32 -> 16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16x16 -> 8x8 (lưới 8x8)
        )

        # 2. Head: mỗi ô lưới dự đoán 5 giá trị hộp + num_classes lớp
        self.head = nn.Conv2d(64, 5 + num_classes, kernel_size=1)

    def forward(self, x):
        features = self.backbone(x)          # (B, 64, 8, 8)
        raw_out = self.head(features)        # (B, 5 + C, 8, 8)
        return raw_out.permute(0, 2, 3, 1)   # (B, 8, 8, 5 + C)


def calc_iou(box_a, box_b):
    """Tính IoU (Intersection over Union) giữa 2 hộp dạng [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area

    if union_area <= 1e-9:
        return 0.0
    return inter_area / union_area


def decode_predictions(pred_grid, conf_thresh=0.5, img_size=64):
    """
    Chuyển tensor lưới (S, S, 5 + C) thành danh sách hộp [x1, y1, x2, y2, conf, cls_id]
    ở tọa độ pixel trên ảnh gốc.
    """
    grid_h, grid_w, _ = pred_grid.shape
    cell_w = img_size / grid_w
    cell_h = img_size / grid_h
    detections = []

    for row in range(grid_h):
        for col in range(grid_w):
            cell = pred_grid[row, col]
            conf = torch.sigmoid(cell[4]).item()
            if conf < conf_thresh:
                continue

            # (tx, ty) là độ lệch tâm trong ô hiện tại; (tw, th) là kích thước chuẩn hóa (0..1)
            cx = (col + torch.sigmoid(cell[0]).item()) * cell_w
            cy = (row + torch.sigmoid(cell[1]).item()) * cell_h
            bw = torch.sigmoid(cell[2]).item() * img_size
            bh = torch.sigmoid(cell[3]).item() * img_size

            x1 = max(0.0, cx - bw / 2.0)
            y1 = max(0.0, cy - bh / 2.0)
            x2 = min(float(img_size), cx + bw / 2.0)
            y2 = min(float(img_size), cy + bh / 2.0)

            class_probs = torch.softmax(cell[5:], dim=0)
            cls_id = int(torch.argmax(class_probs).item())
            score = conf * float(class_probs[cls_id].item())
            detections.append([x1, y1, x2, y2, score, cls_id])

    return detections


def non_max_suppression(detections, iou_thresh=0.5):
    """
    NMS: Giữ hộp có điểm tự tin cao nhất và xóa các hộp cùng lớp bị chồng lấn (IoU > iou_thresh).
    """
    if not detections:
        return []

    sorted_dets = sorted(detections, key=lambda d: d[4], reverse=True)
    kept = []

    while sorted_dets:
        best = sorted_dets.pop(0)
        kept.append(best)
        sorted_dets = [
            det
            for det in sorted_dets
            if det[5] != best[5] or calc_iou(best[:4], det[:4]) <= iou_thresh
        ]
    return kept


def simple_yolo_loss(pred, target):
    """
    Hàm Loss 3 thành phần của YOLO:
    - pred, target: shape (B, S, S, 5 + C) với target[..., 4] = 1 nếu ô có vật thể, 0 nếu trống.
    """
    obj_mask = target[..., 4] > 0.5
    noobj_mask = ~obj_mask

    # 1. Objectness loss (cả ô có vật lẫn ô trống)
    pred_conf = torch.sigmoid(pred[..., 4])
    obj_loss = nn.functional.mse_loss(pred_conf[obj_mask], target[..., 4][obj_mask]) if obj_mask.any() else 0.0
    noobj_loss = nn.functional.mse_loss(pred_conf[noobj_mask], target[..., 4][noobj_mask]) if noobj_mask.any() else 0.0

    # 2. Box loss & 3. Classification loss (chỉ tính trên các ô thực sự chứa vật thể)
    if obj_mask.any():
        pred_box = torch.sigmoid(pred[..., :4][obj_mask])
        target_box = target[..., :4][obj_mask]
        box_loss = nn.functional.mse_loss(pred_box, target_box)

        pred_cls = pred[..., 5:][obj_mask]
        target_cls = target[..., 5:][obj_mask].argmax(dim=-1)
        cls_loss = nn.functional.cross_entropy(pred_cls, target_cls)
    else:
        box_loss = torch.tensor(0.0, device=pred.device)
        cls_loss = torch.tensor(0.0, device=pred.device)

    total_loss = 5.0 * box_loss + obj_loss + 0.5 * noobj_loss + cls_loss
    return total_loss, box_loss, obj_loss + 0.5 * noobj_loss, cls_loss


if __name__ == "__main__":
    torch.manual_seed(42)
    class_names = ["nguoi", "xe", "cho"]
    model = TinyYOLO(num_classes=len(class_names))

    # 1. Kiểm tra kiến trúc & số tham số
    total_params = sum(p.numel() for p in model.parameters())
    dummy_img = torch.randn(1, 3, 64, 64)
    out = model(dummy_img)
    print(f"Input shape : {tuple(dummy_img.shape)}")
    print(f"Output shape: {tuple(out.shape)}  (1 anh, luoi 8x8, moi o 5+3=8 gia tri)")
    print(f"Tong Params : {total_params:,} tham so")

    # 2. Thử 1 bước Forward -> 3 thành phần Loss -> Backward
    dummy_target = torch.zeros_like(out)
    # Giả sử tại ô (3, 4) có 1 vật thể lớp 1 ("xe")
    dummy_target[0, 3, 4, :4] = torch.tensor([0.5, 0.5, 0.3, 0.4])
    dummy_target[0, 3, 4, 4] = 1.0
    dummy_target[0, 3, 4, 5 + 1] = 1.0

    total_loss, box_l, obj_l, cls_l = simple_yolo_loss(out, dummy_target)
    total_loss.backward()
    print(
        f"\n1 buoc Loss: Total={total_loss.item():.4f} "
        f"(Box={box_l.item():.4f}, Obj={obj_l.item():.4f}, Cls={cls_l.item():.4f})"
    )

    # 3. Giải mã đầu ra -> NMS
    with torch.no_grad():
        raw_dets = decode_predictions(out[0], conf_thresh=0.52, img_size=64)
        final_dets = non_max_suppression(raw_dets, iou_thresh=0.45)

    print(f"\nSo hop truoc NMS: {len(raw_dets)} | So hop sau NMS: {len(final_dets)}")
    for det in final_dets[:5]:
        x1, y1, x2, y2, score, cls_id = det
        print(f" -> {class_names[cls_id]} | score={score:.3f} | box=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
