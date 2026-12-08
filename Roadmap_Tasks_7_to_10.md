# Lộ trình Học tập, Nghiên cứu & Thực hành Chi tiết (Hoàn thiện YOLO $\rightarrow$ Tasks 7--10 \& Chuyên đề Mở rộng)

> Tài liệu tổng hợp toàn bộ ghi chú từ buổi review, phần hoàn thiện bài toán **YOLO**, danh sách **Tasks 7--10** (ResNet, EasyOCR, Transformer, DONUT), cùng các **kiến thức nền bổ sung bắt buộc** để bạn tự học, tự code và thực hành huấn luyện một cách bài bản.

---

## Tổng quan Thứ tự Thực hiện Đề xuất (Để không bị ngợp)

| Giai đoạn | Trọng tâm | Sản phẩm đầu ra (Deliverables) |
| :--- | :--- | :--- |
| **Chặng 1** | Hoàn thiện **YOLO** + Đào sâu **Precision/Recall, Batch Size, Overfit/Underfit, Optimizer** | Model YOLO `best.pt` bản hoàn thiện (có audio + tracking); code tự viết `MyAdam` đối chiếu với PyTorch. |
| **Chặng 2** | **Task 7 (ResNet Skip Connections)** + **Segmentation & U-Net** | Ghi chú toán học ResNet vs U-Net; code `TinyResNet` & `TinyUNet` train thử trên mask mini. |
| **Chặng 3** | **Time Series: RNN, LSTM**, Giá nhà, Chứng khoán & Video Tracking ("anh Grab") | Model `RNN` vs `LSTM` dự đoán giá nhà & chuỗi giá chứng khoán; demo Tracking giữ ID trên video. |
| **Chặng 4** | **Task 8 (EasyOCR)** $\rightarrow$ **Task 9 (Transformer 2017)** $\rightarrow$ **Task 10 (DONUT trên Colab)** | Demo chạy EasyOCR; code `SelfAttention` mini; notebook Colab chạy inference DONUT. |
| **Chặng 5** | **AI Engineering & Chuyên đề mở rộng:** Inference, Ollama, Streaming, AI-SDK, Chunk, Talking Face | Demo chạy LLM local bằng Ollama có streaming chunk; ghi chú tổng quan Talking Face. |

---

## PHẦN 1: Hoàn thiện Dự án YOLO & Hiểu Bài toán Theo dõi Theo Thời gian

### 1.1. Hoàn thiện huấn luyện Custom YOLO (Nâng cấp từ bản 30 epochs Avengers)
- [ ] **Làm sạch & cân bằng dữ liệu (`avenger.v1i.yolov11`):**
  - Rà soát lại nhãn do Auto Label sinh ra (tránh lỗi **Label Noise**).
  - Bổ sung thêm ảnh rõ cho 2 lớp thiểu số **`mjonir`** và **`storm breaker`** (hiện tập Valid chỉ có 1 mẫu `mjonir` và 3 mẫu `storm breaker`, khiến model hay nhầm khi vũ khí phát sáng).
  - Đảm bảo **tập Valid và Test cân bằng** đủ cả 5 lớp để điểm đánh giá không bị lệch.
- [ ] **Thực hành huấn luyện nâng cao:**
  - Tăng số epochs lên **`50--80`** (vì ở epoch 30 `val_loss` vẫn đang giảm đều), tinh chỉnh `conf=0.45` khi suy luận để loại khung nhiễu nền.
  - Huấn luyện và so sánh đối chứng giữa **`YOLO11n`** và **`YOLO26n`** trên cùng bộ dữ liệu về: `mAP@50`, `mAP@50-95`, `Params`, `GFLOPs`, và tốc độ (ms/ảnh trên CPU).
  - Đánh giá định lượng đầy đủ trên tập `test` độc lập (lưu bảng Precision/Recall từng lớp).
- [ ] **Hoàn thiện sản phẩm Video:**
  - Cài `moviepy` (hoặc `imageio-ffmpeg`) viết script ghép lại **âm thanh gốc** từ `avenger.mp4` vào clip kết quả YOLO.

### 1.2. Bài toán "Anh Grab trên Video" (Detection rời rạc vs Theo dõi theo dòng thời gian)
- [ ] **Hiểu bản chất vấn đề:**
  - Video là một **chuỗi (sequence)** các khung hình nối tiếp theo thời gian $t = 1, 2, \dots, T$.
  - YOLO chạy độc lập trên từng frame (*stateless*): ở frame 1 nhận ra anh Grab, sang frame 2 lại nhận ra anh Grab nhưng **với YOLO đó là 2 vật thể hoàn toàn độc lập**, nó không nhớ "đây chính là cùng một người ở 1/30 giây trước".
  - Để AI biết đó là **cùng 1 anh Grab xuyên suốt video**, cần thông tin **theo dòng thời gian (temporal context)** thông qua mô hình chuỗi (**RNN / LSTM**) hoặc thuật toán **Multi-Object Tracking (MOT)**.
- [ ] **Kiến thức bổ sung cần tìm hiểu:**
  - **Object Tracking (SORT / ByteTrack / DeepSORT):** Kết hợp hộp YOLO + **Kalman Filter** (dự đoán vị trí anh Grab ở frame kế tiếp theo vận tốc) + **IoU / Re-ID Embedding** (đặc trưng ngoại hình) để gắn cố định `track_id = 1` cho cùng 1 người xuyên suốt video.
- [ ] **Thực hành code:** Chạy thử `model.track(source=..., persist=True)` của Ultralytics trên `avenger.mp4` (hoặc 1 clip đường phố có xe/người) để quan sát mỗi nhân vật được gắn `ID: 1, ID: 2...` giữ nguyên qua nhiều frame.

---

## PHẦN 2: Đào sâu Đánh giá Mô hình & Kỹ thuật Huấn luyện

### 2.1. Học thật kỹ Precision, Recall, F1-Score & Kỹ thuật "Phạt nặng"
- [ ] **Nắm chắc ma trận 4 ô (`TP`, `FP`, `FN`, `TN`) và mẹo nhớ không bao giờ nhầm:**
  - **Precision (Độ chính xác khi báo):**
    $$\text{Precision} = \frac{TP}{TP + FP}$$
    *Mẹo nhớ:* **"Khi AI HÔ LÊN là có vật / dương tính, có bao nhiêu \% là nói thật?"** $\rightarrow$ Quan trọng khi sợ **báo động giả (FP)** (VD: lọc email rác — không được ném nhầm thư quan trọng vào Spam).
  - **Recall (Độ phủ / Độ nhạy):**
    $$\text{Recall} = \frac{TP}{TP + FN}$$
    *Mẹo nhớ (đúng ý bạn ghi chú):* **"Ngồi rà lại toàn bộ những đáp án ĐÚNG THỰC SỰ có trong đề, xem AI đã bắt trúng được bao nhiêu \%?"** $\rightarrow$ Quan trọng khi sợ **bỏ sót (FN)** (VD: phát hiện ung thư, phanh khẩn cấp xe tự lái, hoặc tránh bỏ sót `mjonir`).
  - **F1-Score:** Trung bình điều hòa cân bằng cả hai: $F_1 = \frac{2 \cdot P \cdot R}{P + R}$.
- [ ] **Kiến thức bổ sung — Trade-off theo ngưỡng `conf` & PR Curve:**
  - Tăng ngưỡng `conf` (VD $0.25 \to 0.70$) $\implies$ **Precision tăng**, **Recall giảm**.
  - Hạ ngưỡng `conf` (VD $0.25 \to 0.10$) $\implies$ **Recall tăng**, **Precision giảm**.
  - Diện tích dưới đường cong Precision--Recall chính là **AP**, trung bình mọi lớp là **mAP**.
- [ ] **Kỹ thuật "Phạt nặng" để định hướng mô hình (Cost-Sensitive Learning):**
  - Hiểu cách dùng **`weight`** trong `nn.CrossEntropyLoss(weight=...)` (phạt gấp $k$ lần nếu đoán sai lớp thiểu số hoặc bỏ sót lớp nguy hiểm) và **Focal Loss**:
    $$\mathcal{L}_{\text{Focal}} = -(1 - p_t)^\gamma \log(p_t)$$
    giúp giảm phạt mẫu dễ, **phạt rất nặng các mẫu khó / mẫu bị sai**.
- [ ] **Thực hành code:** Viết script tạo 1 bài toán phân loại mất cân bằng ($95\%$ lớp 0, $5\%$ lớp 1), so sánh `Accuracy`, `Precision`, `Recall`, `F1` giữa `CrossEntropyLoss()` thường vs `CrossEntropyLoss(weight=...)` (phạt nặng lớp 1).

### 2.2. Underfitting, Curriculum Learning, Overfitting & Giới hạn của Mô hình
- [ ] **Underfitting (Học không tới):**
  - Nguyên nhân 1: **Model quá ít tham số (Low Capacity)** — không đủ sức chứa để biểu diễn quy luật dữ liệu.
  - Nguyên nhân 2: **Cách train dở** (chọn `lr` sai, train quá ít epoch, tiền xử lý kém, hoặc ném ngay dữ liệu quá hỗn tạp ngay từ đầu).
- [ ] **Kiến thức bổ sung — Curriculum Learning (Học từ Dễ $\rightarrow$ Khó):**
  - Ví dụ trong ghi chú của bạn:
    1. *Giai đoạn 1 (Case dễ):* Ảnh rõ, 1 vật thể chính diện ở giữa khung hình để mạng (như AlexNet/YOLO) nắm khái quát hình dạng trước.
    2. *Giai đoạn 2 (Case khó hơn):* Vật bị lệch ra **góc ảnh**, bị che khuất một phần, ánh sáng yếu.
    3. *Giai đoạn 3 (Case rất khó):* **Đa tỷ lệ** (VD: con chó rất to chiếm giữa ảnh + con mèo rất nhỏ nằm ở góc).
  - Hiểu cách các kỹ thuật hiện đại như **Multi-scale Training**, **Mosaic Augmentation** (YOLOv4+) và **Hard Example Mining (OHEM)** hiện thực hóa ý tưởng này.
- [ ] **Overfitting, Mất cân bằng dữ liệu & Giới hạn của mô hình:**
  - **Data không cân bằng (Class Imbalance):** Model dễ học vẹt lớp chiếm đa số và bỏ mặc lớp thiểu số.
  - **Nguyên tắc thiết kế tập Eval / Test:** Tập Eval phải **cân bằng và đa dạng về câu hỏi/tình huống** (đủ case dễ, case góc khó, đủ mọi lớp) thì điểm đánh giá mới phản ánh đúng năng lực thực tế.
  - **Giới hạn của model (*Loss không xuống được nữa*):** Phân biệt 3 nguyên nhân khi loss chạm đáy đi ngang:
    1. Chạm **Model Capacity** (mạng quá nhỏ, cần tăng độ sâu/rộng).
    2. Chạm **Bayes Error / Irreducible Error** (dữ liệu gốc bị mờ, nhập nhằng hoặc sai nhãn $\rightarrow$ không mô hình nào giảm loss về $0$ được).
    3. **Learning Rate** không phù hợp hoặc kẹt tại vùng phẳng (*plateau*) $\rightarrow$ cần LR Scheduler.

### 2.3. Hiểu sâu ảnh hưởng của Batch Size
- [ ] Phân tích 3 mức Batch Size:
  - **Quá nhỏ (VD `B = 1` hoặc `2`):** Gradient mỗi bước bị **nhiễu mạnh** do phụ thuộc vào từng mẫu cá biệt, loss nhảy lên xuống dữ dội, kém ổn định cho `BatchNorm`, không tận dụng được GPU.
  - **Quá lớn (VD bằng gần hết tập Train):** Trung bình hóa gradient trên quá nhiều mẫu cùng lúc dẫn tới **vô tình che lấp lỗi của các mẫu khó / mẫu thiểu số** (tín hiệu sửa sai của vài mẫu sai bị hòa tan vào hàng trăm mẫu đã đúng), dễ hội tụ vào cực tiểu sắc nhọn (*sharp minima*) làm giảm khả năng tổng quát hóa, và dễ tràn VRAM.
  - **Mức cân bằng ("Batch Size bình thường"):** Thường chọn $8, 16, 32, 64$ (lũy thừa của $2$ tối ưu cho phần cứng) — vừa đủ ổn định gradient, vừa giữ lại độ nhiễu lành mạnh giúp thoát cực tiểu xấu.
- [ ] **Thực hành thí nghiệm:** Chạy lại `TinyAlexNet` trên Iris với `batch_size` lần lượt là `1`, `16`, và `90` (full-batch), vẽ biểu đồ Loss & so sánh độ mượt, tốc độ hội tụ và `Val/Test Acc`.

---

## PHẦN 3: Optimizer — Bản chất, So sánh & Tự Code `Adam`

### 3.1. Phân biệt rạch ròi vai trò của `Autograd` vs `Optimizer` (Tránh nhầm lẫn!)
- [ ] **Vị trí trong vòng lặp huấn luyện:**
  1. `optimizer.zero_grad()`: Xóa sạch gradient cũ trong `w.grad`.
  2. `logits = model(xb)` $\rightarrow$ `loss = criterion(logits, yb)`: Tính sai số.
  3. **`loss.backward()`:** Đây mới là bước **tính gradient** ($\frac{\partial \mathcal{L}}{\partial w}$) bằng PyTorch Autograd và lưu vào `w.grad` — *chứ không phải optimizer tính gradient!*
  4. **`optimizer.step()`:** Optimizer **nắm giữ `model.parameters()` và `learning rate` ($\eta$)**, đọc `w.grad` đã có và thực thi công thức cập nhật trọng số $w$.

### 3.2. Vì sao **Adam** vẫn rất tốt & So sánh các Optimizer khác
- [ ] **Hiểu công thức của Adam (*Adaptive Moment Estimation*):**
  Kết hợp hai ý tưởng mạnh nhất là **Momentum** (quán tính — trung bình trượt bậc 1 $m_t$) và **RMSProp** (tự điều chỉnh bước nhảy riêng cho từng trọng số — trung bình trượt bậc 2 $v_t$), kèm **Bias Correction** ở các bước đầu:
  $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
  $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad w_{t} = w_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
  - *Vì sao Adam vẫn rất tốt:* Hội tụ cực nhanh, ít phải dò `lr` vất vả, xử lý tốt gradient thưa và các đặc trưng có thang đo chênh lệch.
- [ ] **So sánh các Optimizer phổ biến khác:**
  - **SGD (Stochastic Gradient Descent):** Đơn giản ($w \leftarrow w - \eta g$), chậm nhưng thường tổng quát hóa rất tốt trên CNN nếu chỉnh `lr` khéo.
  - **SGD + Momentum / Nesterov (NAG):** Thêm quán tính vượt dốc/giảm rung lắc hẻm núi.
  - **AdaGrad:** Tự giảm `lr` cho tham số cập nhật nhiều (nhược: `lr` bị teo về $0$ quá sớm).
  - **RMSProp:** Khắc phục lỗi teo `lr` của AdaGrad bằng trung bình trượt hàm mũ (rất hợp RNN).
  - **AdamW:** Tách riêng **Weight Decay** khỏi bước cập nhật gradient của Adam (chuẩn mặc định cho Transformer/LLM ngày nay).
  - **MuSGD / Muon:** Optimizer mới kết hợp SGD & trực giao hóa ma trận (ứng dụng trong LLM và YOLO26).

### 3.3. Thực hành Code bắt buộc: Tự viết `class MyAdam` từ con số 0
- [ ] Tự cài đặt class `MyAdam(params, lr=0.001, betas=(0.9, 0.999), eps=1e-8)` có đủ:
  - Lưu trữ `self.params`, `self.lr`, trạng thái `m`, `v` và bộ đếm bước `t`.
  - Phương thức **`zero_grad()`** và phương thức **`.step()`** (chạy trong `with torch.no_grad():`).
- [ ] **Kiểm chứng:** Cho `MyAdam` và `torch.optim.Adam` chạy cùng bài toán hồi quy / `TinyAlexNet` với cùng seed khởi tạo, đối chiếu sai số trọng số sau 10 bước phải nhỏ hơn $10^{-6}$ (`torch.allclose`).

---

## PHẦN 4: Dữ liệu Chuỗi Thời gian — RNN, LSTM, Giá nhà & Chứng khoán

### 4.1. Lý thuyết cốt lõi về RNN & LSTM (+ Kiến thức nền bổ sung)
- [ ] **RNN (Recurrent Neural Network):**
  - Cơ chế giữ **trạng thái ẩn (Hidden State)** $h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + b)$ để mang trí nhớ từ quá khứ $t-1$ sang hiện tại $t$.
  - **Kiến thức bổ sung:** **BPTT** (*Backpropagation Through Time*) — tại sao chuỗi càng dài thì RNN chuẩn càng bị **Vanishing Gradient** (quên trí nhớ xa) hoặc **Exploding Gradient** (khắc phục bằng **Gradient Clipping**).
- [ ] **LSTM (Long Short-Term Memory):**
  - Bổ sung đường cao tốc trí nhớ dài hạn **Cell State ($C_t$)** và **3 cổng điều tiết** dùng hàm `Sigmoid` ($0 \to 1$):
    1. **Forget Gate ($f_t$):** Quyết định quên thông tin cũ nào.
    2. **Input Gate ($i_t$):** Quyết định nạp thêm thông tin mới nào.
    3. **Output Gate ($o_t$):** Quyết định xuất gì ra thành Hidden State $h_t$.
  - *(Đọc thêm ngắn gọn về **GRU** — bản rút gọn 2 cổng nhẹ hơn LSTM).*

### 4.2. Chứng khoán là gì & Đặc thù của Bài toán Dự đoán Chuỗi Thời gian
- [ ] **Hiểu cơ bản về Chứng khoán (Stock Market):**
  - Cổ phiếu đại diện cho phần sở hữu doanh nghiệp; giá biến động theo cung--cầu, tin tức vĩ mô, báo cáo tài chính và tâm lý thị trường.
  - Cấu trúc dữ liệu chuẩn dạng chuỗi thời gian **OHLCV**: `Open` (giá mở cửa), `High` (cao nhất), `Low` (thấp nhất), `Close` (đóng cửa), `Volume` (khối lượng giao dịch).
- [ ] **Kiến thức bổ sung BẮT BUỘC cho Time Series (rất hay sai khi mới làm!):**
  - **Sliding Window (Cửa sổ trượt):** Dùng $L$ ngày/tháng quá khứ $(x_{t-L}, \dots, x_{t-1})$ để dự đoán giá ngày $x_t$.
  - **Tuyệt đối KHÔNG `train_test_split(..., shuffle=True)`:** Phải chia theo **trục thời gian** (quá khứ làm Train $\rightarrow$ giai đoạn tiếp theo làm Val $\rightarrow$ tương lai gần nhất làm Test) để tránh **Look-ahead Bias (nhìn trước tương lai)**.
  - **Tính dừng (Stationarity) & Chuẩn hóa:** Giá chứng khoán/giá nhà thường tăng theo thời gian (không dừng); nên dự đoán **phần trăm thay đổi (return)** hoặc chuẩn hóa `MinMaxScaler`/`StandardScaler` chỉ `fit` trên tập Train.
  - **Cảnh báo thực tế với chứng khoán:** Giá chứng khoán có nhiễu cực cao (gần với *Random Walk*), model dễ học mẹo "đoán giá ngày mai $\approx$ giá hôm nay" làm biểu đồ trông rất khớp nhưng thực tế không dự báo được đảo chiều! Luôn phải so sánh với **Naive Baseline** ($\hat{y}_t = y_{t-1}$).

### 4.3. Thực hành Huấn luyện RNN & LSTM bằng PyTorch
- [ ] **Bài thực hành 1 — Dự đoán Giá nhà theo thời gian (`RNN` vs `LSTM`):**
  - Tải hoặc tạo tập dữ liệu chỉ số giá nhà theo tháng/quý (VD: chuỗi giá nhà trung bình theo năm + lãi suất/diện tích).
  - Cài đặt song song 2 mô hình `nn.RNN` và `nn.LSTM` (kèm `nn.Linear` đầu ra), huấn luyện bằng `MSELoss` + `Adam` với cửa sổ trượt `seq_len = 12`.
  - So sánh **RMSE / MAE** và vẽ biểu đồ đường **Giá thực tế vs Dự đoán của RNN vs LSTM** trên tập Test (cắt theo thời gian).
- [ ] **Bài thực hành 2 — Thử nghiệm dự đoán Chứng khoán:**
  - Dùng dữ liệu lịch sử OHLCV (VD tải bằng `yfinance` hoặc file `.csv` cổ phiếu VN/Mỹ), tạo đặc trưng bổ sung (Moving Average `MA5`, `MA20`, `% return`), train `LSTM` và đối chiếu thẳng với **Naive Baseline** để đánh giá khách quan.

---

## PHẦN 5: Task 7 (ResNet Skip Connections) & Image Segmentation (U-Net)

### 5.1. Task 7 — Study Residual Skip Connections (ResNet)
- [ ] **Lý thuyết toán học:**
  - Thay vì ép một khối CNN học trực tiếp hàm đích $H(x)$, ResNet học phần dư $F(x) = H(x) - x$ rồi cộng tắt đầu vào:
    $$y = F(x) + x$$
  - **Chứng minh giải quyết Vanishing Gradient:** Khi lan truyền ngược:
    $$\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} \cdot \frac{\partial y}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} \left(1 + \frac{\partial F(x)}{\partial x}\right)$$
    Số hạng **`+ 1`** tạo thành "đường cao tốc gradient" truyền thẳng tín hiệu lỗi từ lớp cuối về lớp đầu mà không bị triệt tiêu dù mạng sâu $50\text{–}152$ tầng!
- [ ] **Thực hành nhỏ:** Tự code `ResidualBlock` trong PyTorch (xử lý cả trường hợp khác số kênh bằng `1x1 Conv` projection shortcut), so sánh tốc độ giảm loss giữa 1 mạng Plain CNN sâu ($10$ tầng) vs mạng có Skip Connection ($10$ tầng).

### 5.2. Image Segmentation & Kiến trúc U-Net
- [ ] **Phân biệt 4 bài toán Thị giác máy tính:**
  1. **Classification:** 1 nhãn cho cả ảnh (*AlexNet*).
  2. **Object Detection:** Hộp chữ nhật + nhãn (*YOLO*).
  3. **Semantic Segmentation:** Phân loại đến **từng pixel** một (pixel nào là đường, pixel nào là xe, pixel nào là nền).
  4. **Instance Segmentation:** Phân loại từng pixel **và** tách riêng từng cá thể (*người 1* khác *người 2*, như `YOLO-seg`).
- [ ] **Kiến trúc U-Net (2015 — hình chữ U):**
  - **Encoder (Nhánh đi xuống):** `Conv2d` + `MaxPool2d` giảm độ phân giải ảnh để trích ngữ nghĩa (*"Cái gì?"*).
  - **Bottleneck (Đáy chữ U):** Tầng đặc trưng sâu nhất.
  - **Decoder (Nhánh đi lên):** Dùng **`nn.ConvTranspose2d`** (hoặc `Upsample + Conv2d`) phóng to lại đúng kích thước ảnh gốc để định vị từng pixel (*"Ở đâu?"*).
  - **Skip Connections nối ngang:** Ghép kênh (**`torch.cat` — Concatenate**) feature map độ phân giải cao từ Encoder sang Decoder để giữ sắc nét đường biên vật thể.
  - *Điểm ăn tiền khi so sánh:* **ResNet** dùng phép **Cộng (`+`)** để truyền gradient qua chiều sâu; **U-Net** dùng phép **Nối kênh (`concat`)** để khôi phục chi tiết không gian!
- [ ] **Kiến thức bổ sung — Hàm Loss & Metric cho Segmentation:**
  - **Binary Cross-Entropy (BCE) / Pixel-wise Cross-Entropy**, **Dice Score / Dice Loss** (cực tốt khi vật thể nhỏ hơn nền rất nhiều), và **mIoU** trên từng pixel.
- [ ] **Thực hành huấn luyện:** Tự viết `TinyUNet` bằng PyTorch, tạo bài toán tách nền hình học đơn giản (hoặc bộ ảnh y tế/thú cưng mini như Oxford-IIIT Pet), train bằng `BCEWithLogitsLoss + DiceLoss` và vẽ so sánh `Ảnh gốc | Mask thật | Mask dự đoán`.

---

## PHẦN 6: Lộ trình Tasks 8, 9, 10 (OCR $\rightarrow$ Transformer $\rightarrow$ DONUT)

### 6.1. Task 8 — Explore the `JaidedAI/EasyOCR` Repository
- [ ] Lên GitHub khảo sát cấu trúc mã nguồn **`JaidedAI/EasyOCR`** (chú ý các file `easyocr.py`, `detection.py`, `recognition.py`).
- [ ] **Hiểu kiến trúc Pipeline OCR 2 giai đoạn của EasyOCR:**
  1. **Giai đoạn 1 -- Text Detection (Tìm chữ nằm ở đâu):** Dùng mô hình **CRAFT** (*Character Region Awareness for Text Detection* — cũng dùng kiến trúc kiểu U-Net/VGG!) để khoanh vùng các dòng chữ.
  2. **Giai đoạn 2 -- Text Recognition (Đọc ra nội dung chữ):** Cắt từng vùng chữ $\rightarrow$ **Feature Extraction** (ResNet/VGG) $\rightarrow$ **Sequence Modeling** (**BiLSTM** — nối thẳng kiến thức Phần 4!) $\rightarrow$ **Prediction** dùng **CTC Loss / CTC Decoding** *(kiến thức bổ sung: giải mã chuỗi chữ có độ dài bất kỳ mà không cần cắt từng ký tự riêng lẻ)*.
- [ ] **Thực hành:** Cài `pip install easyocr`, chạy thử đọc chữ tiếng Việt + tiếng Anh trên 3--5 ảnh thật (hóa đơn, biển báo, slide) và vẽ khung kèm văn bản nhận diện được.

### 6.2. Task 9 — Read *"Attention Is All You Need"* (2017)
- [ ] **Bước chuẩn bị:** Xin mọi người trong Lab **slide bài giảng đồng hành** trước khi đọc paper gốc.
- [ ] **Kiến thức nền bổ sung cần học song song khi đọc Paper:**
  - **Tokenization & Word Embeddings** (biến chữ thành vector số).
  - **Positional Encoding:** Vì Transformer bỏ hoàn toàn RNN (xử lý song song tất cả các từ cùng lúc) nên phải cộng thêm mã hóa vị trí ($\sin / \cos$) để biết thứ tự từ.
  - **Layer Normalization** (chuẩn hóa trên từng mẫu, khác với BatchNorm chuẩn hóa theo batch).
- [ ] **Trọng tâm cốt lõi của Paper 2017:**
  - **Scaled Dot-Product Self-Attention:**
    $$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V$$
    *(Hiểu bản chất Query $Q$, Key $K$, Value $V$ và lý do chia $\sqrt{d_k}$ để tránh Softmax bão hòa dẫn đến Vanishing Gradient).*
  - **Multi-Head Attention:** Cho phép mô hình chú ý đồng thời nhiều mối quan hệ ngữ nghĩa khác nhau.
  - **Cấu trúc Encoder--Decoder** kèm **Masked Self-Attention** ở Decoder (không cho nhìn trộm từ tương lai khi sinh văn bản) và **Residual Connection** (`Add & Norm` -- nối thẳng từ Task 7!).
- [ ] **Thực hành code:** Tự viết 1 lớp `ScaledDotProductAttention` và `MultiHeadAttention` tối giản (~30 dòng PyTorch) để kiểm chứng kích thước ma trận $Q, K, V$ và trọng số Attention.

### 6.3. Task 10 — Run the DONUT Model on Google Colab
- [ ] **Tìm hiểu kiến trúc DONUT (*Document Understanding Transformer*):**
  - Hiểu sự khác biệt đột phá so với **EasyOCR**: DONUT là mô hình **OCR-free** (bỏ hẳn bước đọc chữ trung gian dễ tích tụ lỗi), đi thẳng từ **Ảnh tài liệu $\rightarrow$ Cấu trúc JSON** (VD đọc thẳng hóa đơn ra `{tên_quán, tổng_tiền, ngày_mua}`).
  - Kiến trúc gồm: **Swin Transformer (Vision Encoder)** đọc ảnh tài liệu $\rightarrow$ **BART (Text Decoder)** sinh chuỗi JSON có cấu trúc.
- [ ] **Thực hành trên Google Colab (dùng GPU T4 miễn phí):**
  - Tìm và chạy một Google Colab notebook cho DONUT (sử dụng `transformers` của Hugging Face, VD `naver-clova-ix/donut-base-finetuned-cord-v2` cho hóa đơn hoặc `docvqa` cho hỏi đáp tài liệu).
  - Đưa 3--5 ảnh hóa đơn / tài liệu mẫu chạy **inference**, in kết quả JSON thu được và so sánh trực tiếp ưu/nhược điểm với **EasyOCR (Task 8)**.

---

## PHẦN 7: AI Engineering, Triển khai LLM Local & Chuyên đề Mở rộng

### 7.1. Inference (Suy luận mô hình trong thực tế)
- [ ] Phân biệt rõ **Training** vs **Inference** (không `backward`, `model.eval()`, `torch.no_grad()`, tối ưu tốc độ & chi phí).
- [ ] **Kiến thức bổ sung cần nắm về Inference tốc độ cao:**
  - **Chỉ số đo cho LLM:** **TTFT** (*Time To First Token* -- thời gian hiện chữ đầu tiên) và **Throughput** (số tokens/giây).
  - **Quantization (Lượng tử hóa):** Ép trọng số từ `FP32` xuống `FP16`, `INT8`, `INT4` (định dạng `GGUF` như `Q4_K_M`) giúp giảm mạnh dung lượng RAM/VRAM để chạy được trên laptop thường.
  - **KV Cache:** Lưu lại cặp $(K, V)$ của các token đã sinh trước đó trong Self-Attention để không phải tính lại từ đầu ở mỗi token mới.
  - **Export mô hình CV (YOLO/ResNet):** Xuất sang **ONNX / TensorRT** để tăng tốc suy luận.

### 7.2. Ollama — Chạy LLM cục bộ (Local)
- [ ] Tìm hiểu **Ollama là gì:** Công cụ đóng gói và chạy các LLM mã nguồn mở (Llama 3, Qwen 2.5/3, Gemma, DeepSeek...) ngay trên máy cá nhân với mô hình lượng tử hóa GGUF, đồng thời tự bật một **Local HTTP API Server** (`http://localhost:11434`).
- [ ] **Thực hành:**
  - Cài đặt Ollama trên máy, tải và chạy thử 1 model nhẹ (VD `ollama run qwen2.5:3b` hoặc `llama3.2:3b` phù hợp RAM laptop).
  - Viết script Python ngắn gọi API cục bộ của Ollama (`POST http://localhost:11434/api/chat`).

### 7.3. Streaming, AI-SDK & Chunk *(Reminder cho anh)*
- [ ] **Hiểu bản chất Streaming & Chunk:**
  - LLM sinh văn bản kiểu **Autoregressive** (sinh tuần tự từng token một).
  - Nếu chờ sinh xong toàn bộ câu trả lời mới gửi về (Non-streaming), người dùng phải đợi 10--20 giây màn hình trắng.
  - **Streaming** chia câu trả lời thành các mảnh nhỏ gọi là **Chunk** (mỗi chunk chứa 1 hoặc vài token) và đẩy liên tục về client ngay khi sinh ra qua giao thức **SSE (*Server-Sent Events*)**.
- [ ] **Tìm hiểu AI-SDK (VD: Vercel AI SDK / OpenAI-compatible SDK):**
  - Vai trò: Tầng trừu tượng hóa giúp lập trình viên đổi qua lại giữa OpenAI, Gemini, Ollama chỉ bằng 1 dòng cấu hình, có sẵn hàm `streamText(...)`, quản lý lịch sử chat, gọi công cụ (*Tool Calling*) và tự xử lý luồng **Chunk** lên giao diện web mượt mà.
- [ ] **Thực hành nhỏ:** Bật `"stream": true` khi gọi API Ollama từ Python (hoặc dùng 1 demo nhỏ với AI-SDK), in từng **chunk** ra màn hình ngay khi nhận được và đo thử **TTFT** so với lúc tắt streaming.
- [ ] **Reminder:** Nhớ nhắc anh hướng dẫn / trao đổi sâu thêm về phần **Streaming, AI-SDK và xử lý Chunk** trong ứng dụng thực tế.

### 7.4. Talking Face (Tìm hiểu tổng quan chuyên đề)
- [ ] **Bài toán Talking Face là gì?** Tạo video khuôn mặt nói chuyện tự nhiên khớp từng âm tiết từ **1 ảnh tĩnh / 1 video mặt nguồn** + **1 đoạn âm thanh giọng nói (Audio)** (*Audio-driven Talking Head / Lip-Sync*).
- [ ] **Pipeline tổng quát cần hiểu:**
  1. **Audio Encoder:** Trích xuất đặc trưng âm thanh theo từng khung thời gian (Mel-Spectrogram / Wav2Vec2 / HuBERT).
  2. **Face / Motion Generator:** Học ánh xạ từ đặc trưng âm thanh sang chuyển động môi, chớp mắt, gật đầu (các mốc tiêu biểu: **Wav2Lip** đồng bộ môi bằng GAN + SyncNet, **SadTalker** tạo chuyển động 3D biểu cảm tự nhiên, **LivePortrait / Hallo / EchoMimic** thế hệ mới dùng Diffusion).
- [ ] **Đầu ra cần có:** Tóm tắt 1 trang so sánh kiến trúc, đầu vào/đầu ra và giới hạn thực tế (độ tự nhiên, tốc độ inference, vấn đề đạo đức/Deepfake) của 2--3 mô hình Talking Face tiêu biểu.

---

## PHẦN 8: Danh sách Kiến thức Nền Bổ sung (Ngoài các Note gốc)

Các chủ đề này được thêm vào để lấp kín khoảng trống giữa những phần bạn đã học (Tasks 1--6 & YOLO) và các nhiệm vụ mới ở trên:
- [ ] **BPTT & Gradient Clipping** $\rightarrow$ Hiểu trọn vẹn cách train RNN/LSTM không bị nổ gradient.
- [ ] **Time-Series Split & Naive Baseline** $\rightarrow$ Tránh lỗi rò rỉ tương lai khi làm bài toán giá nhà / chứng khoán.
- [ ] **Kalman Filter + IoU / Re-ID (ByteTrack / DeepSORT)** $\rightarrow$ Cầu nối từ YOLO sang bài toán theo dõi "anh Grab".
- [ ] **Focal Loss & Class Weighting** $\rightarrow$ Cơ sở toán học cho kỹ thuật "phạt nặng" khi dữ liệu lệch lớp.
- [ ] **ConvTranspose2d, Dice Loss & mIoU** $\rightarrow$ Nền tảng bắt buộc để tự build và đánh giá U-Net.
- [ ] **CTC Loss** $\rightarrow$ Giải mã chuỗi ký tự độ dài bất kỳ trong EasyOCR.
- [ ] **Tokenization, Positional Encoding, LayerNorm & KV Cache** $\rightarrow$ Nền tảng đọc hiểu paper Transformer (2017), DONUT và tối ưu Inference LLM.
- [ ] **Quantization (GGUF) & SSE (Server-Sent Events)** $\rightarrow$ Hiểu cách Ollama chạy nhẹ trên máy cá nhân và cách đẩy từng **Chunk** khi Streaming.
