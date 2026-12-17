# Phân công nhiệm vụ chi tiết (Nhóm 3 người)

## Nguyên tắc phối hợp
- **Trưởng nhóm (Lead — cầm `main`):** Quản lý kiến trúc, khóa nhánh `main` (Branch Protection), review & merge PR, test tích hợp toàn hệ thống.
- **Thành viên 1 (TV1 — Tiền xử lý ảnh OpenCV):** Chỉ sửa `src/preprocessing.py`, `tests/test_preprocessing.py`, `samples/`.
- **Thành viên 2 (TV2 — Mô hình ML/DL & Giao diện):** Chỉ sửa `src/model.py`, `app.py`, `tests/test_model.py`, `models/`, `results/`.

> **Chuẩn giao tiếp bắt buộc giữa TV1 và TV2:**
> - `extract_digits(image)` trả về list `[((x, y, w, h), digit_28x28), ...]` sắp xếp từ trái sang phải.
> - `preprocess_image_with_steps(image)` trả về dict ảnh và thông số các bước trung gian OpenCV (`gray`, `blurred`, `illum_corrected`, `inverted_binary`, `final_binary` khớp hoàn toàn với `preprocess_image(image)`).
> - Mỗi `digit_28x28` phải là `numpy.ndarray`, `shape=(28, 28)`, `dtype=np.float32`, giá trị `[0.0, 1.0]`, nền đen (`0.0`), chữ trắng (`1.0`).
> - `predict_digit(model, digit_28x28)` nhận đúng mảng `(28, 28)` đó và trả về `(label: int, confidence: float)`.

---

## Chi tiết công việc từng người

### 1. Trưởng nhóm (Người cầm `main`)
- [x] Push bộ khung ban đầu lên nhánh `main` trên GitHub.
- [x] Vào **Settings -> Branches -> Add branch protection rule** cho `main`:
  - Bật **Require a pull request before merging** (`Require approvals: 1`).
  - Bật **Do not allow bypassing the above settings** (hoặc giữ quyền admin để tự merge khi duyệt PR).
- [x] Mời 2 thành viên vào repo (**Settings -> Collaborators**, quyền `Write`).
- [x] Duyệt PR theo từng giai đoạn (PR1 -> PR2 -> PR3), kiểm tra code không phá chuẩn giao tiếp, chạy `pytest` và `streamlit run app.py` để nghiệm thu.

---

### 2. Thành viên 1 — Tiền xử lý ảnh & Tách chữ số (OpenCV)
**File phụ trách:** `src/preprocessing.py`, `tests/test_preprocessing.py`, `samples/`

- **Giai đoạn 1 (PR #1 — Nhánh `feat/preprocessing-binarize`):**
  - Hoàn thiện `preprocess_image(image)` và `preprocess_image_with_steps(image)`:
    - Chuyển ảnh BGR/BGRA/Grayscale sang Grayscale.
    - Khử nhiễu bằng `cv2.GaussianBlur` với kích thước kernel thích nghi theo độ phân giải.
    - Tự động phát hiện và cân bằng ánh sáng / khử bóng đổ bằng hình thái học (`MORPH_CLOSE`/`MORPH_OPEN`).
    - Nhị phân hóa bằng `cv2.threshold(..., cv2.THRESH_OTSU)` và tự kiểm tra tách biệt lớp.
    - Tự động kiểm tra nền: nếu nền sáng hơn chữ (ảnh chụp giấy trắng mực đen), tự đảo bit (`cv2.bitwise_not`) để luôn ra **nền đen, chữ trắng**.
    - Loại nhiễu chấm nhỏ (`connectedComponentsWithStats`) và áp dụng phép toán hình thái học (`dilate`/`morphologyEx`) nhẹ nếu nét viết quá mảnh.
- **Giai đoạn 2 (PR #2 — Nhánh `feat/preprocessing-extract`):**
  - Hoàn thiện `format_digit_roi(roi, target_size=28)`:
    - Giữ nguyên tỷ lệ khung hình, padding thành hình vuông.
    - Resize về `20x20` rồi đặt vào tâm khung `28x28` (chuẩn MNIST).
    - Chuẩn hóa về `float32` trong `[0.0, 1.0]`.
  - Hoàn thiện `extract_digits(image)`:
    - Tìm contour bằng `cv2.findContours(..., cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)`.
    - Lọc bỏ nhiễu (box có `w < 5` hoặc `h < 10`, hoặc diện tích quá nhỏ).
    - Tách các cặp chữ số dính nét nhẹ theo chiều ngang bằng hình chiếu dọc (*Vertical Projection*, `_try_split_touching_roi`).
    - Sắp xếp các box theo thứ tự đọc nhiều dòng: từng hàng từ trên xuống dưới, trái sang phải (`_sort_items_reading_order`).
    - Trả về danh sách `[((x, y, w, h), digit_28x28), ...]`.
- **Giai đoạn 3 (PR #3 — Nhánh `feat/preprocessing-tests`):**
  - Thêm 5–10 ảnh viết tay thực tế (1 chữ số và dãy nhiều chữ số) vào `samples/`.
  - Viết test trong `tests/test_preprocessing.py` kiểm tra đúng `shape == (28, 28)`, `dtype == float32`, giá trị nằm trong `[0.0, 1.0]`, tách đúng số lượng chữ số trên ảnh mẫu, sắp xếp nhiều dòng và tách chữ số dính nhẹ.

---

### 3. Thành viên 2 — Huấn luyện mô hình & Giao diện Demo
**File phụ trách:** `src/model.py`, `app.py`, `tests/test_model.py`, `models/`, `results/`

- **Giai đoạn 1 (PR #1 — Nhánh `feat/model-cnn`):**
  - Hoàn thiện `build_model()` trong `src/model.py`: xây dựng mạng CNN (Conv2D -> MaxPooling2D -> Dropout -> Dense) trên tập MNIST (`keras.datasets.mnist`).
  - Chuẩn hóa ảnh train về `[0.0, 1.0]`, thêm **Data Augmentation** nhẹ (xoay ±10°, dịch chuyển ±10%, zoom ±10%) để mô hình nhận tốt chữ viết tay thực tế ngoài đời.
  - Hoàn thiện `train_and_evaluate()`: train đạt Accuracy >= 98.5% trên tập test, lưu model vào `models/digit_cnn.keras`, xuất biểu đồ Accuracy/Loss và Confusion Matrix vào `results/`.
- **Giai đoạn 2 (PR #2 — Nhánh `feat/model-predict`):**
  - Hoàn thiện `load_trained_model()` và `predict_digit(model, digit_28x28)` trả về `(int(label), float(confidence))`.
  - Viết unit test trong `tests/test_model.py` (kiểm tra load model, input `(28, 28)` trả về `0 <= label <= 9` và `0.0 <= confidence <= 1.0`).
- **Giai đoạn 3 (PR #3 — Nhánh `feat/ui-streamlit`):**
  - Hoàn thiện `app.py` bằng Streamlit:
    - Cho phép chọn ảnh mẫu từ `samples/`, upload ảnh từ máy (`.jpg`, `.png`) hoặc **vẽ chữ số trực tiếp** trên bảng vẽ tương tác (`st.components.v2.component`).
    - Gọi `extract_digits(image)`, `preprocess_image_with_steps(image)` từ `src.preprocessing` và `predict_batch(model, digits)` từ `src.model`.
    - Vẽ khung chữ nhật (bounding box) + nhãn số + % độ tin cậy lên ảnh kết quả (tự động tránh đè nhãn nhau khi các số đứng sát).
    - Hiển thị dải **5 bước tiền xử lý ảnh (OpenCV)** (`Các bước tiền xử lý ảnh (OpenCV)`), chuỗi số nhận diện được (ví dụ: `"2026"`), bảng ảnh `28x28` sau tiền xử lý và tab **Đánh giá mô hình CNN** (`results/`).
