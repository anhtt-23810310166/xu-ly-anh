# Nhận diện chữ số viết tay (Handwritten Digit Recognition)

Dự án môn Xử lý ảnh — Nhóm 3 thành viên làm việc trên GitHub theo mô hình **Feature Branch + Pull Request** (chỉ Trưởng nhóm duyệt và merge vào `main`).

## Cấu trúc thư mục

```text
├── app.py                     # Giao diện demo Streamlit (ảnh mẫu, upload ảnh, bảng vẽ trực tiếp CCv2, 5 bước OpenCV, biểu đồ CNN)
├── requirements.txt           # Danh sách thư viện Python cần cài
├── TASKS.md                   # Bảng phân công nhiệm vụ chi tiết cho từng thành viên
├── models/                    # Nơi lưu mô hình đã huấn luyện (.keras / .h5 / .pkl)
├── results/                   # Biểu đồ huấn luyện, Confusion Matrix
├── samples/                   # Ảnh chữ số viết tay mẫu để test thực tế
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # [TV1] Tiền xử lý ảnh, tách số dính, sắp nhiều dòng & chuẩn hóa 28x28
│   └── model.py               # [TV2] Huấn luyện CNN trên MNIST & hàm dự đoán
└── tests/
    ├── test_preprocessing.py  # [TV1] Kiểm thử tiền xử lý ảnh
    └── test_model.py          # [TV2] Kiểm thử mô hình
```

## Pipeline xử lý ảnh và nhận diện

1. **Chuyển xám & lọc nhiễu:** Chuyển ảnh BGR/BGRA/Grayscale sang ảnh xám 2D và làm mịn bằng `GaussianBlur` (kernel `3×3`, `5×5` hoặc `7×7` thích nghi theo kích thước ảnh).
2. **Cân bằng sáng / khử bóng đổ:** Tự động phát hiện vùng sáng không đều theo lưới 4×4 và ước lượng nền bằng hình thái học (`MORPH_CLOSE` / `MORPH_OPEN`) để khử bóng đổ.
3. **Nhị phân hóa Otsu & đảo nền:** Tìm ngưỡng tự động bằng Otsu và kiểm tra viền ảnh để tự đảo bit, đảm bảo đầu ra luôn là nền đen (`0`) – chữ trắng (`255`).
4. **Lọc nhiễu & làm dày nét:** Loại các chấm nhiễu siêu nhỏ bằng `connectedComponentsWithStats`, đồng thời làm dày nét mảnh bằng `distanceTransform` kết hợp `MORPH_CLOSE`/`dilate`.
5. **Tách Contour, cắt số dính & dự đoán CNN:** Tìm contour, gộp mảnh nét đứt, tách chữ số dính nhẹ bằng hình chiếu dọc (*Vertical Projection*), sắp xếp nhiều dòng theo thứ tự đọc (trên xuống dưới, trái sang phải), căn trọng tâm về `28×28` chuẩn MNIST và dự đoán bằng CNN (`99.24%` Test Accuracy trên MNIST, `40/40` kiểm thử đạt). Hỗ trợ vẽ tay trực tiếp trên Streamlit.

## Cài đặt môi trường

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

## Chạy thử

```bash
# Huấn luyện mô hình
python -m src.model

# Chạy kiểm thử
pytest

# Chạy giao diện demo
streamlit run app.py
```

## Quy trình làm việc GitHub (Bắt buộc)

1. **Tuyệt đối không push trực tiếp lên `main`.** Nhánh `main` chỉ nhận code thông qua **Pull Request (PR)** được Trưởng nhóm duyệt.
2. Trước khi làm task mới, kéo code mới nhất từ `main` và tạo nhánh riêng:
   ```bash
   git checkout main
   git pull origin main
   git checkout -b feat/ten-tinh-nang
   ```
   Quy ước đặt tên nhánh:
   - Thành viên 1 (Xử lý ảnh): `feat/preprocessing-...`
   - Thành viên 2 (Model & UI): `feat/model-...` hoặc `feat/ui-...`
3. Chỉ sửa các file thuộc phạm vi của mình (xem `TASKS.md`) để tránh xung đột code.
4. Khi hoàn thành, chạy `pytest` thành công rồi push nhánh và tạo Pull Request về `main`:
   ```bash
   git add .
   git commit -m "feat: mo ta ngan gon viec da lam"
   git push -u origin feat/ten-tinh-nang
   ```
5. Nhắn Trưởng nhóm vào GitHub review và bấm **Merge Pull Request**.
