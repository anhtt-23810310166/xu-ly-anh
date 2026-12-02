# Nhận diện chữ số viết tay (Handwritten Digit Recognition)

Dự án môn Xử lý ảnh — Nhóm 3 thành viên làm việc trên GitHub theo mô hình **Feature Branch + Pull Request** (chỉ Trưởng nhóm duyệt và merge vào `main`).

## Cấu trúc thư mục

```text
├── app.py                     # Giao diện demo Streamlit (upload/vẽ ảnh và hiển thị kết quả)
├── requirements.txt           # Danh sách thư viện Python cần cài
├── TASKS.md                   # Bảng phân công nhiệm vụ chi tiết cho từng thành viên
├── models/                    # Nơi lưu mô hình đã huấn luyện (.keras / .h5 / .pkl)
├── results/                   # Biểu đồ huấn luyện, Confusion Matrix
├── samples/                   # Ảnh chữ số viết tay mẫu để test thực tế
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # [TV1] Tiền xử lý ảnh & tách từng chữ số về chuẩn 28x28
│   └── model.py               # [TV2] Huấn luyện CNN trên MNIST & hàm dự đoán
└── tests/
    ├── test_preprocessing.py  # [TV1] Kiểm thử tiền xử lý ảnh
    └── test_model.py          # [TV2] Kiểm thử mô hình
```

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
