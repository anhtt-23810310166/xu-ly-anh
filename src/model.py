"""
Module huấn luyện mô hình và dự đoán chữ số viết tay (Thành viên 2 phụ trách).

Quy ước đầu vào / đầu ra chuẩn:
- Đầu vào dự đoán 1 chữ số: numpy.ndarray shape (28, 28), dtype float32, giá trị [0.0, 1.0].
- Đầu ra dự đoán: (label: int, confidence: float) với label trong 0..9 và confidence in [0.0, 1.0].
"""

from typing import List, Tuple
import numpy as np

DEFAULT_MODEL_PATH = "models/digit_cnn.keras"


def build_model():
    """Khởi tạo kiến trúc mô hình nhận diện chữ số (ví dụ: CNN 2-3 lớp Conv2D).

    Returns:
        Mô hình đã compile (hoặc pipeline sklearn/PyTorch tùy chọn).
    """
    raise NotImplementedError("Thành viên 2 cần hoàn thiện hàm build_model()")


def train_and_evaluate(
    epochs: int = 10,
    batch_size: int = 64,
    model_path: str = DEFAULT_MODEL_PATH,
) -> dict:
    """Tải dữ liệu MNIST, huấn luyện, đánh giá và lưu mô hình + biểu đồ vào results/.

    Yêu cầu:
    - Lưu mô hình tốt nhất vào `model_path`.
    - Xuất biểu đồ Accuracy/Loss và Confusion Matrix vào thư mục `results/`.
    - Trả về dict chứa các chỉ số đánh giá (accuracy, loss,...).
    """
    raise NotImplementedError("Thành viên 2 cần hoàn thiện hàm train_and_evaluate()")


def load_trained_model(model_path: str = DEFAULT_MODEL_PATH):
    """Tải mô hình đã huấn luyện từ ổ đĩa."""
    raise NotImplementedError("Thành viên 2 cần hoàn thiện hàm load_trained_model()")


def predict_digit(model, digit_28x28: np.ndarray) -> Tuple[int, float]:
    """Dự đoán 1 chữ số từ ảnh chuẩn hóa (28, 28).

    Args:
        model: Mô hình đã load.
        digit_28x28: Mảng float32 shape (28, 28), giá trị [0.0, 1.0].

    Returns:
        (nhan_du_doan, do_tin_cay)
    """
    raise NotImplementedError("Thành viên 2 cần hoàn thiện hàm predict_digit()")


def predict_batch(model, digits: List[np.ndarray]) -> List[Tuple[int, float]]:
    """Dự đoán danh sách nhiều chữ số theo thứ tự."""
    return [predict_digit(model, d) for d in digits]


if __name__ == "__main__":
    train_and_evaluate()
