"""
Module tiền xử lý ảnh và tách chữ số viết tay (Thành viên 1 phụ trách).

Quy ước đầu vào / đầu ra chuẩn để ghép với module model.py:
- Ảnh đầu vào: numpy.ndarray (BGR hoặc Grayscale, uint8).
- Ảnh chữ số sau chuẩn hóa: numpy.ndarray shape (28, 28), dtype float32,
  giá trị chuẩn hóa trong [0.0, 1.0], nền đen (0.0) - chữ trắng (1.0) giống MNIST.
"""

from typing import List, Tuple
import numpy as np


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Chuyển ảnh BGR/RGB sang ảnh nhị phân nền đen chữ trắng.

    Các bước gợi ý:
    1. Chuyển sang ảnh xám (cv2.cvtColor).
    2. Khử nhiễu (GaussianBlur hoặc medianBlur).
    3. Nhị phân hóa (Otsu hoặc Adaptive Threshold) sao cho nền đen, chữ trắng.

    Args:
        image: Ảnh gốc dạng numpy.ndarray.

    Returns:
        Ảnh nhị phân 2D (H, W), dtype uint8, giá trị 0 hoặc 255.
    """
    raise NotImplementedError("Thành viên 1 cần hoàn thiện hàm preprocess_image()")


def format_digit_roi(roi: np.ndarray, target_size: int = 28) -> np.ndarray:
    """Chuẩn hóa 1 vùng ảnh chữ số (ROI) về kích thước 28x28 chuẩn MNIST.

    Gợi ý:
    - Giữ nguyên tỷ lệ khung hình (aspect ratio), thêm viền đen (padding) thành hình vuông.
    - Resize về (20, 20) rồi đặt vào giữa khung (28, 28) để giống chuẩn MNIST.
    - Chuẩn hóa pixel về [0.0, 1.0], dtype float32.

    Args:
        roi: Ảnh nhị phân 2D của 1 chữ số.
        target_size: Kích thước đầu ra mặc định 28.

    Returns:
        Mảng float32 shape (28, 28), giá trị trong [0.0, 1.0].
    """
    raise NotImplementedError("Thành viên 1 cần hoàn thiện hàm format_digit_roi()")


def extract_digits(image: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    """Tìm và tách toàn bộ chữ số trong 1 ảnh (hỗ trợ 1 hoặc nhiều chữ số).

    Gợi ý:
    - Gọi preprocess_image(image).
    - Dùng cv2.findContours để tìm các contour bên ngoài (RETR_EXTERNAL).
    - Lọc bỏ nhiễu (bounding box quá nhỏ).
    - Sắp xếp các bounding box từ trái sang phải (theo tọa độ x).
    - Với mỗi box (x, y, w, h), cắt ROI và gọi format_digit_roi(roi).

    Args:
        image: Ảnh gốc BGR/Grayscale.

    Returns:
        Danh sách các phần tử ((x, y, w, h), digit_28x28), sắp xếp từ trái sang phải.
    """
    raise NotImplementedError("Thành viên 1 cần hoàn thiện hàm extract_digits()")
