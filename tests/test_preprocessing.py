"""Unit tests cho module tiền xử lý ảnh (Thành viên 1 phụ trách)."""

import numpy as np


def test_placeholder_preprocessing():
    """Thay thế bằng test thật cho preprocess_image, format_digit_roi, extract_digits."""
    dummy = np.zeros((28, 28), dtype=np.float32)
    assert dummy.shape == (28, 28)
