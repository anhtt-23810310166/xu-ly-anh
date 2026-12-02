"""Unit tests cho module mô hình (Thành viên 2 phụ trách)."""

import numpy as np


def test_placeholder_model():
    """Thay thế bằng test thật cho load_trained_model và predict_digit."""
    dummy = np.zeros((28, 28), dtype=np.float32)
    assert dummy.dtype == np.float32
