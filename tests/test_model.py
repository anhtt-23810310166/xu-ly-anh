"""Unit tests cho module mô hình nhận diện chữ số viết tay (Thành viên 2 phụ trách)."""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.model import (
    DEFAULT_MODEL_PATH,
    build_model,
    load_trained_model,
    predict_batch,
    predict_digit,
)
from src.preprocessing import extract_digits

MODEL_FILE = ROOT_DIR / DEFAULT_MODEL_PATH
SAMPLES_DIR = ROOT_DIR / "samples"


@pytest.fixture(scope="module")
def temp_saved_model_path(tmp_path_factory):
    """Lưu tạm một mô hình CNN vừa khởi tạo để test load_trained_model độc lập."""
    model = build_model()
    path = tmp_path_factory.mktemp("models") / "test_cnn.keras"
    model.save(path, include_optimizer=False)
    return str(path)


@pytest.fixture(scope="module")
def trained_model():
    """Tải mô hình đã huấn luyện trên MNIST nếu có sẵn trên đĩa."""
    if not MODEL_FILE.is_file():
        pytest.skip(f"Chưa có mô hình đã huấn luyện tại {MODEL_FILE}")
    return load_trained_model(str(MODEL_FILE))


# ---------------------------------------------------------------------------
# 1. Kiểm thử kiến trúc & load_trained_model()
# ---------------------------------------------------------------------------


def test_build_model_input_and_output_shapes():
    """Mô hình nhận đầu vào (None, 28, 28, 1) và xuất ra 10 lớp xác suất."""
    model = build_model()
    assert model.input_shape == (None, 28, 28, 1)
    assert model.output_shape == (None, 10)


def test_load_trained_model_from_file(temp_saved_model_path):
    """load_trained_model() tải thành công file .keras hợp lệ."""
    loaded = load_trained_model(temp_saved_model_path)
    assert loaded.input_shape == (None, 28, 28, 1)
    assert loaded.output_shape == (None, 10)


def test_load_trained_model_missing_file_raises(tmp_path):
    """Đường dẫn model không tồn tại phải raise FileNotFoundError."""
    missing = tmp_path / "does_not_exist.keras"
    with pytest.raises(FileNotFoundError):
        load_trained_model(str(missing))


# ---------------------------------------------------------------------------
# 2. Kiểm thử chuẩn giao tiếp predict_digit() & predict_batch()
# ---------------------------------------------------------------------------


def test_predict_digit_contract(temp_saved_model_path):
    """Input (28, 28) float32 [0.0, 1.0] phải trả về (int 0..9, float 0..1)."""
    model = load_trained_model(temp_saved_model_path)
    dummy = np.zeros((28, 28), dtype=np.float32)
    dummy[6:22, 11:17] = 1.0

    label, confidence = predict_digit(model, dummy)

    assert isinstance(label, int)
    assert 0 <= label <= 9
    assert isinstance(confidence, float)
    assert 0.0 <= confidence <= 1.0


def test_predict_digit_invalid_input_raises(temp_saved_model_path):
    """Đầu vào sai kiểu, sai shape hoặc chứa NaN phải raise ValueError."""
    model = load_trained_model(temp_saved_model_path)

    with pytest.raises(ValueError):
        predict_digit(model, np.zeros((20, 20), dtype=np.float32))

    with pytest.raises(ValueError):
        predict_digit(model, np.zeros((28, 28, 3), dtype=np.float32))

    bad_nan = np.zeros((28, 28), dtype=np.float32)
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        predict_digit(model, bad_nan)

    with pytest.raises(ValueError):
        predict_digit(model, [[0.0] * 28] * 28)


def test_predict_batch_empty_and_multiple(temp_saved_model_path):
    """predict_batch() xử lý tốt list rỗng và khớp kết quả với predict_digit()."""
    model = load_trained_model(temp_saved_model_path)

    assert predict_batch(model, []) == []

    rng = np.random.default_rng(42)
    digits = [rng.random((28, 28), dtype=np.float32) for _ in range(4)]
    batch_results = predict_batch(model, digits)

    assert len(batch_results) == 4
    for digit, (label, conf) in zip(digits, batch_results):
        single_label, single_conf = predict_digit(model, digit)
        assert isinstance(label, int) and 0 <= label <= 9
        assert isinstance(conf, float) and 0.0 <= conf <= 1.0
        assert label == single_label
        assert abs(conf - single_conf) < 1e-5


# ---------------------------------------------------------------------------
# 3. Kiểm thử với mô hình đã huấn luyện thật (nếu có models/digit_cnn.keras)
# ---------------------------------------------------------------------------


def test_trained_model_predicts_sample_multi_2026(trained_model):
    """Mô hình đã huấn luyện nhận diện chính xác chuỗi '2026' qua pipeline TV1 -> TV2."""
    sample_path = SAMPLES_DIR / "multi_2026.png"
    assert sample_path.is_file()

    image = cv2.imread(str(sample_path))
    extracted = extract_digits(image)
    digits = [digit for _, digit in extracted]

    results = predict_batch(trained_model, digits)
    predicted_str = "".join(str(label) for label, _ in results)

    assert predicted_str == "2026"
    assert all(conf >= 0.7 for _, conf in results)


@pytest.mark.parametrize(
    "filename,expected_text",
    [
        ("single_3_white_paper.png", "3"),
        ("single_7_dark_bg.png", "7"),
        ("single_8_shadow.png", "8"),
        ("single_0_thin_pen.png", "0"),
        ("multi_42_shadow.png", "42"),
        ("multi_159_blue_ink.png", "159"),
        ("multi_8037_dark_board.png", "8037"),
        ("multi_0123456789.png", "0123456789"),
    ],
)
def test_trained_model_on_realistic_samples(trained_model, filename, expected_text):
    """Kiểm tra độ chính xác tích hợp trên các ảnh mẫu thực tế trong samples/."""
    image = cv2.imread(str(SAMPLES_DIR / filename))
    extracted = extract_digits(image)
    results = predict_batch(trained_model, [d for _, d in extracted])
    predicted_str = "".join(str(label) for label, _ in results)
    assert predicted_str == expected_text
