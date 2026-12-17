"""Unit tests toàn diện cho module tiền xử lý ảnh và tách chữ số (Thành viên 1 phụ trách)."""

import sys
from pathlib import Path
import cv2
import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.preprocessing import (
    extract_digits,
    format_digit_roi,
    preprocess_image,
    preprocess_image_with_steps,
)

SAMPLES_DIR = ROOT_DIR / "samples"

EXPECTED_SAMPLES = [
    ("single_3_white_paper.png", 1),
    ("single_7_dark_bg.png", 1),
    ("single_8_shadow.png", 1),
    ("single_0_thin_pen.png", 1),
    ("multi_2026.png", 4),
    ("multi_42_shadow.png", 2),
    ("multi_159_blue_ink.png", 3),
    ("multi_8037_dark_board.png", 4),
    ("multi_0123456789.png", 10),
]


def _assert_mnist_digit_contract(digit: np.ndarray, expected_size: int = 28) -> None:
    """Kiểm tra chuẩn giao tiếp bắt buộc giữa TV1 và TV2 cho ảnh chữ số 28x28."""
    assert isinstance(digit, np.ndarray)
    assert digit.shape == (expected_size, expected_size)
    assert digit.dtype == np.float32
    assert float(digit.min()) >= 0.0
    assert float(digit.max()) <= 1.0
    assert float(digit.max()) >= 0.8, "Nét chữ phải có cường độ trắng rõ ràng (~1.0)"

    # Viền ngoài cùng phải chủ yếu là nền đen (0.0)
    border = np.concatenate([digit[0, :], digit[-1, :], digit[:, 0], digit[:, -1]])
    assert float(np.mean(border)) < 0.08, "Nền viền phải là màu đen (0.0)"


# ---------------------------------------------------------------------------
# 1. Kiểm thử preprocess_image()
# ---------------------------------------------------------------------------


def test_preprocess_white_paper_inverts_to_dark_background():
    """Ảnh giấy trắng mực đen phải tự đảo bit thành nền đen (0), chữ trắng (255)."""
    img = np.full((200, 200, 3), 245, dtype=np.uint8)
    cv2.putText(img, "5", (55, 155), cv2.FONT_HERSHEY_SIMPLEX, 4.5, (20, 20, 20), 10)

    binary = preprocess_image(img)

    assert binary.ndim == 2
    assert binary.shape == (200, 200)
    assert binary.dtype == np.uint8
    assert set(np.unique(binary).tolist()) <= {0, 255}
    assert cv2.countNonZero(binary) > 0
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    assert float(np.mean(border == 0)) > 0.95


def test_preprocess_dark_background_preserves_polarity():
    """Ảnh nền tối chữ sáng phải giữ nguyên nền đen (0), chữ trắng (255)."""
    img = np.full((200, 200, 3), 18, dtype=np.uint8)
    cv2.putText(img, "7", (55, 155), cv2.FONT_HERSHEY_SIMPLEX, 4.5, (235, 235, 235), 10)

    binary = preprocess_image(img)

    assert binary.ndim == 2
    assert binary.dtype == np.uint8
    assert set(np.unique(binary).tolist()) <= {0, 255}
    assert cv2.countNonZero(binary) > 0
    border = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    assert float(np.mean(border == 0)) > 0.95


def test_preprocess_accepts_grayscale_and_transparent_bgra():
    """Hỗ trợ đầu vào Grayscale 2D, (H, W, 1) và PNG BGRA trong suốt."""
    gray = np.full((180, 180), 240, dtype=np.uint8)
    cv2.putText(gray, "3", (45, 140), cv2.FONT_HERSHEY_SIMPLEX, 4.0, 20, 9)

    out_2d = preprocess_image(gray)
    out_3d_1ch = preprocess_image(gray[:, :, None])
    assert out_2d.shape == (180, 180) and cv2.countNonZero(out_2d) > 0
    assert np.array_equal(out_2d, out_3d_1ch)

    # PNG trong suốt: nét mực đen (0,0,0,255) trên nền alpha=0
    bgra = np.zeros((180, 180, 4), dtype=np.uint8)
    cv2.putText(bgra, "4", (45, 140), cv2.FONT_HERSHEY_SIMPLEX, 4.0, (0, 0, 0, 255), 9)
    out_bgra = preprocess_image(bgra)
    assert out_bgra.shape == (180, 180)
    assert cv2.countNonZero(out_bgra) > 0


def test_preprocess_handles_uneven_shadow_lighting():
    """Ảnh giấy bị bóng đổ chéo nặng vẫn tách rõ cả 4 chữ số không dính mảng bóng."""
    yy, xx = np.mgrid[0:300, 0:460]
    shadow = np.clip(90 + 150 * (xx / 460.0 * 0.65 + yy / 300.0 * 0.35), 0, 255).astype(np.uint8)
    img = cv2.cvtColor(shadow, cv2.COLOR_GRAY2BGR)
    cv2.putText(img, "2026", (35, 195), cv2.FONT_HERSHEY_SIMPLEX, 3.8, (25, 25, 25), 9)

    binary = preprocess_image(img)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.boundingRect(c)[3] >= 30]
    assert len(valid) == 4


def test_preprocess_thickens_very_thin_strokes_only():
    """Nét bút mảnh (2px trên ảnh 300x300) được làm dày nhẹ; số 8 nét dày không bị bít lỗ."""
    thin_img = np.full((300, 300, 3), 250, dtype=np.uint8)
    cv2.ellipse(thin_img, (150, 150), (50, 90), 0, 0, 360, (25, 25, 25), 2)
    raw_fg = int(np.sum(thin_img[:, :, 0] < 128))
    thin_bin = preprocess_image(thin_img)
    assert cv2.countNonZero(thin_bin) > raw_fg * 1.4

    thick_img = np.full((200, 200, 3), 255, dtype=np.uint8)
    cv2.putText(thick_img, "8", (45, 160), cv2.FONT_HERSHEY_SIMPLEX, 5.0, (10, 10, 10), 16)
    thick_bin = preprocess_image(thick_img)
    _, hierarchy = cv2.findContours(thick_bin, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    holes = sum(1 for node in hierarchy[0] if node[3] != -1)
    assert holes == 2, "Hai lỗ bên trong chữ số 8 phải được giữ nguyên"


def test_preprocess_blank_and_invalid_inputs():
    """Ảnh trống (trắng/đen/bóng đổ không có chữ) trả về toàn 0; input lỗi raise ValueError."""
    assert cv2.countNonZero(preprocess_image(np.full((150, 150, 3), 255, dtype=np.uint8))) == 0
    assert cv2.countNonZero(preprocess_image(np.zeros((150, 150, 3), dtype=np.uint8))) == 0

    yy, xx = np.mgrid[0:200, 0:200]
    blank_shadow = np.clip(95 + 140 * (xx / 200.0), 0, 255).astype(np.uint8)
    assert cv2.countNonZero(preprocess_image(blank_shadow)) == 0

    with pytest.raises(ValueError):
        preprocess_image(None)
    with pytest.raises(ValueError):
        preprocess_image(np.array([], dtype=np.uint8))


# ---------------------------------------------------------------------------
# 2. Kiểm thử format_digit_roi()
# ---------------------------------------------------------------------------


def test_format_digit_roi_mnist_contract_and_aspect_ratio():
    """format_digit_roi giữ nguyên tỷ lệ khung hình, không kéo dẹt số mảnh (như số 1)."""
    skinny = np.zeros((100, 14), dtype=np.uint8)
    skinny[:, 4:10] = 255

    digit = format_digit_roi(skinny, target_size=28)
    _assert_mnist_digit_contract(digit, expected_size=28)

    ys, xs = np.where(digit > 0.2)
    h_out = int(ys.max() - ys.min() + 1)
    w_out = int(xs.max() - xs.min() + 1)
    assert h_out >= 16
    assert w_out <= 6, f"Chữ số 1 mảnh không được bị kéo giãn ngang (w={w_out})"


def test_format_digit_roi_centers_mass():
    """Trọng tâm của chữ số bất đối xứng (như số 7) được căn gần tâm (13.5, 13.5)."""
    seven = np.zeros((100, 80), dtype=np.uint8)
    cv2.line(seven, (10, 10), (70, 10), 255, 10)
    cv2.line(seven, (70, 10), (35, 90), 255, 10)

    digit = format_digit_roi(seven)
    _assert_mnist_digit_contract(digit)

    moments = cv2.moments(digit)
    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    assert abs(cx - 13.5) < 2.0
    assert abs(cy - 13.5) < 2.0


def test_format_digit_roi_custom_size_and_blank():
    """Hỗ trợ target_size tùy chỉnh, ROI trống trả về mảng 0, target_size < 4 raise ValueError."""
    roi = np.zeros((60, 60), dtype=np.uint8)
    cv2.circle(roi, (30, 30), 20, 255, 5)
    out_32 = format_digit_roi(roi, target_size=32)
    _assert_mnist_digit_contract(out_32, expected_size=32)

    blank = format_digit_roi(np.zeros((40, 40), dtype=np.uint8))
    assert blank.shape == (28, 28)
    assert blank.dtype == np.float32
    assert float(blank.max()) == 0.0

    with pytest.raises(ValueError):
        format_digit_roi(roi, target_size=2)


# ---------------------------------------------------------------------------
# 3. Kiểm thử extract_digits() trên tình huống tổng hợp
# ---------------------------------------------------------------------------


def test_extract_digits_filters_noise_and_sorts_left_to_right():
    """Lọc sạch nhiễu nhỏ (w < 5, h < 10, chấm bụi) và sắp xếp box từ trái sang phải."""
    img = np.full((240, 560, 3), 248, dtype=np.uint8)
    cv2.putText(img, "905", (60, 175), cv2.FONT_HERSHEY_SIMPLEX, 4.2, (20, 20, 20), 9)

    # Thêm các chấm nhiễu ở các góc
    cv2.rectangle(img, (10, 15), (13, 18), (0, 0, 0), -1)  # 4x4 -> w < 5, h < 10
    cv2.rectangle(img, (520, 200), (523, 215), (0, 0, 0), -1)  # 4x16 -> w < 5
    cv2.rectangle(img, (20, 210), (28, 222), (0, 0, 0), -1)  # 9x13 quá nhỏ so với chữ chính

    results = extract_digits(img)
    assert len(results) == 3

    x_coords = [box[0] for box, _ in results]
    assert x_coords == sorted(x_coords), "Bounding box phải được sắp xếp từ trái sang phải"

    for box, digit in results:
        assert len(box) == 4
        assert all(isinstance(v, int) for v in box)
        x, y, w, h = box
        assert w >= 5 and h >= 10
        assert x >= 0 and y >= 0
        _assert_mnist_digit_contract(digit)


def test_extract_digits_merges_broken_stroke_digit():
    """Chữ số viết tay bị đứt nét ngang phía trên (ví dụ số 5) được gộp lại thành 1 chữ số."""
    img = np.full((220, 220, 3), 255, dtype=np.uint8)
    cv2.line(img, (75, 45), (145, 45), (15, 15, 15), 8)
    cv2.line(img, (75, 62), (72, 110), (15, 15, 15), 8)
    cv2.ellipse(img, (105, 140), (35, 35), 0, -135, 135, (15, 15, 15), 8)

    results = extract_digits(img)
    assert len(results) == 1
    _, digit = results[0]
    _assert_mnist_digit_contract(digit)


def test_extract_digits_empty_image_returns_empty_list():
    """Ảnh trống không có chữ số trả về danh sách rỗng."""
    assert extract_digits(np.full((200, 200, 3), 255, dtype=np.uint8)) == []
    assert extract_digits(np.zeros((200, 200, 3), dtype=np.uint8)) == []


# ---------------------------------------------------------------------------
# 4. Kiểm thử trên toàn bộ bộ ảnh viết tay mẫu trong samples/
# ---------------------------------------------------------------------------


def test_samples_directory_contains_required_count():
    """Thư mục samples/ có từ 5 đến 10 ảnh viết tay thực tế (1 chữ số và nhiều chữ số)."""
    image_files = [
        p
        for p in SAMPLES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    ]
    assert 5 <= len(image_files) <= 10, f"Cần 5-10 ảnh mẫu, hiện có {len(image_files)}"


@pytest.mark.parametrize("filename, expected_count", EXPECTED_SAMPLES)
def test_extract_digits_on_sample_images(filename: str, expected_count: int):
    """Kiểm tra tách đúng số lượng chữ số, đúng thứ tự và chuẩn (28, 28) float32 trên ảnh mẫu."""
    img_path = SAMPLES_DIR / filename
    assert img_path.exists(), f"Không tìm thấy ảnh mẫu: {img_path}"

    image = cv2.imread(str(img_path))
    assert image is not None, f"Không đọc được ảnh mẫu: {img_path}"

    results = extract_digits(image)
    assert len(results) == expected_count, (
        f"{filename}: kỳ vọng tách được {expected_count} chữ số, nhận được {len(results)}"
    )

    img_h, img_w = image.shape[:2]
    prev_x = -1
    for box, digit in results:
        assert len(box) == 4
        assert all(isinstance(v, int) for v in box)
        x, y, w, h = box
        assert 0 <= x < img_w and 0 <= y < img_h
        assert w >= 5 and h >= 10
        assert x >= prev_x, f"{filename}: thứ tự box chưa tăng dần theo trục x"
        prev_x = x

        _assert_mnist_digit_contract(digit, expected_size=28)


def test_preprocess_image_with_steps_matches_preprocess_image():
    """Đảm bảo preprocess_image_with_steps trả đủ các bước và khớp với preprocess_image."""
    expected_keys = {
        "gray",
        "blurred",
        "blur_ksize",
        "bg_is_light",
        "illumination_normalized",
        "illum_corrected",
        "otsu_threshold",
        "otsu_binary",
        "inverted_binary",
        "was_inverted",
        "final_binary",
        "strokes_thickened",
    }

    shadow_img = cv2.imread(str(SAMPLES_DIR / "multi_42_shadow.png"))
    dark_img = cv2.imread(str(SAMPLES_DIR / "single_7_dark_bg.png"))
    blank_img = np.full((120, 120, 3), 255, dtype=np.uint8)

    shadow_steps = preprocess_image_with_steps(shadow_img)
    assert expected_keys.issubset(shadow_steps.keys())
    assert shadow_steps["illumination_normalized"] is True
    assert np.array_equal(shadow_steps["final_binary"], preprocess_image(shadow_img))

    dark_steps = preprocess_image_with_steps(dark_img)
    assert expected_keys.issubset(dark_steps.keys())
    assert np.array_equal(dark_steps["final_binary"], preprocess_image(dark_img))

    blank_steps = preprocess_image_with_steps(blank_img)
    assert expected_keys.issubset(blank_steps.keys())
    assert int(blank_steps["final_binary"].max()) == 0
    assert np.array_equal(blank_steps["final_binary"], preprocess_image(blank_img))


def test_extract_digits_multi_row_reading_order():
    """Sắp xếp chữ số nhiều dòng đúng thứ tự đọc: từng hàng từ trên xuống, trái sang phải."""
    img = np.full((320, 420, 3), 255, dtype=np.uint8)
    # Hàng 1: 1 2
    cv2.putText(img, "1", (80, 115), cv2.FONT_HERSHEY_SIMPLEX, 2.8, (15, 15, 15), 8)
    cv2.putText(img, "2", (240, 118), cv2.FONT_HERSHEY_SIMPLEX, 2.8, (15, 15, 15), 8)
    # Hàng 2: 3 4
    cv2.putText(img, "3", (80, 265), cv2.FONT_HERSHEY_SIMPLEX, 2.8, (15, 15, 15), 8)
    cv2.putText(img, "4", (240, 262), cv2.FONT_HERSHEY_SIMPLEX, 2.8, (15, 15, 15), 8)

    results = extract_digits(img)
    assert len(results) == 4
    b0, b1, b2, b3 = [box for box, _ in results]
    assert b0[1] < b2[1] and b1[1] < b3[1]
    assert b0[0] < b1[0] and b2[0] < b3[0]
    for _, digit in results:
        _assert_mnist_digit_contract(digit)


def test_extract_digits_splits_touching_digits():
    """Hai chữ số dính nét nhẹ theo chiều ngang được tách đôi bằng Vertical Projection."""
    img = np.full((220, 320, 3), 255, dtype=np.uint8)
    cv2.putText(img, "2", (70, 165), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (10, 10, 10), 8)
    cv2.putText(img, "6", (165, 165), cv2.FONT_HERSHEY_SIMPLEX, 3.2, (10, 10, 10), 8)
    # Nối dính nhẹ hai chữ số tại giữa vùng chân
    cv2.line(img, (118, 155), (180, 155), (10, 10, 10), 2)

    results = extract_digits(img)
    assert len(results) == 2
    assert results[0][0][0] < results[1][0][0]
    for _, digit in results:
        _assert_mnist_digit_contract(digit)
