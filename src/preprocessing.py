"""
Module tiền xử lý ảnh và tách chữ số viết tay (Thành viên 1 phụ trách).

Quy ước đầu vào / đầu ra chuẩn để ghép với module model.py:
- Ảnh đầu vào: numpy.ndarray (BGR hoặc Grayscale, uint8).
- Ảnh chữ số sau chuẩn hóa: numpy.ndarray shape (28, 28), dtype float32,
  giá trị chuẩn hóa trong [0.0, 1.0], nền đen (0.0) - chữ trắng (1.0) giống MNIST.
"""

from typing import List, Tuple
import cv2
import numpy as np


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Chuẩn hóa ảnh đầu vào (BGR/BGRA/Grayscale, uint8 hoặc float) sang ảnh xám uint8 2D."""
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Ảnh đầu vào không hợp lệ hoặc rỗng.")

    img = image
    if np.issubdtype(img.dtype, np.floating):
        max_val = float(np.nanmax(img))
        min_val = float(np.nanmin(img))
        if max_val <= 1.0 and min_val >= 0.0:
            img = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
        else:
            img = np.clip(np.round(img), 0, 255).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    if img.ndim == 2:
        return img.copy()

    if img.ndim == 3:
        channels = img.shape[2]
        if channels == 1:
            return img[:, :, 0].copy()
        if channels == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if channels == 4:
            alpha = img[:, :, 3]
            if int(alpha.min()) < 255:
                bgr = img[:, :, :3].astype(np.float32)
                alpha_f = (alpha.astype(np.float32) / 255.0)[..., None]
                opaque = alpha > 127
                if np.any(opaque):
                    fg_mean = float(np.mean(bgr[opaque]))
                    bg_val = 255.0 if fg_mean < 128.0 else 0.0
                else:
                    bg_val = 255.0
                composited = bgr * alpha_f + bg_val * (1.0 - alpha_f)
                return cv2.cvtColor(
                    np.clip(composited, 0, 255).astype(np.uint8),
                    cv2.COLOR_BGR2GRAY,
                )
            return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)

    raise ValueError(f"Định dạng kích thước ảnh không được hỗ trợ: {image.shape}")


def _get_border_pixels(image_2d: np.ndarray) -> np.ndarray:
    """Lấy tập pixel ở dải viền ngoài cùng của ảnh 2D để ước lượng màu nền."""
    h, w = image_2d.shape
    margin = max(1, min(10, min(h, w) // 50))
    top = image_2d[:margin, :].ravel()
    bottom = image_2d[h - margin :, :].ravel()
    left = image_2d[:, :margin].ravel()
    right = image_2d[:, w - margin :].ravel()
    return np.concatenate([top, bottom, left, right])


def _is_light_background(gray: np.ndarray) -> bool:
    """Xác định ảnh gốc có nền sáng hơn nét chữ hay không (hỗ trợ cả ảnh thiếu sáng)."""
    border_median = float(np.median(_get_border_pixels(gray)))
    p_low = float(np.percentile(gray, 0.2))
    p_high = float(np.percentile(gray, 99.8))

    dark_contrast = border_median - p_low
    bright_contrast = p_high - border_median
    if abs(dark_contrast - bright_contrast) > 5.0:
        return dark_contrast > bright_contrast
    return border_median >= 127.0


def _has_uneven_illumination(gray: np.ndarray, bg_is_light: bool) -> bool:
    """Kiểm tra xem ảnh có hiện tượng chiếu sáng không đều / bóng đổ hay không."""
    h, w = gray.shape
    if min(h, w) < 64:
        return False

    grid_rows, grid_cols = 4, 4
    percentile = 85 if bg_is_light else 15
    tile_bgs = []
    for r in range(grid_rows):
        y0 = (r * h) // grid_rows
        y1 = ((r + 1) * h) // grid_rows
        for c in range(grid_cols):
            x0 = (c * w) // grid_cols
            x1 = ((c + 1) * w) // grid_cols
            tile = gray[y0:y1, x0:x1]
            if tile.size > 0:
                tile_bgs.append(float(np.percentile(tile, percentile)))

    if len(tile_bgs) < 4:
        return False

    illum_range = max(tile_bgs) - min(tile_bgs)
    illum_std = float(np.std(tile_bgs))
    return illum_range >= 25.0 or illum_std >= 10.0


def _normalize_illumination(gray: np.ndarray, bg_is_light: bool) -> np.ndarray:
    """Ước lượng bề mặt ánh sáng nền bằng hình thái học và cân bằng bóng đổ."""
    h, w = gray.shape
    max_side = max(h, w)
    if max_side > 256:
        scale = 256.0 / max_side
        sw = max(32, int(round(w * scale)))
        sh = max(32, int(round(h * scale)))
        small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = gray
        sh, sw = h, w

    k = max(25, (min(sh, sw) // 4) | 1)
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    if bg_is_light:
        bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    else:
        bg_small = cv2.morphologyEx(small, cv2.MORPH_OPEN, kernel)

    smooth_k = max(9, (k // 2) | 1)
    bg_small = cv2.GaussianBlur(bg_small, (smooth_k, smooth_k), 0)
    bg_full = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)

    if bg_is_light:
        return cv2.divide(gray, np.maximum(bg_full, 1), scale=255)
    return cv2.subtract(gray, bg_full)


def _ensure_dark_background(binary: np.ndarray) -> np.ndarray:
    """Đảm bảo ảnh nhị phân luôn có nền đen (0) và chữ trắng (255)."""
    border_pixels = _get_border_pixels(binary)
    border_white_ratio = float(np.mean(border_pixels == 255))
    global_white_ratio = float(np.mean(binary == 255))

    if border_white_ratio > 0.55 or (
        0.45 <= border_white_ratio <= 0.55 and global_white_ratio > 0.5
    ):
        return cv2.bitwise_not(binary)
    return binary


def _remove_tiny_specks(binary: np.ndarray) -> np.ndarray:
    """Loại bỏ các chấm nhiễu cực nhỏ (1-3 px) trên ảnh lớn mà không làm đứt nét mảnh."""
    h, w = binary.shape
    if min(h, w) < 120:
        return binary

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num_labels <= 1:
        return binary

    cleaned = binary.copy()
    max_speck_area = 3 if min(h, w) < 400 else 6
    for label_idx in range(1, num_labels):
        if stats[label_idx, cv2.CC_STAT_AREA] <= max_speck_area:
            cleaned[labels == label_idx] = 0
    return cleaned


def _thicken_thin_strokes(binary: np.ndarray) -> np.ndarray:
    """Áp dụng dilation / morphology nhẹ khi phát hiện nét viết quá mảnh so với kích thước chữ."""
    if cv2.countNonZero(binary) == 0:
        return binary

    h, w = binary.shape
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    fg_dists = dist[binary > 0]
    if fg_dists.size == 0:
        return binary

    est_stroke_width = 2.0 * float(np.percentile(fg_dists, 75))

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_heights = []
    for cnt in contours:
        _, _, bw, bh = cv2.boundingRect(cnt)
        if bh >= 10 and bw >= 3:
            valid_heights.append(bh)

    ref_height = float(np.median(valid_heights)) if valid_heights else float(min(h, w) * 0.5)
    rel_thickness = est_stroke_width / max(ref_height, 1.0)

    is_too_thin = (min(h, w) >= 48 and est_stroke_width < 2.2) or rel_thickness < 0.055
    if not is_too_thin:
        return binary

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    refined = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    iterations = 2 if (rel_thickness < 0.035 and ref_height >= 120.0) else 1
    return cv2.dilate(refined, kernel, iterations=iterations)


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Chuyển ảnh BGR/BGRA/Grayscale sang ảnh nhị phân nền đen (0) chữ trắng (255).

    Pipeline xử lý:
    1. Chuyển đổi về ảnh xám uint8 2D (xử lý được cả ảnh kênh alpha trong suốt).
    2. Khử nhiễu bằng GaussianBlur với kích thước kernel thích nghi theo độ phân giải.
    3. Tự động phát hiện và cân bằng ánh sáng nếu ảnh chụp bị bóng đổ / sáng không đều.
    4. Nhị phân hóa tự động bằng ngưỡng Otsu.
    5. Tự động kiểm tra nền và đảo bit (cv2.bitwise_not) để luôn ra nền đen, chữ trắng.
    6. Loại nhiễu chấm siêu nhỏ và làm dày nét nhẹ (morphologyEx/dilate) nếu nét viết quá mảnh.

    Args:
        image: Ảnh gốc dạng numpy.ndarray (BGR, BGRA hoặc Grayscale).

    Returns:
        Ảnh nhị phân 2D shape (H, W), dtype uint8, giá trị chỉ thuộc {0, 255}.
    """
    gray = _to_grayscale(image)
    if int(gray.max()) - int(gray.min()) < 10:
        return np.zeros_like(gray, dtype=np.uint8)

    min_dim = min(gray.shape[:2])
    if min_dim < 60:
        blur_ksize = 3
    elif min_dim < 900:
        blur_ksize = 5
    else:
        blur_ksize = 7

    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    bg_is_light = _is_light_background(blurred)
    target = blurred
    normalized_illum = False
    if _has_uneven_illumination(blurred, bg_is_light):
        target = _normalize_illumination(blurred, bg_is_light)
        normalized_illum = True
        if int(target.max()) - int(target.min()) < 15:
            return np.zeros_like(gray, dtype=np.uint8)

    _, binary = cv2.threshold(target, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Kiểm tra độ tách biệt giữa hai lớp sau Otsu để tránh nhiễu trên ảnh nền trống có bóng đổ
    fg_mask = binary == 255
    bg_mask = binary == 0
    if np.any(fg_mask) and np.any(bg_mask):
        class_sep = abs(float(np.mean(target[fg_mask])) - float(np.mean(target[bg_mask])))
        min_sep = 30.0 if normalized_illum else 12.0
        if class_sep < min_sep:
            return np.zeros_like(gray, dtype=np.uint8)

    binary = _ensure_dark_background(binary)
    binary = _remove_tiny_specks(binary)
    binary = _thicken_thin_strokes(binary)
    return binary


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
