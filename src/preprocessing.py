"""
Module tiền xử lý ảnh và tách chữ số viết tay (Thành viên 1 phụ trách).

Quy ước đầu vào / đầu ra chuẩn để ghép với module model.py:
- Ảnh đầu vào: numpy.ndarray (BGR hoặc Grayscale, uint8).
- Ảnh chữ số sau chuẩn hóa: numpy.ndarray shape (28, 28), dtype float32,
  giá trị chuẩn hóa trong [0.0, 1.0], nền đen (0.0) - chữ trắng (1.0) giống MNIST.
"""

from typing import Any, Dict, List, Optional, Tuple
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


def _make_blank_steps(
    gray: np.ndarray,
    blurred: np.ndarray,
    blur_ksize: int,
    bg_is_light: bool,
    illumination_normalized: bool,
    illum_corrected: np.ndarray,
    otsu_threshold: float,
) -> Dict[str, Any]:
    """Tạo dict bước tiền xử lý chuẩn khi ảnh trống hoặc không đủ độ tách biệt."""
    zeros = np.zeros_like(gray, dtype=np.uint8)
    return {
        "gray": gray,
        "blurred": blurred,
        "blur_ksize": blur_ksize,
        "bg_is_light": bg_is_light,
        "illumination_normalized": illumination_normalized,
        "illum_corrected": illum_corrected,
        "otsu_threshold": float(otsu_threshold),
        "otsu_binary": zeros,
        "inverted_binary": zeros.copy(),
        "was_inverted": False,
        "final_binary": zeros.copy(),
        "strokes_thickened": False,
    }


def preprocess_image_with_steps(image: np.ndarray) -> Dict[str, Any]:
    """Thực thi pipeline tiền xử lý và trả về ảnh cùng thông số của từng bước trung gian."""
    gray = _to_grayscale(image)
    if int(gray.max()) - int(gray.min()) < 10:
        return _make_blank_steps(gray, gray.copy(), 0, False, False, gray.copy(), 0.0)

    min_dim = min(gray.shape[:2])
    if min_dim < 60:
        blur_ksize = 3
    elif min_dim < 900:
        blur_ksize = 5
    else:
        blur_ksize = 7

    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    bg_is_light = _is_light_background(blurred)
    target = blurred.copy()
    normalized_illum = False
    if _has_uneven_illumination(blurred, bg_is_light):
        target = _normalize_illumination(blurred, bg_is_light)
        normalized_illum = True
        if int(target.max()) - int(target.min()) < 15:
            return _make_blank_steps(
                gray, blurred, blur_ksize, bg_is_light, True, target, 0.0
            )

    otsu_thresh, otsu_binary = cv2.threshold(
        target, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Kiểm tra độ tách biệt giữa hai lớp sau Otsu để tránh nhiễu trên ảnh nền trống có bóng đổ
    fg_mask = otsu_binary == 255
    bg_mask = otsu_binary == 0
    if np.any(fg_mask) and np.any(bg_mask):
        class_sep = abs(float(np.mean(target[fg_mask])) - float(np.mean(target[bg_mask])))
        min_sep = 30.0 if normalized_illum else 12.0
        if class_sep < min_sep:
            return _make_blank_steps(
                gray,
                blurred,
                blur_ksize,
                bg_is_light,
                normalized_illum,
                target,
                float(otsu_thresh),
            )

    inverted_binary = _ensure_dark_background(otsu_binary)
    denoised = _remove_tiny_specks(inverted_binary)
    final_binary = _thicken_thin_strokes(denoised)
    return {
        "gray": gray,
        "blurred": blurred,
        "blur_ksize": blur_ksize,
        "bg_is_light": bg_is_light,
        "illumination_normalized": normalized_illum,
        "illum_corrected": target,
        "otsu_threshold": float(otsu_thresh),
        "otsu_binary": otsu_binary,
        "inverted_binary": inverted_binary,
        "was_inverted": not np.array_equal(inverted_binary, otsu_binary),
        "final_binary": final_binary,
        "strokes_thickened": not np.array_equal(final_binary, denoised),
    }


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
    return preprocess_image_with_steps(image)["final_binary"]


def _center_by_mass(canvas: np.ndarray) -> np.ndarray:
    """Căn chỉnh trọng tâm (center of mass) chữ số về đúng tâm ảnh theo chuẩn MNIST."""
    target_size = canvas.shape[0]
    moments = cv2.moments(canvas)
    if moments["m00"] <= 1e-6:
        return canvas

    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    center = (target_size - 1) / 2.0
    shift_x = center - cx
    shift_y = center - cy

    nz_y, nz_x = np.where(canvas > 1e-3)
    if nz_x.size == 0:
        return canvas

    border = 1 if target_size >= 8 else 0
    min_sx = border - float(nz_x.min())
    max_sx = (target_size - 1 - border) - float(nz_x.max())
    min_sy = border - float(nz_y.min())
    max_sy = (target_size - 1 - border) - float(nz_y.max())

    shift_x = float(np.clip(shift_x, min_sx, max_sx)) if min_sx <= max_sx else 0.0
    shift_y = float(np.clip(shift_y, min_sy, max_sy)) if min_sy <= max_sy else 0.0

    if abs(shift_x) <= 1e-2 and abs(shift_y) <= 1e-2:
        return canvas

    transform = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)
    shifted = cv2.warpAffine(
        canvas,
        transform,
        (target_size, target_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )
    max_val = float(shifted.max())
    if max_val > 0.0:
        shifted = shifted / max_val
    return np.clip(shifted, 0.0, 1.0).astype(np.float32)


def format_digit_roi(roi: np.ndarray, target_size: int = 28) -> np.ndarray:
    """Chuẩn hóa 1 vùng ảnh chữ số (ROI) về kích thước target_size x target_size chuẩn MNIST.

    Pipeline chuẩn hóa:
    - Cắt sát vùng pixel chữ số (tight crop) để loại bỏ lề đen thừa nếu có.
    - Giữ nguyên tỷ lệ khung hình (aspect ratio), thêm viền đen (padding) thành hình vuông.
    - Resize về kích thước nội vùng 20x20 (tỷ lệ 20/28 theo target_size) bằng nội suy phù hợp.
    - Đặt vào tâm khung 28x28 và căn chỉnh trọng tâm (center of mass) giống chuẩn MNIST.
    - Chuẩn hóa pixel về [0.0, 1.0], dtype float32.

    Args:
        roi: Ảnh nhị phân 2D (nền đen, chữ trắng) của 1 chữ số.
        target_size: Kích thước đầu ra mặc định 28.

    Returns:
        Mảng float32 shape (target_size, target_size), giá trị trong [0.0, 1.0].
    """
    if target_size < 4:
        raise ValueError(f"target_size phải >= 4, nhận được {target_size}")

    gray_roi = _to_grayscale(roi)
    nz_y, nz_x = np.where(gray_roi > 0)
    if nz_y.size == 0:
        return np.zeros((target_size, target_size), dtype=np.float32)

    cropped = gray_roi[
        int(nz_y.min()) : int(nz_y.max()) + 1,
        int(nz_x.min()) : int(nz_x.max()) + 1,
    ]
    h, w = cropped.shape
    side = max(h, w)

    pad_top = (side - h) // 2
    pad_bottom = side - h - pad_top
    pad_left = (side - w) // 2
    pad_right = side - w - pad_left

    squared = cv2.copyMakeBorder(
        cropped,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=0,
    )

    inner_size = max(1, int(round(target_size * 20 / 28)))
    interp = cv2.INTER_AREA if side > inner_size else cv2.INTER_LINEAR
    resized = cv2.resize(squared, (inner_size, inner_size), interpolation=interp)

    resized_f = resized.astype(np.float32)
    max_val = float(resized_f.max())
    if max_val > 0.0:
        resized_f = resized_f / max_val

    canvas = np.zeros((target_size, target_size), dtype=np.float32)
    offset = (target_size - inner_size) // 2
    canvas[offset : offset + inner_size, offset : offset + inner_size] = resized_f

    return _center_by_mass(canvas)


def _extract_contour_roi(
    binary: np.ndarray,
    box: Tuple[int, int, int, int],
    contours: List[np.ndarray],
) -> np.ndarray:
    """Cắt vùng ROI chỉ chứa các nét thuộc đúng contour của chữ số, tránh lẫn nét chữ bên cạnh."""
    x, y, w, h = box
    crop = binary[y : y + h, x : x + w]
    mask = np.zeros((h, w), dtype=np.uint8)
    offset = np.array([[[x, y]]], dtype=np.int32)
    local_contours = [cnt.astype(np.int32) - offset for cnt in contours]
    cv2.drawContours(mask, local_contours, -1, 255, thickness=cv2.FILLED)
    return cv2.bitwise_and(crop, mask)


def _merge_broken_digit_fragments(candidates: List[dict]) -> List[dict]:
    """Gộp các mảnh nét bị đứt theo chiều dọc của cùng 1 chữ số (ví dụ nét ngang trên của số 5)."""
    if len(candidates) <= 1:
        return candidates

    merged = [
        {
            "box": c["box"],
            "contours": list(c["contours"]),
            "fg_pixels": c["fg_pixels"],
        }
        for c in candidates
    ]

    max_h_ref = max(c["box"][3] for c in merged)
    changed = True
    while changed:
        changed = False
        n = len(merged)
        for i in range(n):
            xa, ya, wa, ha = merged[i]["box"]
            for j in range(i + 1, n):
                xb, yb, wb, hb = merged[j]["box"]

                overlap_x = min(xa + wa, xb + wb) - max(xa, xb)
                if overlap_x <= 0:
                    continue
                if overlap_x / float(min(wa, wb)) < 0.55:
                    continue

                gap_y = max(0, max(ya, yb) - min(ya + ha, yb + hb))
                if gap_y > 0.35 * max(ha, hb):
                    continue

                ux = min(xa, xb)
                uy = min(ya, yb)
                uw = max(xa + wa, xb + wb) - ux
                uh = max(ya + ha, yb + hb) - uy

                fits_ref_height = uh <= 1.45 * max_h_ref
                is_single_digit_split = (
                    gap_y <= 0.15 * min(ha, hb)
                    and (uh / float(max(uw, 1))) <= 2.3
                )
                if not (fits_ref_height or is_single_digit_split):
                    continue

                merged[i] = {
                    "box": (ux, uy, uw, uh),
                    "contours": merged[i]["contours"] + merged[j]["contours"],
                    "fg_pixels": merged[i]["fg_pixels"] + merged[j]["fg_pixels"],
                }
                merged.pop(j)
                changed = True
                break
            if changed:
                break

    return merged


def _count_vertical_runs(col_mask: np.ndarray) -> int:
    """Đếm số đoạn trắng liên tục theo chiều dọc tại một cột pixel."""
    padded = np.concatenate(([False], col_mask, [False]))
    return int(np.count_nonzero(~padded[:-1] & padded[1:]))


def _tight_crop_subroi(
    sub_roi: np.ndarray,
    parent_x: int,
    parent_y: int,
    x_offset: int,
) -> Optional[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    """Cắt sát vùng có nét chữ sau khi tách và quy đổi tọa độ box về ảnh gốc."""
    nz_y, nz_x = np.where(sub_roi > 0)
    if nz_y.size == 0:
        return None
    y0, y1 = int(nz_y.min()), int(nz_y.max()) + 1
    x0, x1 = int(nz_x.min()), int(nz_x.max()) + 1
    cropped = sub_roi[y0:y1, x0:x1]
    return (parent_x + x_offset + x0, parent_y + y0, x1 - x0, y1 - y0), cropped


def _try_split_touching_roi(
    roi_clean: np.ndarray,
    box: Tuple[int, int, int, int],
    min_w: int,
    min_h: int,
    min_fg_pixels: int,
    depth: int = 0,
) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    """Tách hai chữ số dính nhẹ theo chiều ngang bằng hình chiếu dọc (Vertical Projection)."""
    x, y, w, h = box
    if depth >= 2 or w < max(28, 2 * min_w) or h < 16 or (w / float(h)) < 1.25:
        return [(box, roi_clean)]

    col_counts = np.count_nonzero(roi_clean > 0, axis=0)
    start_x = int(round(0.28 * w))
    end_x = int(round(0.72 * w))
    if end_x <= start_x:
        return [(box, roi_clean)]

    search_slice = col_counts[start_x : end_x + 1]
    split_x = start_x + int(np.argmin(search_slice))
    valley = int(col_counts[split_x])

    left_peak = int(col_counts[:split_x].max()) if split_x > 0 else 0
    right_peak = int(col_counts[split_x + 1 :].max()) if split_x + 1 < w else 0
    min_peak = min(left_peak, right_peak)

    if min_peak < max(8, int(0.35 * h)):
        return [(box, roi_clean)]
    if valley > max(3, int(0.25 * min_peak)):
        return [(box, roi_clean)]
    if _count_vertical_runs(roi_clean[:, split_x] > 0) >= 2:
        return [(box, roi_clean)]

    left_cropped = _tight_crop_subroi(roi_clean[:, :split_x], x, y, 0)
    right_cropped = _tight_crop_subroi(roi_clean[:, split_x + 1 :], x, y, split_x + 1)
    if left_cropped is None or right_cropped is None:
        return [(box, roi_clean)]

    (lx, ly, lw, lh), left_part = left_cropped
    (rx, ry, rw, rh), right_part = right_cropped
    min_split_h = max(min_h, int(0.5 * h))

    if (
        lw < min_w
        or rw < min_w
        or lh < min_split_h
        or rh < min_split_h
        or int(cv2.countNonZero(left_part)) < min_fg_pixels
        or int(cv2.countNonZero(right_part)) < min_fg_pixels
    ):
        return [(box, roi_clean)]

    result: List[Tuple[Tuple[int, int, int, int], np.ndarray]] = []
    result.extend(
        _try_split_touching_roi(
            left_part, (lx, ly, lw, lh), min_w, min_h, min_fg_pixels, depth + 1
        )
    )
    result.extend(
        _try_split_touching_roi(
            right_part, (rx, ry, rw, rh), min_w, min_h, min_fg_pixels, depth + 1
        )
    )
    return result


def _sort_items_reading_order(
    items: List[Tuple[Tuple[int, int, int, int], np.ndarray]],
) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    """Sắp xếp danh sách chữ số theo thứ tự đọc: từng hàng từ trên xuống, trái sang phải."""
    if len(items) <= 1:
        return items

    median_h = float(np.median([box[3] for box, _ in items]))
    row_threshold = 0.55 * max(median_h, 1.0)
    tentative = sorted(items, key=lambda it: (it[0][1] + it[0][3] / 2.0, it[0][0]))

    rows: List[Tuple[float, List[Tuple[Tuple[int, int, int, int], np.ndarray]]]] = []
    for item in tentative:
        cy = item[0][1] + item[0][3] / 2.0
        matched = False
        for r_idx, (avg_cy, row_items) in enumerate(rows):
            if abs(cy - avg_cy) <= row_threshold:
                row_items.append(item)
                new_avg = sum(it[0][1] + it[0][3] / 2.0 for it in row_items) / len(row_items)
                rows[r_idx] = (new_avg, row_items)
                matched = True
                break
        if not matched:
            rows.append((cy, [item]))

    rows.sort(key=lambda r: r[0])
    ordered: List[Tuple[Tuple[int, int, int, int], np.ndarray]] = []
    for _, row_items in rows:
        row_items.sort(key=lambda it: (it[0][0], it[0][1]))
        ordered.extend(row_items)
    return ordered


def extract_digits(image: np.ndarray) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    """Tìm và tách toàn bộ chữ số trong 1 ảnh (hỗ trợ 1 dòng, nhiều dòng và nét dính nhẹ).

    Pipeline tách chữ số:
    1. Gọi preprocess_image(image) để nhị phân hóa về nền đen, chữ trắng.
    2. Dùng cv2.findContours(..., cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) tìm contour ngoài.
    3. Loại bỏ các đường kẻ/khung viền toàn ảnh và nhiễu diện tích quá nhỏ.
    4. Gộp các mảnh nét bị đứt của cùng 1 chữ số (nếu có) và lọc bỏ nhiễu kích thước nhỏ
       (w < 5 hoặc h < 10, hoặc các chấm bụi quá nhỏ so với chiều cao chữ số chủ đạo).
    5. Cắt ROI sạch theo mask contour và thử tách hai chữ số dính nhẹ bằng Vertical Projection.
    6. Sắp xếp các chữ số theo thứ tự đọc: trên xuống dưới theo hàng, trái sang phải trong từng hàng.
    7. Chuẩn hóa từng ROI về (28, 28) float32 chuẩn MNIST.

    Args:
        image: Ảnh gốc BGR/BGRA/Grayscale.

    Returns:
        Danh sách các phần tử ((x, y, w, h), digit_28x28), sắp xếp theo thứ tự đọc.
    """
    binary = preprocess_image(image)
    img_h, img_w = binary.shape
    is_tiny_image = min(img_h, img_w) <= 32

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    min_w = 3 if is_tiny_image else 5
    min_h = 10
    min_fg_pixels = 8 if is_tiny_image else 15

    raw_candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        # Loại khung viền bao quanh gần như toàn bộ ảnh hoặc đường kẻ ngang/dọc sát mép
        if not is_tiny_image:
            if w > 0.95 * img_w and h > 0.95 * img_h:
                continue
            if (w > 0.85 * img_w and h < 0.06 * img_h) or (
                h > 0.85 * img_h and w < 0.06 * img_w
            ):
                continue

        # Giữ tạm mảnh ngang đủ rộng để có thể gộp vào chữ bị đứt nét (vd: nét trên của số 5)
        is_potential_bar = (not is_tiny_image) and w >= 12 and h >= 4
        if not is_potential_bar and (w < min_w or h < min_h):
            continue

        box = (int(x), int(y), int(w), int(h))
        roi_clean = _extract_contour_roi(binary, box, [cnt])
        fg_pixels = int(cv2.countNonZero(roi_clean))
        contour_area = float(cv2.contourArea(cnt))

        if fg_pixels < min_fg_pixels and contour_area < min_fg_pixels:
            continue

        raw_candidates.append(
            {
                "box": box,
                "contours": [cnt],
                "fg_pixels": fg_pixels,
            }
        )

    if not raw_candidates:
        return []

    candidates = _merge_broken_digit_fragments(raw_candidates)

    # Áp dụng lại lọc kích thước tối thiểu sau bước gộp mảnh nét đứt
    candidates = [
        c
        for c in candidates
        if c["box"][2] >= min_w and c["box"][3] >= min_h
    ]
    if not candidates:
        return []

    # Lọc các chấm nhiễu / dấu chấm nhỏ bất thường so với chiều cao chữ số chính trong ảnh
    if len(candidates) > 1:
        heights = [c["box"][3] for c in candidates]
        ref_h = float(np.percentile(heights, 75))
        max_box_area = max(c["box"][2] * c["box"][3] for c in candidates)
        filtered = [
            c
            for c in candidates
            if not (
                c["box"][3] < 0.28 * ref_h
                and (c["box"][2] * c["box"][3]) < 0.08 * max_box_area
            )
        ]
        if filtered:
            candidates = filtered

    # Cắt ROI sạch và thử tách chữ số dính nhẹ theo chiều ngang trước khi sắp thứ tự đọc
    expanded_items: List[Tuple[Tuple[int, int, int, int], np.ndarray]] = []
    for item in candidates:
        box = item["box"]
        roi_clean = _extract_contour_roi(binary, box, item["contours"])
        expanded_items.extend(
            _try_split_touching_roi(roi_clean, box, min_w, min_h, min_fg_pixels)
        )

    ordered_items = _sort_items_reading_order(expanded_items)

    results: List[Tuple[Tuple[int, int, int, int], np.ndarray]] = []
    for box, roi_part in ordered_items:
        digit_28x28 = format_digit_roi(roi_part, target_size=28)
        results.append((box, digit_28x28))

    return results
