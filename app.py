"""
Ứng dụng Demo nhận diện chữ số viết tay (Thành viên 2 phụ trách).

Chạy thử:
    streamlit run app.py
"""

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

from src.model import DEFAULT_MODEL_PATH, load_trained_model, predict_batch
from src.preprocessing import extract_digits

ROOT_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = ROOT_DIR / "samples"
RESULTS_DIR = ROOT_DIR / "results"
MODEL_PATH = ROOT_DIR / DEFAULT_MODEL_PATH


@st.cache_resource(show_spinner="Đang tải mô hình CNN...")
def get_model(model_path: str):
    """Tải và cache mô hình CNN để không phải nạp lại mỗi lần tương tác."""
    return load_trained_model(model_path)


def list_sample_images() -> List[Path]:
    """Liệt kê danh sách ảnh mẫu trong thư mục samples/."""
    if not SAMPLES_DIR.is_dir():
        return []
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    return sorted(
        p for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in exts
    )


def decode_uploaded_image(uploaded_file) -> Optional[np.ndarray]:
    """Đọc ảnh người dùng upload thành mảng numpy (BGR hoặc BGRA, uint8)."""
    file_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)
    return image


def load_sample_image(path: Path) -> Optional[np.ndarray]:
    """Đọc ảnh mẫu từ đường dẫn (hỗ trợ đường dẫn có ký tự Unicode)."""
    file_bytes = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_UNCHANGED)


def to_display_bgr(image: np.ndarray) -> np.ndarray:
    """Chuyển ảnh (Grayscale/BGR/BGRA) sang BGR 3 kênh để vẽ bounding box và hiển thị."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        alpha = image[:, :, 3:4].astype(np.float32) / 255.0
        bgr = image[:, :, :3].astype(np.float32)
        white_bg = np.full_like(bgr, 255.0)
        composited = bgr * alpha + white_bg * (1.0 - alpha)
        return np.clip(composited, 0, 255).astype(np.uint8)
    return image.copy()


def draw_predictions(
    image: np.ndarray,
    boxes: List[Tuple[int, int, int, int]],
    predictions: List[Tuple[int, float]],
) -> np.ndarray:
    """Vẽ bounding box, nhãn số và % độ tin cậy lên bản sao ảnh gốc (trả về RGB)."""
    canvas = to_display_bgr(image)
    h_img, w_img = canvas.shape[:2]

    # Tự động điều chỉnh độ dày nét & cỡ chữ theo kích thước ảnh
    scale_base = max(h_img, w_img)
    thickness = max(2, int(round(scale_base / 280)))
    font_scale = max(0.55, min(1.3, scale_base / 700.0))
    font = cv2.FONT_HERSHEY_SIMPLEX

    for (x, y, w, h), (label, conf) in zip(boxes, predictions):
        # Màu xanh lá nếu tự tin >= 80%, màu cam nếu thấp hơn
        color = (34, 197, 94) if conf >= 0.8 else (0, 165, 255)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, thickness)

        text = f"{label} ({conf * 100:.1f}%)"
        (text_w, text_h), baseline = cv2.getTextSize(
            text, font, font_scale, max(1, thickness - 1)
        )
        pad = 4
        text_x = max(0, min(x, w_img - text_w - 2 * pad))
        text_y = y - pad - baseline
        if text_y - text_h - pad < 0:
            text_y = min(h_img - baseline - pad, y + h + text_h + pad)

        cv2.rectangle(
            canvas,
            (text_x, text_y - text_h - pad),
            (text_x + text_w + 2 * pad, text_y + baseline + pad),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            canvas,
            text,
            (text_x + pad, text_y),
            font,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


def upscale_digit_for_display(digit_28x28: np.ndarray, size: int = 112) -> np.ndarray:
    """Phóng to ảnh 28x28 bằng nội suy NEAREST để giữ sắc nét từng pixel chuẩn MNIST."""
    img_u8 = np.clip(np.round(digit_28x28 * 255.0), 0, 255).astype(np.uint8)
    return cv2.resize(img_u8, (size, size), interpolation=cv2.INTER_NEAREST)


def main() -> None:
    st.set_page_config(
        page_title="Nhận diện chữ số viết tay",
        page_icon="🔢",
        layout="wide",
    )

    st.title("🔢 Nhận diện chữ số viết tay (OpenCV + CNN)")
    st.caption(
        "Hệ thống tự động tiền xử lý ảnh, tách từng chữ số chuẩn 28×28 (MNIST) "
        "và dự đoán chuỗi số bằng mạng CNN."
    )

    # Kiểm tra & tải mô hình
    if not MODEL_PATH.is_file():
        st.error(
            f"Không tìm thấy mô hình tại `{DEFAULT_MODEL_PATH}`. "
            "Vui lòng chạy lệnh `python -m src.model` để huấn luyện trước."
        )
        st.stop()

    try:
        model = get_model(str(MODEL_PATH))
    except Exception as exc:
        st.error(f"Lỗi khi tải mô hình: {exc}")
        st.stop()

    # Thanh bên chọn nguồn ảnh
    with st.sidebar:
        st.header("Nguồn ảnh đầu vào")
        source_mode = st.radio(
            "Chọn cách nhập ảnh:",
            options=["Chọn ảnh mẫu (samples/)", "Tải ảnh từ máy (.jpg, .png)"],
        )

        image: Optional[np.ndarray] = None
        image_label = ""

        if source_mode == "Chọn ảnh mẫu (samples/)":
            samples = list_sample_images()
            if not samples:
                st.warning("Chưa có ảnh mẫu nào trong thư mục `samples/`.")
            else:
                sample_names = [p.name for p in samples]
                default_idx = (
                    sample_names.index("multi_2026.png")
                    if "multi_2026.png" in sample_names
                    else 0
                )
                chosen_name = st.selectbox(
                    "Chọn ảnh mẫu:", options=sample_names, index=default_idx
                )
                chosen_path = SAMPLES_DIR / chosen_name
                image = load_sample_image(chosen_path)
                image_label = chosen_name
        else:
            uploaded = st.file_uploader(
                "Tải ảnh chữ số viết tay:",
                type=["png", "jpg", "jpeg", "bmp"],
            )
            if uploaded is not None:
                image = decode_uploaded_image(uploaded)
                image_label = uploaded.name

        st.divider()
        st.markdown(
            "**Mẹo chụp ảnh cho kết quả tốt nhất:**\n"
            "- Viết chữ số rõ nét, có khoảng cách giữa các số.\n"
            "- Hỗ trợ cả giấy trắng mực đen, mực xanh và bảng tối chữ sáng."
        )

    tab_demo, tab_eval = st.tabs(["Nhận diện chữ số", "Đánh giá mô hình CNN"])

    with tab_demo:
        if image is None:
            st.info("Hãy chọn một ảnh mẫu hoặc tải ảnh chữ số viết tay ở thanh bên trái.")
        else:
            extracted = extract_digits(image)
            original_rgb = cv2.cvtColor(to_display_bgr(image), cv2.COLOR_BGR2RGB)

            if not extracted:
                st.warning(
                    "Không phát hiện được chữ số nào trong ảnh. "
                    "Vui lòng thử ảnh khác rõ nét hoặc có độ tương phản cao hơn."
                )
                st.image(original_rgb, caption=f"Ảnh gốc: {image_label}", width="stretch")
            else:
                boxes = [box for box, _ in extracted]
                digits_28x28 = [digit for _, digit in extracted]
                predictions = predict_batch(model, digits_28x28)

                predicted_sequence = "".join(str(label) for label, _ in predictions)
                avg_conf = float(np.mean([conf for _, conf in predictions])) * 100.0
                annotated_rgb = draw_predictions(image, boxes, predictions)

                # Kết quả nổi bật
                m1, m2, m3 = st.columns([2, 1, 1])
                with m1:
                    st.metric("Chuỗi số nhận diện được", predicted_sequence)
                with m2:
                    st.metric("Số lượng chữ số", len(predictions))
                with m3:
                    st.metric("Độ tin cậy trung bình", f"{avg_conf:.2f}%")

                st.divider()

                # So sánh ảnh gốc và ảnh có bounding box
                col_orig, col_res = st.columns(2)
                with col_orig:
                    st.subheader("Ảnh đầu vào")
                    st.image(
                        original_rgb,
                        caption=f"Nguồn: {image_label}",
                        width="stretch",
                    )
                with col_res:
                    st.subheader("Kết quả nhận diện")
                    st.image(
                        annotated_rgb,
                        caption=f"Chuỗi dự đoán: {predicted_sequence}",
                        width="stretch",
                    )

                st.divider()

                # Hiển thị lưới ảnh 28x28 sau tiền xử lý để kiểm chứng
                st.subheader("Ảnh 28×28 sau tiền xử lý (chuẩn MNIST)")
                st.caption(
                    "Mỗi chữ số đã được tách từ trái sang phải, chuẩn hóa nền đen (0.0) - "
                    "chữ trắng (1.0) và căn giữa khung 28×28 trước khi đưa vào CNN."
                )

                cols_per_row = min(len(digits_28x28), 6)
                for row_start in range(0, len(digits_28x28), cols_per_row):
                    row_slice = range(
                        row_start, min(row_start + cols_per_row, len(digits_28x28))
                    )
                    cols = st.columns(cols_per_row)
                    for col, idx in zip(cols, row_slice):
                        label, conf = predictions[idx]
                        preview = upscale_digit_for_display(digits_28x28[idx], size=112)
                        with col:
                            st.image(preview, clamp=True, width=112)
                            st.markdown(
                                f"**#{idx + 1}: Số `{label}`**  \n"
                                f"Độ tin cậy: **{conf * 100:.2f}%**"
                            )

                with st.expander("Chi tiết tọa độ bounding box từng chữ số"):
                    rows = [
                        {
                            "Thứ tự": idx + 1,
                            "Số dự đoán": label,
                            "Độ tin cậy (%)": round(conf * 100.0, 2),
                            "x": x,
                            "y": y,
                            "w": w,
                            "h": h,
                        }
                        for idx, ((x, y, w, h), (label, conf)) in enumerate(
                            zip(boxes, predictions)
                        )
                    ]
                    st.dataframe(rows, hide_index=True, width="stretch")

    with tab_eval:
        st.subheader("Biểu đồ huấn luyện & Ma trận nhầm lẫn (MNIST)")
        acc_loss_path = RESULTS_DIR / "accuracy_loss.png"
        cm_path = RESULTS_DIR / "confusion_matrix.png"

        if not acc_loss_path.is_file() and not cm_path.is_file():
            st.info(
                "Chưa có biểu đồ trong thư mục `results/`. "
                "Chạy `python -m src.model` để huấn luyện và xuất biểu đồ."
            )
        else:
            if acc_loss_path.is_file():
                st.image(
                    str(acc_loss_path),
                    caption="Accuracy & Loss theo Epoch",
                    width="stretch",
                )
            if cm_path.is_file():
                st.image(
                    str(cm_path),
                    caption="Confusion Matrix trên tập test MNIST",
                    width="stretch",
                )


if __name__ == "__main__":
    main()
