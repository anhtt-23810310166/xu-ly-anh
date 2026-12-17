"""
Module huấn luyện mô hình và dự đoán chữ số viết tay (Thành viên 2 phụ trách).

Quy ước đầu vào / đầu ra chuẩn:
- Đầu vào dự đoán 1 chữ số: numpy.ndarray shape (28, 28), dtype float32, giá trị [0.0, 1.0].
- Đầu ra dự đoán: (label: int, confidence: float) với label trong 0..9 và confidence in [0.0, 1.0].
"""

import os
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import tensorflow as tf
from tensorflow.keras import layers, models

DEFAULT_MODEL_PATH = "models/digit_cnn.keras"
RESULTS_DIR = "results"


def build_model() -> tf.keras.Model:
    """Khởi tạo kiến trúc mô hình CNN nhận diện chữ số viết tay 28x28."""
    # Data augmentation nhẹ: xoay ~±10 độ (0.03 * 360°), dịch ±10%, zoom ±10%
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomRotation(0.03),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    model = models.Sequential(
        [
            layers.Input(shape=(28, 28, 1)),
            data_augmentation,
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.2),
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            layers.Dense(10, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _save_evaluation_plots(
    history, y_true: np.ndarray, y_pred: np.ndarray, results_dir: str
) -> None:
    """Xuất biểu đồ Accuracy/Loss và Confusion Matrix vào thư mục results/."""
    os.makedirs(results_dir, exist_ok=True)

    # 1. Biểu đồ Accuracy & Loss
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(history.history["accuracy"], label="Train Accuracy", marker="o")
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy", marker="s")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].plot(history.history["loss"], label="Train Loss", marker="o")
    axes[1].plot(history.history["val_loss"], label="Val Loss", marker="s")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "accuracy_loss.png"), dpi=200)
    plt.close(fig)

    # 2. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    fig_cm, ax_cm = plt.subplots(figsize=(8, 7))
    im = ax_cm.imshow(cm, interpolation="nearest", cmap="Blues")
    ax_cm.figure.colorbar(im, ax=ax_cm)
    ax_cm.set(
        xticks=np.arange(10),
        yticks=np.arange(10),
        xticklabels=list(range(10)),
        yticklabels=list(range(10)),
        title="Confusion Matrix (MNIST Test Set)",
        ylabel="True Label",
        xlabel="Predicted Label",
    )

    thresh = cm.max() / 2.0
    for i in range(10):
        for j in range(10):
            ax_cm.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, "confusion_matrix.png"), dpi=200)
    plt.close(fig_cm)


def train_and_evaluate(
    epochs: int = 10,
    batch_size: int = 64,
    model_path: str = DEFAULT_MODEL_PATH,
) -> dict:
    """Tải dữ liệu MNIST, huấn luyện, đánh giá và lưu mô hình + biểu đồ vào results/."""
    model_dir = os.path.dirname(model_path)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = (x_train.astype(np.float32) / 255.0)[..., np.newaxis]
    x_test = (x_test.astype(np.float32) / 255.0)[..., np.newaxis]

    model = build_model()
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, verbose=1
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        callbacks=callbacks,
        verbose=1,
    )

    best_model = tf.keras.models.load_model(model_path)
    test_loss, test_acc = best_model.evaluate(x_test, y_test, verbose=0)

    y_pred = np.argmax(best_model.predict(x_test, verbose=0), axis=1)
    _save_evaluation_plots(history, y_test, y_pred, RESULTS_DIR)

    metrics = {
        "accuracy": float(test_acc),
        "loss": float(test_loss),
        "best_val_accuracy": float(max(history.history["val_accuracy"])),
        "model_path": model_path,
    }
    print(f"\nTest Accuracy: {metrics['accuracy'] * 100:.2f}% | Test Loss: {metrics['loss']:.4f}")
    return metrics


def _prepare_digit_input(digit_28x28: np.ndarray) -> np.ndarray:
    """Kiểm tra và chuẩn hóa 1 ảnh chữ số về mảng float32 shape (28, 28) trong [0.0, 1.0]."""
    if not isinstance(digit_28x28, np.ndarray):
        raise ValueError("Đầu vào digit_28x28 phải là numpy.ndarray.")
    if digit_28x28.shape != (28, 28):
        raise ValueError(
            f"Đầu vào phải có shape (28, 28), nhưng nhận được {digit_28x28.shape}."
        )

    arr = digit_28x28.astype(np.float32, copy=False)
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError("Ảnh đầu vào chứa giá trị không hợp lệ (NaN/Inf).")
    if float(arr.max()) > 1.0:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def load_trained_model(model_path: str = DEFAULT_MODEL_PATH) -> tf.keras.Model:
    """Tải mô hình đã huấn luyện từ ổ đĩa."""
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Không tìm thấy mô hình tại '{model_path}'. "
            "Hãy chạy `python -m src.model` để huấn luyện trước."
        )
    return tf.keras.models.load_model(model_path)


def predict_digit(model, digit_28x28: np.ndarray) -> Tuple[int, float]:
    """Dự đoán 1 chữ số từ ảnh chuẩn hóa (28, 28) -> (label: int, confidence: float)."""
    arr = _prepare_digit_input(digit_28x28)
    batch = arr.reshape(1, 28, 28, 1)

    if isinstance(model, tf.keras.Model):
        probs = model(batch, training=False).numpy()[0]
    else:
        probs = np.asarray(model.predict(batch, verbose=0))[0]

    label = int(np.argmax(probs))
    confidence = float(probs[label])
    return label, confidence


def predict_batch(model, digits: List[np.ndarray]) -> List[Tuple[int, float]]:
    """Dự đoán danh sách nhiều chữ số theo thứ tự."""
    if not digits:
        return []

    prepared = [_prepare_digit_input(d) for d in digits]
    batch = np.stack(prepared, axis=0)[..., np.newaxis]

    if isinstance(model, tf.keras.Model):
        probs_batch = model(batch, training=False).numpy()
    else:
        probs_batch = np.asarray(model.predict(batch, verbose=0))

    return [(int(np.argmax(p)), float(np.max(p))) for p in probs_batch]


if __name__ == "__main__":
    train_and_evaluate()