"""Đánh giá toàn diện checkpoint CNN được chọn trên tập Testing."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

# Lưu biểu đồ được trên máy/server không có giao diện đồ họa.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch import nn
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DROPOUT,
    EVALUATION_PLOTS_DIR,
    EVALUATION_RESULTS_DIR,
    MODEL_NAME,
    MODELS_DIR,
    NUM_CLASSES,
    NUM_WORKERS,
    TENSOR_PATHS,
)
from data_augmentation import get_evaluation_transform
from data_loading import create_data_loader
from model import create_model


TensorOutputs = dict[str, torch.Tensor]


def get_device() -> torch.device:
    """Ưu tiên GPU CUDA nếu có, nếu không sử dụng CPU."""

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_trained_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[nn.Module, dict[str, object]]:
    """Khởi tạo CNN và khôi phục trọng số tốt nhất từ checkpoint."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    # Dùng lại dropout đã lưu để tái tạo đúng cấu hình lúc huấn luyện.
    saved_config = checkpoint.get("config", {})
    dropout = saved_config.get("dropout", DROPOUT)
    saved_model_name = str(saved_config.get("model_name", MODEL_NAME))
    model = create_model(
        model_name=saved_model_name,
        num_classes=NUM_CLASSES,
        dropout=float(dropout),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    # eval() tắt Dropout và dùng running statistics của BatchNorm.
    model.eval()
    return model, checkpoint


def create_testing_loader() -> DataLoader:
    """Tạo DataLoader tuần tự cho Testing, hoàn toàn không augmentation."""

    return create_data_loader(
        TENSOR_PATHS["testing"],
        batch_size=BATCH_SIZE,
        shuffle=False,
        target_format="index",
        transform=get_evaluation_transform(),
        num_workers=NUM_WORKERS,
    )


@torch.inference_mode()
def predict(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> TensorOutputs:
    """Chạy inference một lần và thu thập toàn bộ kết quả trên Testing."""

    all_labels: list[torch.Tensor] = []
    all_logits: list[torch.Tensor] = []

    for images, labels in data_loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)

        # Chuyển về CPU để giải phóng bộ nhớ GPU và phục vụ phân tích.
        all_labels.append(labels.cpu())
        all_logits.append(logits.cpu())

    labels = torch.cat(all_labels)
    logits = torch.cat(all_logits)
    probabilities = torch.softmax(logits, dim=1)
    predictions = probabilities.argmax(dim=1)
    confidences = probabilities.max(dim=1).values

    return {
        "labels": labels,
        "logits": logits,
        "probabilities": probabilities,
        "predictions": predictions,
        "confidences": confidences,
    }


def prediction_fieldnames() -> list[str]:
    """Tạo tên các cột dùng chung cho những file dự đoán."""

    probability_columns = [
        f"prob_{class_name.lower()}" for class_name in CLASS_NAMES
    ]
    return [
        "sample_index",
        "true_label",
        "true_emotion",
        "predicted_label",
        "predicted_emotion",
        "confidence",
        *probability_columns,
    ]


def build_prediction_row(outputs: TensorOutputs, index: int) -> dict[str, object]:
    """Chuyển kết quả của một ảnh thành một dòng dữ liệu dễ đọc."""

    true_label = int(outputs["labels"][index].item())
    predicted_label = int(outputs["predictions"][index].item())
    probabilities = outputs["probabilities"][index]

    row: dict[str, object] = {
        "sample_index": index,
        "true_label": true_label,
        "true_emotion": CLASS_NAMES[true_label],
        "predicted_label": predicted_label,
        "predicted_emotion": CLASS_NAMES[predicted_label],
        "confidence": float(outputs["confidences"][index].item()),
    }
    row.update(
        {
            f"prob_{class_name.lower()}": float(probabilities[class_index].item())
            for class_index, class_name in enumerate(CLASS_NAMES)
        }
    )
    return row


def save_prediction_rows(
    outputs: TensorOutputs,
    indices: list[int],
    output_path: Path,
) -> None:
    """Lưu các kết quả được chọn thành CSV."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=prediction_fieldnames())
        writer.writeheader()
        for index in indices:
            writer.writerow(build_prediction_row(outputs, index))


def calculate_metrics(outputs: TensorOutputs) -> dict[str, float | int]:
    """Tính loss, accuracy, precision, recall và F1-score trên Testing."""

    labels = outputs["labels"]
    logits = outputs["logits"]
    predictions = outputs["predictions"]

    test_loss = nn.CrossEntropyLoss()(logits, labels).item()
    accuracy = (predictions == labels).to(torch.float32).mean().item()
    labels_array = labels.numpy()
    predictions_array = predictions.numpy()

    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        labels_array,
        predictions_array,
        average="macro",
        zero_division=0,
    )
    weighted_precision, weighted_recall, weighted_f1, _ = (
        precision_recall_fscore_support(
            labels_array,
            predictions_array,
            average="weighted",
            zero_division=0,
        )
    )

    return {
        "num_samples": len(labels),
        "test_loss": float(test_loss),
        "accuracy": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
    }


def save_metrics(metrics: dict[str, object], output_path: Path) -> None:
    """Lưu các metric tổng quát thành JSON."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)


def save_classification_report(outputs: TensorOutputs, output_path: Path) -> None:
    """Lưu precision, recall và F1-score riêng cho từng cảm xúc."""

    labels = outputs["labels"].numpy()
    predictions = outputs["predictions"].numpy()
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=np.arange(NUM_CLASSES),
        zero_division=0,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["label", "emotion", "precision", "recall", "f1", "support"],
        )
        writer.writeheader()
        for class_index, class_name in enumerate(CLASS_NAMES):
            writer.writerow(
                {
                    "label": class_index,
                    "emotion": class_name,
                    "precision": float(precision[class_index]),
                    "recall": float(recall[class_index]),
                    "f1": float(f1[class_index]),
                    "support": int(support[class_index]),
                }
            )


def plot_class_distribution(outputs: TensorOutputs, output_path: Path) -> None:
    """So sánh phân phối nhãn thật và nhãn dự đoán trên Testing."""

    labels = outputs["labels"].numpy()
    predictions = outputs["predictions"].numpy()
    true_counts = np.bincount(labels, minlength=NUM_CLASSES)
    predicted_counts = np.bincount(predictions, minlength=NUM_CLASSES)

    positions = np.arange(NUM_CLASSES)
    width = 0.38
    figure, axis = plt.subplots(figsize=(11, 6))
    axis.bar(positions - width / 2, true_counts, width, label="Nhãn thật")
    axis.bar(positions + width / 2, predicted_counts, width, label="Dự đoán")
    axis.set_title("Phân phối lớp trên tập Testing")
    axis.set_xlabel("Cảm xúc")
    axis.set_ylabel("Số lượng ảnh")
    axis.set_xticks(positions, CLASS_NAMES, rotation=25)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_image_cases(
    images: torch.Tensor,
    outputs: TensorOutputs,
    indices: list[int],
    title: str,
    output_path: Path,
) -> None:
    """Hiển thị tối đa 32 ảnh cùng nhãn dự đoán và nhãn thực tế."""

    selected_indices = indices[:32]
    figure, axes = plt.subplots(4, 8, figsize=(20, 11))

    # Tắt trước toàn bộ trục để xử lý cả trường hợp có ít hơn 32 ảnh.
    for axis in axes.flat:
        axis.axis("off")

    for axis, index in zip(axes.flat, selected_indices):
        true_label = int(outputs["labels"][index].item())
        predicted_label = int(outputs["predictions"][index].item())
        is_correct = true_label == predicted_label

        axis.imshow(images[index, 0].numpy(), cmap="gray", vmin=0, vmax=255)
        axis.set_title(
            f"{CLASS_NAMES[predicted_label]} ({CLASS_NAMES[true_label]})",
            color="green" if is_correct else "red",
            fontsize=10,
            fontweight="semibold",
        )
        axis.axis("off")

    figure.suptitle(
        f"{title}\nDự đoán (Thực tế)",
        fontsize=16,
        fontweight="semibold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def save_confusion_matrix(matrix: np.ndarray, output_path: Path) -> None:
    """Lưu confusion matrix dạng số lượng thành CSV."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["true/predicted", *CLASS_NAMES])
        for class_name, row in zip(CLASS_NAMES, matrix):
            writer.writerow([class_name, *row.tolist()])


def plot_confusion_matrix(
    matrix: np.ndarray,
    output_path: Path,
    normalized: bool,
) -> None:
    """Vẽ confusion matrix dạng số lượng hoặc tỷ lệ theo nhãn thật."""

    if normalized:
        row_sums = matrix.sum(axis=1, keepdims=True)
        displayed_matrix = np.divide(
            matrix,
            row_sums,
            out=np.zeros_like(matrix, dtype=float),
            where=row_sums != 0,
        )
        title = "Confusion Matrix chuẩn hóa"
        value_format = ".1%"
    else:
        displayed_matrix = matrix
        title = "Confusion Matrix"
        value_format = "d"

    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(displayed_matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_title(title)
    axis.set_xlabel("Nhãn dự đoán")
    axis.set_ylabel("Nhãn thật")
    axis.set_xticks(np.arange(NUM_CLASSES), CLASS_NAMES, rotation=35)
    axis.set_yticks(np.arange(NUM_CLASSES), CLASS_NAMES)

    threshold = float(displayed_matrix.max()) / 2
    for row in range(NUM_CLASSES):
        for column in range(NUM_CLASSES):
            value = displayed_matrix[row, column]
            text = format(value, value_format)
            axis.text(
                column,
                row,
                text,
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=8,
            )

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def get_random_case_indices(
    outputs: TensorOutputs,
    correct: bool,
    seed: int,
) -> list[int]:
    """Lọc các trường hợp đúng/sai rồi xáo trộn ngẫu nhiên."""

    labels = outputs["labels"]
    predictions = outputs["predictions"]
    mask = predictions == labels if correct else predictions != labels
    indices = torch.nonzero(mask, as_tuple=False).flatten()

    # Seed cố định giúp cùng một lần thực nghiệm luôn tái tạo được ảnh báo cáo.
    generator = torch.Generator().manual_seed(seed)
    random_order = torch.randperm(len(indices), generator=generator)
    return indices[random_order].tolist()


def plot_final_convolution_filters(
    model: nn.Module,
    output_path: Path,
) -> None:
    """Trực quan hóa trọng số trung bình của các filter convolution cuối."""

    # Cả ba kiến trúc đều đặt tầng convolution đầu tiên của block cuối ở [0].
    conv_layer = model.block3[0]
    if not isinstance(conv_layer, nn.Conv2d):
        raise TypeError("model.block3[0] không phải là một tầng Conv2d.")

    # Trọng số có shape [output_channels, input_channels, 3, 3]. Lấy trung
    # bình qua input channels để biểu diễn mỗi output filter bằng ma trận 3x3.
    weights = conv_layer.weight.detach().cpu()
    filters = weights.mean(dim=1)

    # Dùng cùng một thang màu đối xứng quanh 0 cho toàn bộ filter để các ô
    # có thể được so sánh trực tiếp với nhau.
    color_limit = float(filters.abs().max())
    num_filters = len(filters)
    num_columns = 8
    num_rows = (num_filters + num_columns - 1) // num_columns
    figure, axes = plt.subplots(
        num_rows,
        num_columns,
        figsize=(12, 1.5 * num_rows),
        squeeze=False,
    )

    # Tắt trước các ô dư nếu số filter không chia hết cho tám.
    for axis in axes.flat:
        axis.axis("off")
    for filter_index, axis in enumerate(axes.flat):
        if filter_index >= num_filters:
            break
        kernel = filters[filter_index].numpy()
        axis.imshow(
            kernel,
            cmap="coolwarm",
            vmin=-color_limit,
            vmax=color_limit,
            interpolation="nearest",
        )
        axis.set_title(f"F{filter_index + 1}", fontsize=7)

    figure.suptitle(
        "Trọng số trung bình của tầng convolution cuối",
        fontsize=16,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Điều phối toàn bộ quy trình Evaluation từ 3.1 đến 3.8."""

    device = get_device()
    checkpoint_path = MODELS_DIR / f"{MODEL_NAME.lower()}_best.pt"

    # Lấy tên model trực tiếp từ checkpoint để SMALL/MEDIUM/LARGE có thư mục
    # kết quả độc lập và không ghi đè lẫn nhau.
    run_name = checkpoint_path.stem.removesuffix("_best")
    evaluation_results_dir = EVALUATION_RESULTS_DIR / run_name
    evaluation_plots_dir = EVALUATION_PLOTS_DIR / run_name

    model, checkpoint = load_trained_model(checkpoint_path, device)
    testing_loader = create_testing_loader()
    outputs = predict(model, testing_loader, device)

    # Dataset giữ ảnh uint8 gốc để các biểu đồ không bị augmentation.
    testing_images: torch.Tensor = testing_loader.dataset.images  # type: ignore[attr-defined]
    all_indices = list(range(len(outputs["labels"])))
    wrong_indices = get_random_case_indices(outputs, correct=False, seed=43)
    correct_indices = get_random_case_indices(outputs, correct=True, seed=44)

    # 3.1: lưu toàn bộ dự đoán.
    predictions_path = evaluation_results_dir / "testing_predictions.csv"
    save_prediction_rows(outputs, all_indices, predictions_path)

    # 3.2 và 3.3: phân phối lớp và 32 ảnh mẫu ngẫu nhiên cố định.
    plot_class_distribution(
        outputs,
        evaluation_plots_dir / "class_distribution.png",
    )
    generator = torch.Generator().manual_seed(42)
    sample_indices = torch.randperm(len(all_indices), generator=generator)[:32].tolist()
    plot_image_cases(
        testing_images,
        outputs,
        sample_indices,
        "32 ảnh mẫu từ tập Testing",
        evaluation_plots_dir / "evaluation_samples.png",
    )

    # 3.4: metrics tổng quát và classification report theo từng lớp.
    metrics = calculate_metrics(outputs)
    metrics.update(
        {
            "model_name": MODEL_NAME,
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "device": str(device),
        }
    )
    save_metrics(metrics, evaluation_results_dir / "evaluation_metrics.json")
    save_classification_report(
        outputs,
        evaluation_results_dir / "classification_report.csv",
    )

    # 3.5: confusion matrix dạng số lượng và chuẩn hóa.
    matrix = confusion_matrix(
        outputs["labels"].numpy(),
        outputs["predictions"].numpy(),
        labels=np.arange(NUM_CLASSES),
    )
    save_confusion_matrix(matrix, evaluation_results_dir / "confusion_matrix.csv")
    plot_confusion_matrix(
        matrix,
        evaluation_plots_dir / "confusion_matrix.png",
        normalized=False,
    )
    plot_confusion_matrix(
        matrix,
        evaluation_plots_dir / "confusion_matrix_normalized.png",
        normalized=True,
    )

    # 3.6 và 3.7: lưu toàn bộ case, vẽ 32 case ngẫu nhiên.
    save_prediction_rows(
        outputs,
        wrong_indices,
        evaluation_results_dir / "wrong_cases.csv",
    )
    save_prediction_rows(
        outputs,
        correct_indices,
        evaluation_results_dir / "correct_cases.csv",
    )
    plot_image_cases(
        testing_images,
        outputs,
        wrong_indices,
        "32 dự đoán sai ngẫu nhiên",
        evaluation_plots_dir / "wrong_cases.png",
    )
    plot_image_cases(
        testing_images,
        outputs,
        correct_indices,
        "32 dự đoán đúng ngẫu nhiên",
        evaluation_plots_dir / "correct_cases.png",
    )

    # 3.8: trực quan hóa trọng số tầng convolution cuối.
    plot_final_convolution_filters(
        model,
        evaluation_plots_dir / "final_conv_filters.png",
    )

    print("Hoàn tất Evaluation Phase.")
    print(f"- Checkpoint epoch: {checkpoint['epoch']}")
    print(f"- Testing samples: {metrics['num_samples']:,}")
    print(f"- Test loss: {metrics['test_loss']:.4f}")
    print(f"- Accuracy: {metrics['accuracy']:.4f}")
    print(f"- Macro F1: {metrics['macro_f1']:.4f}")
    print(f"- Correct cases: {len(correct_indices):,}")
    print(f"- Wrong cases: {len(wrong_indices):,}")
    print(f"- Results: {evaluation_results_dir}")
    print(f"- Plots: {evaluation_plots_dir}")


if __name__ == "__main__":
    main()
