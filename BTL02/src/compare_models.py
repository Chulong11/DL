"""So sánh Loss và Accuracy giữa Training và Testing của checkpoint CNN."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

# Cho phép lưu biểu đồ khi chạy trên máy không có giao diện đồ họa.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE,
    COMPARISON_PLOTS_DIR,
    COMPARISON_RESULTS_DIR,
    EVALUATION_RESULTS_DIR,
    MODELS_DIR,
    NUM_WORKERS,
    TENSOR_PATHS,
    TRAINING_RESULTS_DIR,
)
from data_augmentation import get_evaluation_transform
from data_loading import create_data_loader
from evaluate import calculate_metrics, get_device, load_trained_model, predict


MODEL_NAMES = ("SMALL_CNN", "MEDIUM_CNN", "LARGE_CNN")


def create_comparison_loader(split_name: str) -> DataLoader:
    """Nạp một split ở chế độ đánh giá, không shuffle và không augmentation."""

    return create_data_loader(
        TENSOR_PATHS[split_name],
        batch_size=BATCH_SIZE,
        shuffle=False,
        target_format="index",
        transform=get_evaluation_transform(),
        num_workers=NUM_WORKERS,
    )


def evaluate_split(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> dict[str, float | int]:
    """Chạy model trên một split và trả về các metric đánh giá."""

    outputs = predict(model, data_loader, device)
    return calculate_metrics(outputs)


def save_comparison_csv(
    training_metrics: dict[str, float | int],
    testing_metrics: dict[str, float | int],
    output_path: Path,
) -> None:
    """Lưu số liệu Training–Testing để dùng trong bảng báo cáo."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["dataset", "num_samples", "loss", "accuracy"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "dataset": "Training",
                "num_samples": training_metrics["num_samples"],
                "loss": training_metrics["test_loss"],
                "accuracy": training_metrics["accuracy"],
            }
        )
        writer.writerow(
            {
                "dataset": "Testing",
                "num_samples": testing_metrics["num_samples"],
                "loss": testing_metrics["test_loss"],
                "accuracy": testing_metrics["accuracy"],
            }
        )


def load_training_history(history_path: Path) -> list[dict[str, float]]:
    """Đọc các đường cong Training/Validation đã lưu sau từng epoch."""

    with history_path.open("r", encoding="utf-8", newline="") as file:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(file)
        ]


def load_json(path: Path) -> dict[str, object]:
    """Đọc file JSON chứa training summary hoặc evaluation metrics."""

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def plot_learning_curves(
    history: list[dict[str, float]],
    model_name: str,
    output_path: Path,
) -> None:
    """Vẽ đường cong Training và Validation theo bố cục demo report."""

    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Biểu đồ Accuracy của Training và Validation theo từng epoch.
    axes[0].plot(
        epochs,
        [row["train_accuracy"] for row in history],
        label="Training",
        color="#4c72b0",
    )
    axes[0].plot(
        epochs,
        [row["val_accuracy"] for row in history],
        label="Validation",
        color="#55a868",
    )
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    # Biểu đồ Loss có cùng bố cục và sử dụng chung trục epoch.
    axes[1].plot(
        epochs,
        [row["train_loss"] for row in history],
        label="Training",
        color="#4c72b0",
    )
    axes[1].plot(
        epochs,
        [row["val_loss"] for row in history],
        label="Validation",
        color="#55a868",
    )
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    for axis in axes:
        axis.grid(alpha=0.25)

    figure.suptitle(
        f"{model_name} - Training at Epoch {len(history)}",
        fontsize=15,
        fontweight="semibold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_model_comparison(
    comparison_rows: list[dict[str, object]],
    output_path: Path,
) -> None:
    """Lưu bảng tổng hợp kết quả của cả ba model thành CSV."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)


def plot_all_models_learning_curves(
    histories: dict[str, list[dict[str, float]]],
    output_path: Path,
) -> None:
    """Vẽ Training/Validation Accuracy và Loss của ba model trong một hình."""

    figure, axes = plt.subplots(len(histories), 2, figsize=(14, 5 * len(histories)))

    for row_index, (model_name, history) in enumerate(histories.items()):
        epochs = [int(row["epoch"]) for row in history]
        accuracy_axis = axes[row_index, 0]
        loss_axis = axes[row_index, 1]

        accuracy_axis.plot(
            epochs,
            [row["train_accuracy"] for row in history],
            label="Training",
            color="#4c72b0",
        )
        accuracy_axis.plot(
            epochs,
            [row["val_accuracy"] for row in history],
            label="Validation",
            color="#55a868",
        )
        accuracy_axis.set_title(f"{model_name} - Model Accuracy")
        accuracy_axis.set_xlabel("Epoch")
        accuracy_axis.set_ylabel("Accuracy")
        accuracy_axis.legend()

        loss_axis.plot(
            epochs,
            [row["train_loss"] for row in history],
            label="Training",
            color="#4c72b0",
        )
        loss_axis.plot(
            epochs,
            [row["val_loss"] for row in history],
            label="Validation",
            color="#55a868",
        )
        loss_axis.set_title(f"{model_name} - Model Loss")
        loss_axis.set_xlabel("Epoch")
        loss_axis.set_ylabel("Loss")
        loss_axis.legend()

        accuracy_axis.grid(alpha=0.25)
        loss_axis.grid(alpha=0.25)

    figure.suptitle(
        "Training và Validation của ba kiến trúc CNN",
        fontsize=17,
        fontweight="bold",
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Tạo bảng và learning curves so sánh Small, Medium và Large CNN."""

    device = get_device()
    # Training được nạp một lần và tái sử dụng cho cả ba model.
    training_loader = create_comparison_loader("training")
    histories: dict[str, list[dict[str, float]]] = {}
    comparison_rows: list[dict[str, object]] = []

    for model_name in MODEL_NAMES:
        run_name = model_name.lower()
        checkpoint_path = MODELS_DIR / f"{run_name}_best.pt"
        model, checkpoint = load_trained_model(checkpoint_path, device)

        # Đánh giá lại Training bằng eval(), không augmentation, để so sánh công bằng.
        training_metrics = evaluate_split(model, training_loader, device)
        testing_metrics = load_json(
            EVALUATION_RESULTS_DIR / run_name / "evaluation_metrics.json"
        )
        training_summary = load_json(
            TRAINING_RESULTS_DIR / f"{run_name}_summary.json"
        )
        best_metrics = training_summary["best_metrics"]

        history = load_training_history(
            TRAINING_RESULTS_DIR / f"{run_name}_history.csv"
        )
        histories[model_name] = history

        # Giữ learning curves riêng cho từng model giống bố cục demo report.
        model_curves_path = COMPARISON_PLOTS_DIR / f"{run_name}_learning_curves.png"
        plot_learning_curves(history, model_name, model_curves_path)
        save_comparison_csv(
            training_metrics,
            testing_metrics,  # type: ignore[arg-type]
            COMPARISON_RESULTS_DIR / f"{run_name}_train_test.csv",
        )

        comparison_rows.append(
            {
                "model": model_name,
                "parameters": training_summary["trainable_parameters"],
                "best_epoch": training_summary["best_epoch"],
                "training_seconds": training_summary["elapsed_seconds"],
                "training_loss_eval": training_metrics["test_loss"],
                "training_accuracy_eval": training_metrics["accuracy"],
                "validation_loss": best_metrics["val_loss"],  # type: ignore[index]
                "validation_accuracy": best_metrics["val_accuracy"],  # type: ignore[index]
                "validation_macro_f1": best_metrics["val_macro_f1"],  # type: ignore[index]
                "testing_loss": testing_metrics["test_loss"],
                "testing_accuracy": testing_metrics["accuracy"],
                "testing_macro_f1": testing_metrics["macro_f1"],
            }
        )
        print(f"Đã tổng hợp {model_name} tại checkpoint epoch {checkpoint['epoch']}.")

    comparison_path = COMPARISON_RESULTS_DIR / "model_comparison.csv"
    combined_plot_path = COMPARISON_PLOTS_DIR / "all_models_learning_curves.png"
    save_model_comparison(comparison_rows, comparison_path)
    plot_all_models_learning_curves(histories, combined_plot_path)

    print("Hoàn tất Comparison Phase.")
    print(f"- Comparison table: {comparison_path}")
    print(f"- Combined curves: {combined_plot_path}")


if __name__ == "__main__":
    main()
