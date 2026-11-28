"""Huấn luyện và validation model CNN được chọn trên FER2013."""

from __future__ import annotations

import csv
import json
import random
import time
from pathlib import Path

import matplotlib

# Cho phép lưu biểu đồ trên máy/server không có giao diện đồ họa.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DROPOUT,
    EPOCHS,
    LEARNING_RATE,
    LOSS_FUNCTION,
    MODEL_NAME,
    MODELS_DIR,
    MONITOR,
    NUM_CLASSES,
    NUM_WORKERS,
    OPTIMIZER,
    PATIENCE,
    SEED,
    TENSOR_PATHS,
    TRAINING_PLOTS_DIR,
    TRAINING_RESULTS_DIR,
    USE_AUGMENTATION,
)
from data_augmentation import get_data_transforms
from data_loading import create_data_loader
from model import count_trainable_parameters, create_model


def set_seed(seed: int) -> None:
    """Cố định nguồn ngẫu nhiên để thí nghiệm có thể được tái lập."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Ưu tiên tính tái lập thay vì tốc độ tối đa trên CUDA.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Ưu tiên GPU CUDA nếu có, nếu không sẽ dùng CPU."""

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_training_loaders() -> tuple[DataLoader, DataLoader]:
    """Tạo DataLoader cho Training và Validation."""

    data_transforms = get_data_transforms()

    # Chỉ Training sử dụng augmentation; Validation luôn giữ nguyên ảnh.
    training_transform = (
        data_transforms["training"]
        if USE_AUGMENTATION
        else data_transforms["validation"]
    )

    train_loader = create_data_loader(
        TENSOR_PATHS["training"],
        batch_size=BATCH_SIZE,
        shuffle=True,
        target_format="index",
        transform=training_transform,
        num_workers=NUM_WORKERS,
    )
    validation_loader = create_data_loader(
        TENSOR_PATHS["validation"],
        batch_size=BATCH_SIZE,
        shuffle=False,
        target_format="index",
        transform=data_transforms["validation"],
        num_workers=NUM_WORKERS,
    )
    return train_loader, validation_loader


def create_loss_function() -> nn.Module:
    """Khởi tạo hàm mất mát được chọn trong config.py."""

    if LOSS_FUNCTION.lower() != "cross_entropy":
        raise ValueError(f"Loss chưa được hỗ trợ: {LOSS_FUNCTION}")
    return nn.CrossEntropyLoss()


def create_optimizer(model: nn.Module) -> Optimizer:
    """Khởi tạo optimizer được chọn trong config.py."""

    if OPTIMIZER.lower() != "adam":
        raise ValueError(f"Optimizer chưa được hỗ trợ: {OPTIMIZER}")
    return torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
) -> dict[str, float]:
    """Huấn luyện model trên toàn bộ tập Training trong một epoch."""

    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in data_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Xóa gradient cũ rồi thực hiện forward, backward và cập nhật trọng số.
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Training loss không hợp lệ: {loss.item()}")

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        predictions = logits.argmax(dim=1)
        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size

    return {
        "train_loss": total_loss / total_samples,
        "train_accuracy": total_correct / total_samples,
    }


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Đánh giá model trên Validation mà không cập nhật trọng số."""

    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_predictions: list[int] = []
    all_labels: list[int] = []

    for images, labels in data_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)
        predictions = logits.argmax(dim=1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (predictions == labels).sum().item()
        total_samples += batch_size

        # Đưa kết quả về CPU để tính macro F1 bằng scikit-learn.
        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    return {
        "val_loss": total_loss / total_samples,
        "val_accuracy": total_correct / total_samples,
        "val_macro_f1": float(
            f1_score(
                all_labels,
                all_predictions,
                average="macro",
                zero_division=0,
            )
        ),
    }


def is_improved(current_value: float, best_value: float) -> bool:
    """So sánh metric hiện tại với metric tốt nhất theo MONITOR."""

    # Loss càng thấp càng tốt; accuracy và F1 càng cao càng tốt.
    if MONITOR.endswith("loss"):
        return current_value < best_value
    return current_value > best_value


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    metrics: dict[str, float],
) -> None:
    """Lưu model tốt nhất cùng thông tin cần thiết để khôi phục."""

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
            "class_names": CLASS_NAMES,
            "config": {
                "model_name": MODEL_NAME,
                "dropout": DROPOUT,
                "batch_size": BATCH_SIZE,
                "epochs": EPOCHS,
                "learning_rate": LEARNING_RATE,
                "loss_function": LOSS_FUNCTION,
                "optimizer": OPTIMIZER,
                "patience": PATIENCE,
                "monitor": MONITOR,
                "seed": SEED,
                "use_augmentation": USE_AUGMENTATION,
            },
        },
        path,
    )


def save_history(history: list[dict[str, float]], output_path: Path) -> None:
    """Ghi lịch sử từng epoch thành CSV để phục vụ báo cáo."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(history[0].keys())
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)


def plot_training_curves(history: list[dict[str, float]], output_path: Path) -> None:
    """Vẽ loss, accuracy và validation macro F1 theo epoch."""

    epochs = [int(row["epoch"]) for row in history]
    figure, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Training")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(
        epochs,
        [row["train_accuracy"] for row in history],
        label="Training",
    )
    axes[1].plot(
        epochs,
        [row["val_accuracy"] for row in history],
        label="Validation",
    )
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    axes[2].plot(
        epochs,
        [row["val_macro_f1"] for row in history],
        color="tab:green",
        label="Validation Macro F1",
    )
    axes[2].set_title("Validation Macro F1")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()

    for axis in axes:
        axis.grid(alpha=0.25)

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def save_summary(summary: dict[str, object], output_path: Path) -> None:
    """Lưu tóm tắt lần huấn luyện thành JSON."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)


def main() -> None:
    """Điều phối toàn bộ quy trình Training và Validation."""

    set_seed(SEED)
    device = get_device()
    train_loader, validation_loader = create_training_loaders()

    model = create_model(
        model_name=MODEL_NAME,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
    ).to(device)
    criterion = create_loss_function()
    optimizer = create_optimizer(model)

    run_name = MODEL_NAME.lower()
    checkpoint_path = MODELS_DIR / f"{run_name}_best.pt"
    history_path = TRAINING_RESULTS_DIR / f"{run_name}_history.csv"
    summary_path = TRAINING_RESULTS_DIR / f"{run_name}_summary.json"
    curves_path = TRAINING_PLOTS_DIR / f"{run_name}_training_curves.png"

    # Giá trị ban đầu phụ thuộc metric cần theo dõi.
    best_value = float("inf") if MONITOR.endswith("loss") else float("-inf")
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    epochs_without_improvement = 0
    history: list[dict[str, float]] = []
    start_time = time.perf_counter()

    print(f"Device: {device}")
    print(f"Model: {MODEL_NAME}")
    print(f"Trainable parameters: {count_trainable_parameters(model):,}")
    print(f"Training samples: {len(train_loader.dataset):,}")
    print(f"Validation samples: {len(validation_loader.dataset):,}")

    for epoch in range(1, EPOCHS + 1):
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        validation_metrics = validate_one_epoch(
            model, validation_loader, criterion, device
        )

        epoch_metrics = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **train_metrics,
            **validation_metrics,
        }
        history.append(epoch_metrics)

        print(
            f"Epoch {epoch:03d}/{EPOCHS} | "
            f"train_loss={train_metrics['train_loss']:.4f} | "
            f"train_acc={train_metrics['train_accuracy']:.4f} | "
            f"val_loss={validation_metrics['val_loss']:.4f} | "
            f"val_acc={validation_metrics['val_accuracy']:.4f} | "
            f"val_f1={validation_metrics['val_macro_f1']:.4f}"
        )

        current_value = epoch_metrics[MONITOR]
        if is_improved(current_value, best_value):
            best_value = current_value
            best_epoch = epoch
            best_metrics = dict(epoch_metrics)
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path,
                model,
                optimizer,
                epoch,
                best_metrics,
            )
            print(f"  Đã lưu checkpoint tốt nhất: {checkpoint_path}")
        else:
            epochs_without_improvement += 1

        # Ghi CSV sau từng epoch để không mất lịch sử nếu bị gián đoạn.
        save_history(history, history_path)

        if epochs_without_improvement >= PATIENCE:
            print(f"Early stopping: {MONITOR} không cải thiện sau {PATIENCE} epoch.")
            break

    elapsed_seconds = time.perf_counter() - start_time
    plot_training_curves(history, curves_path)
    save_summary(
        {
            "model_name": MODEL_NAME,
            "device": str(device),
            "trainable_parameters": count_trainable_parameters(model),
            "completed_epochs": len(history),
            "best_epoch": best_epoch,
            "monitor": MONITOR,
            "best_metrics": best_metrics,
            "elapsed_seconds": round(elapsed_seconds, 2),
            "checkpoint_path": str(checkpoint_path),
            "history_path": str(history_path),
            "curves_path": str(curves_path),
        },
        summary_path,
    )

    print("\nHoàn tất Training Phase.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best {MONITOR}: {best_value:.4f}")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"History: {history_path}")
    print(f"Summary: {summary_path}")
    print(f"Curves: {curves_path}")


if __name__ == "__main__":
    main()
