"""QUY TRÌNH 3: Khám phá và trực quan hóa dữ liệu FER2013.

đọc tensor đã tiền xử lý, tính thống kê và tạo báo cáo/biểu đồ.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Chạy được trên máy không có giao diện đồ họa.

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import CLASS_NAMES, PLOTS_DIR, RESULTS_DIR, TENSOR_PATHS


Payload = dict[str, object]


def load_preprocessed_data() -> dict[str, Payload]:
    """Nạp 3 file .pt phục vụ riêng cho việc khám phá dữ liệu."""
    payloads: dict[str, Payload] = {}
    for split_name, tensor_path in TENSOR_PATHS.items():
        payloads[split_name] = torch.load(
            tensor_path, map_location="cpu", weights_only=True
        )
    return payloads


def summarize_split(payload: Payload) -> dict[str, object]:
    """Tính shape, phân phối lớp và thống kê pixel của một tập."""

    images: torch.Tensor = payload["images"]  # type: ignore[assignment]
    labels: torch.Tensor = payload["labels"]  # type: ignore[assignment]
    one_hot: torch.Tensor = payload["labels_one_hot"]  # type: ignore[assignment]
    counts = torch.bincount(labels, minlength=len(CLASS_NAMES))
    total = len(labels)

    return {
        "num_samples": total,
        "image_tensor_shape": list(images.shape),
        "label_tensor_shape": list(labels.shape),
        "one_hot_tensor_shape": list(one_hot.shape),
        "pixel_min": int(images.min()),
        "pixel_max": int(images.max()),
        "pixel_mean": round(float(images.to(torch.float32).mean()), 4),
        "pixel_std": round(float(images.to(torch.float32).std()), 4),
        "class_distribution": {
            class_name: {
                "count": int(counts[class_index]),
                "percentage": round(100.0 * int(counts[class_index]) / total, 4),
            }
            for class_index, class_name in enumerate(CLASS_NAMES)
        },
    }


def save_summary(
    payloads: dict[str, Payload], output_path: Path
) -> dict[str, dict[str, object]]:
    """Lưu thống kê của ba tập thành JSON."""

    summary = {
        split_name: summarize_split(payload)
        for split_name, payload in payloads.items()
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    return summary


def plot_class_distribution(summary: dict[str, dict[str, object]], output_path: Path) -> None:
    """Vẽ số lượng ảnh của từng cảm xúc trong ba tập."""

    split_names = list(summary)
    x_positions = np.arange(len(CLASS_NAMES))
    bar_width = 0.25
    figure, axis = plt.subplots(figsize=(13, 6))

    for split_index, split_name in enumerate(split_names):
        distribution = summary[split_name]["class_distribution"]
        counts = [distribution[name]["count"] for name in CLASS_NAMES]  # type: ignore[index]
        offset = (split_index - (len(split_names) - 1) / 2) * bar_width
        axis.bar(x_positions + offset, counts, bar_width, label=split_name.title())

    axis.set_title("Phân phối nhãn cảm xúc theo tập dữ liệu")
    axis.set_xlabel("Cảm xúc")
    axis.set_ylabel("Số lượng ảnh")
    axis.set_xticks(x_positions, CLASS_NAMES, rotation=25)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_random_samples(
    payload: Payload,
    split_name: str,
    output_path: Path,
    seed: int,
) -> None:
    images: torch.Tensor = payload["images"]  # type: ignore[assignment]
    labels: torch.Tensor = payload["labels"]  # type: ignore[assignment]

    # Seed cố định giúp kết quả trực quan có thể tái lập trong báo cáo.
    generator = torch.Generator().manual_seed(seed)
    sample_indices = torch.randperm(len(images), generator=generator)[:32]
    figure, axes = plt.subplots(4, 8, figsize=(16, 9))

    for axis, image_index in zip(axes.flat, sample_indices):
        index = int(image_index.item())
        label = int(labels[index].item())
        axis.imshow(images[index, 0].numpy(), cmap="gray", vmin=0, vmax=255)
        axis.set_title(f"{label}: {CLASS_NAMES[label]}", fontsize=9)
        axis.axis("off")

    figure.suptitle(f"{split_name}", fontsize=16)
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def plot_pixel_histogram(training_payload: Payload, output_path: Path) -> None:
    """Vẽ histogram pixel trên tối đa khoảng 2.000 ảnh training."""
    images: torch.Tensor = training_payload["images"]  # type: ignore[assignment]
    step = max(1, len(images) // 2000)
    sampled_pixels = images[::step].reshape(-1).numpy()

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(sampled_pixels, bins=64, range=(0, 255), color="#457b9d")
    axis.set_title("Phân phối cường độ pixel của tập Training")
    axis.set_xlabel("Giá trị pixel")
    axis.set_ylabel("Tần suất")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    """Chạy toàn bộ quy trình Data Exploration."""
    payloads = load_preprocessed_data()
    summary_path = RESULTS_DIR / "data_exploration_summary.json"
    summary = save_summary(payloads, summary_path)
    plot_class_distribution(summary, PLOTS_DIR / "class_distribution.png")
    plot_random_samples(
        payloads["training"],
        "Training",
        PLOTS_DIR / "training_samples.png",
        seed=42,
    )
    plot_random_samples(
        payloads["validation"],
        "Validation",
        PLOTS_DIR / "validation_samples.png",
        seed=43,
    )
    plot_pixel_histogram(payloads["training"], PLOTS_DIR / "pixel_histogram.png")

    print("Hoàn tất quy trình Data Exploration.")
    for split_name, split_summary in summary.items():
        print(f"- {split_name}: {split_summary['num_samples']:,} mẫu")
    print(f"- Báo cáo: {summary_path}")
    print(f"- Biểu đồ: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
