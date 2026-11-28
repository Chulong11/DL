"""QUY TRÌNH 1: Tiền xử lý dữ liệu FER2013 đã được kiểm định.
1. Đọc ba file CSV đã chia.
2. Chuyển ảnh, nhãn số nguyên và nhãn one-hot thành PyTorch tensor.
3. Lưu mỗi tập thành một file .pt.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional

from config import (
    CSV_PATHS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    NUM_CLASSES,
    TENSOR_PATHS,
)


def load_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Đọc CSV đáng tin cậy và chuyển dữ liệu sang NumPy."""

    # Chỉ nạp hai cột cần dùng cho mô hình.
    frame = pd.read_csv(csv_path, usecols=["emotion", "pixels"])
    labels = frame["emotion"].to_numpy(dtype=np.int64)

    # Chuyển từng chuỗi pixel thành vector uint8 rồi ghép thành một mảng.
    flat_images = np.stack(
        frame["pixels"].map(
            lambda pixel_string: np.fromstring(
                pixel_string, dtype=np.uint8, sep=" "
            )
        )
    )
    # Conv2d của PyTorch nhận ảnh theo thứ tự [N, C, H, W].
    images = flat_images.reshape(-1, 1, IMAGE_HEIGHT, IMAGE_WIDTH)
    return images, labels


def convert_to_tensors(
    images: np.ndarray,
    labels: np.ndarray,
) -> dict[str, object]:
    """Chuyển NumPy sang tensor và tạo biểu diễn one-hot cho nhãn."""

    image_tensor = torch.from_numpy(images)  # uint8, [N, 1, 48, 48]
    label_tensor = torch.from_numpy(labels)  # int64, [N]

    # Ví dụ nhãn Happy = 3 trở thành [0, 0, 0, 1, 0, 0, 0].
    one_hot_tensor = functional.one_hot(
        label_tensor, num_classes=NUM_CLASSES
    ).to(torch.float32)

    return {
        "images": image_tensor,
        "labels": label_tensor,
        "labels_one_hot": one_hot_tensor,
        "image_shape": (1, IMAGE_HEIGHT, IMAGE_WIDTH),
        "num_classes": NUM_CLASSES,
    }


def preprocess_split(csv_path: Path, output_path: Path) -> int:
    """Tiền xử lý một tập và lưu kết quả vào file .pt."""

    images, labels = load_csv(csv_path)
    payload = convert_to_tensors(images, labels)
    payload["source"] = str(csv_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    return len(labels)


def main() -> None:
    """Chạy tuần tự tiền xử lý Training, Validation và Testing."""

    for split_name, csv_path in CSV_PATHS.items():
        output_path = TENSOR_PATHS[split_name]
        print(f"Đang tiền xử lý {split_name}: {csv_path}")
        sample_count = preprocess_split(csv_path, output_path)
        print(f"  Đã lưu {sample_count:,} mẫu -> {output_path}")

    print("Hoàn tất quy trình Data Preprocessing.")


if __name__ == "__main__":
    main()
