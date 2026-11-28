"""QUY TRÌNH 2: Nạp dữ liệu FER2013 bằng Dataset và DataLoader.

đọc file .pt, chuẩn hóa ảnh, cung cấp
Dataset/DataLoader và kiểm tra một batch khi được chạy trực tiếp.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Literal

import torch
from torch.utils.data import DataLoader, Dataset

from config import TENSOR_PATHS


TargetFormat = Literal["index", "one_hot"]


class FER2013Dataset(Dataset):
    """Dataset trả về từng ảnh FER2013 và nhãn tương ứng."""
    def __init__(
        self,
        tensor_path: Path,
        target_format: TargetFormat = "index",
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        payload = torch.load(tensor_path, map_location="cpu", weights_only=True)
        self.images: torch.Tensor = payload["images"]
        self.labels: torch.Tensor = payload["labels"]
        self.labels_one_hot: torch.Tensor = payload["labels_one_hot"]
        self.target_format = target_format
        self.transform = transform

    def __len__(self) -> int:
        """Trả về số mẫu trong Dataset."""
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Lấy một ảnh đã chuẩn hóa và nhãn của ảnh đó."""
        # Chỉ đổi ảnh đang lấy sang float32 để không tăng RAM toàn tập.
        image = self.images[index].to(torch.float32).div(255.0)
        if self.transform is not None:
            image = self.transform(image)
        target = (
            self.labels_one_hot[index]
            if self.target_format == "one_hot"
            else self.labels[index]
        )
        return image, target


def create_data_loader(
    tensor_path: Path,
    batch_size: int = 64,
    shuffle: bool = False,
    target_format: TargetFormat = "index",
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    num_workers: int = 0,
) -> DataLoader:
    """Đóng gói FER2013Dataset thành DataLoader theo batch."""

    dataset = FER2013Dataset(
        tensor_path=tensor_path,
        target_format=target_format,
        transform=transform,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def parse_arguments() -> argparse.Namespace:
    """Đọc cấu hình cho lần kiểm tra DataLoader."""

    parser = argparse.ArgumentParser(
        description="Nạp thử một batch từ dữ liệu FER2013 đã tiền xử lý."
    )
    parser.add_argument(
        "--split",
        choices=tuple(TENSOR_PATHS),
        default="training",
        help="Tập dữ liệu cần kiểm tra.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--one-hot",
        action="store_true",
        help="Trả về nhãn one-hot thay vì nhãn số nguyên.",
    )
    return parser.parse_args()


def main() -> None:
    """Tạo DataLoader, lấy một batch và in thông tin kiểm tra."""

    arguments = parse_arguments()
    target_format: TargetFormat = "one_hot" if arguments.one_hot else "index"
    loader = create_data_loader(
        TENSOR_PATHS[arguments.split],
        batch_size=arguments.batch_size,
        shuffle=arguments.split == "training",
        target_format=target_format,
    )
    images, targets = next(iter(loader))

    print(f"Split: {arguments.split}")
    print(f"Số mẫu: {len(loader.dataset):,}")
    print(f"Số batch: {len(loader):,}")
    print(f"Image batch: shape={tuple(images.shape)}, dtype={images.dtype}")
    print(f"Target batch: shape={tuple(targets.shape)}, dtype={targets.dtype}")
    print(f"Khoảng pixel sau chuẩn hóa: [{images.min():.4f}, {images.max():.4f}]")


if __name__ == "__main__":
    main()
