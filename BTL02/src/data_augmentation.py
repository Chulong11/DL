"""Định nghĩa Data Augmentation cho ảnh FER2013."""
import torch
import matplotlib.pyplot as plt

from config import TENSOR_PATHS, PLOTS_DIR, CLASS_NAMES

from torchvision import transforms
from torchvision.transforms import InterpolationMode


def get_training_transform() -> transforms.Compose:
    """Các phép biến đổi dành riêng cho tập Training."""

    return transforms.Compose([
        # Lật ngang với xác suất 50%
        transforms.RandomHorizontalFlip(p=0.5),
        # Xoay, dịch chuyển và thay đổi tỷ lệ ảnh
        transforms.RandomAffine(
            degrees=10,
            translate=(0.1, 0.1),
            scale=(0.9, 1.1),
            interpolation=InterpolationMode.BILINEAR,
            fill=0,
        ),
    ])

def get_evaluation_transform() -> transforms.Compose:
    """Giữ nguyên ảnh Validation/Testing để đánh giá nhất quán."""
    # Compose rỗng trả về ảnh ban đầu mà không tạo biến đổi ngẫu nhiên.
    return transforms.Compose([])

def get_data_transforms() -> dict[str, transforms.Compose]:
    """Tạo transform tương ứng cho ba tập dữ liệu."""
    evaluation_transform = get_evaluation_transform()
    return {
        "training": get_training_transform(),
        "validation": evaluation_transform,
        "testing": evaluation_transform,
    }

""" DEMO """
def plot_augmentation_samples():
    """Hiển thị ảnh gốc và ảnh sau Data Augmentation."""

    # Nạp tập Training
    payload = torch.load(
        TENSOR_PATHS["training"],
        map_location="cpu",
        weights_only=True
    )
    images = payload["images"]
    labels = payload["labels"]
    transform = get_training_transform()
    # Chọn ngẫu nhiên 8 ảnh
    indices = torch.randperm(len(images))[:8]
    fig, axes = plt.subplots(4, 8, figsize=(16, 8))
    for col, index in enumerate(indices):
        # Chuẩn hóa ảnh về [0, 1]
        image = images[index].float() / 255.0
        label = labels[index].item()
        # Hiển thị ảnh gốc
        axes[0, col].imshow(image.squeeze(), cmap="gray",
                           vmin=0, vmax=1)
        axes[0, col].set_title(CLASS_NAMES[label])
        axes[0, col].axis("off")
        # Tạo 3 biến thể từ mỗi ảnh gốc
        for row in range(1, 4):
            augmented = transform(image)
            axes[row, col].imshow(
                augmented.squeeze(),
                cmap="gray",
                vmin=0,
                vmax=1
            )
            axes[row, col].axis("off")
    fig.suptitle("Data Augmentation Samples")
    output_dir = PLOTS_DIR.parent / "data_augmentation"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "augmentation_samples.png"
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Đã lưu hình ảnh: {output_path}")

def main():
    torch.manual_seed(42)
    plot_augmentation_samples()


if __name__ == "__main__":
    main()