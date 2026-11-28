"""Ba kiến trúc CNN dùng cho thí nghiệm so sánh trên FER2013."""

import torch
from torch import nn

from config import NUM_CLASSES


class SmallEmotionCNN(nn.Module):
    """CNN ba khối tích chập để phân loại bảy cảm xúc khuôn mặt."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.3) -> None:
        super().__init__()

        # Khối 1: học các đặc trưng cơ bản như cạnh và đường nét khuôn mặt.
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        # Khối 2: học các bộ phận như mắt, miệng và lông mày.
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        # Khối 3: kết hợp đặc trưng thành biểu hiện cảm xúc cấp cao hơn.
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )
        # Gom mỗi feature map còn một giá trị, tránh tầng Dense quá lớn.
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Dropout giảm overfitting; Linear tạo bảy logits cảm xúc.
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Nhận batch [N, 1, 48, 48] và trả về logits [N, 7]."""

        features = self.block1(images)       # [N, 16, 24, 24]
        features = self.block2(features)     # [N, 32, 12, 12]
        features = self.block3(features)     # [N, 64, 6, 6]
        features = self.global_pool(features)  # [N, 64, 1, 1]
        features = torch.flatten(features, start_dim=1)  # [N, 64]
        return self.classifier(features)     # [N, 7]


class DoubleConvEmotionCNN(nn.Module):
    """CNN ba block, mỗi block có hai tầng convolution.

    Lớp cơ sở này được dùng cho Medium và Large CNN. Hai model khác nhau ở
    số channel, còn cách pooling và classifier được giữ giống nhau để việc
    so sánh tập trung vào độ sâu và độ rộng của mạng.
    """

    def __init__(
        self,
        channels: tuple[int, int, int],
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        channel1, channel2, channel3 = channels

        # Mỗi block dùng hai convolution trước khi giảm kích thước bằng pooling.
        self.block1 = self._make_block(1, channel1)
        self.block2 = self._make_block(channel1, channel2)
        self.block3 = self._make_block(channel2, channel3)

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(channel3, num_classes),
        )

    @staticmethod
    def _make_block(input_channels: int, output_channels: int) -> nn.Sequential:
        """Tạo một block gồm hai Conv-BatchNorm-ReLU và một MaxPool."""

        return nn.Sequential(
            nn.Conv2d(
                input_channels,
                output_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                output_channels,
                output_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Nhận batch [N, 1, 48, 48] và trả về logits [N, 7]."""

        features = self.block1(images)
        features = self.block2(features)
        features = self.block3(features)
        features = self.global_pool(features)
        features = torch.flatten(features, start_dim=1)
        return self.classifier(features)


class MediumEmotionCNN(DoubleConvEmotionCNN):
    """Medium CNN: sáu convolution với channels 16-32-64."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.3) -> None:
        super().__init__(
            channels=(16, 32, 64),
            num_classes=num_classes,
            dropout=dropout,
        )


class LargeEmotionCNN(DoubleConvEmotionCNN):
    """Large CNN: sáu convolution với channels 32-64-128."""

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.3) -> None:
        super().__init__(
            channels=(32, 64, 128),
            num_classes=num_classes,
            dropout=dropout,
        )


def create_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    dropout: float = 0.3,
) -> nn.Module:
    """Khởi tạo đúng kiến trúc theo MODEL_NAME trong config.py."""

    model_classes: dict[str, type[nn.Module]] = {
        "SMALL_CNN": SmallEmotionCNN,
        "MEDIUM_CNN": MediumEmotionCNN,
        "LARGE_CNN": LargeEmotionCNN,
    }
    normalized_name = model_name.upper()
    if normalized_name not in model_classes:
        supported = ", ".join(model_classes)
        raise ValueError(f"Model {model_name!r} không được hỗ trợ. Chọn: {supported}")

    return model_classes[normalized_name](
        num_classes=num_classes,
        dropout=dropout,
    )


def count_trainable_parameters(model: nn.Module) -> int:
    """Đếm số tham số được cập nhật trong quá trình huấn luyện."""

    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def main() -> None:
    """Kiểm tra shape và số tham số của cả ba kiến trúc."""

    sample_batch = torch.randn(8, 1, 48, 48)
    for model_name in ("SMALL_CNN", "MEDIUM_CNN", "LARGE_CNN"):
        model = create_model(model_name)
        output = model(sample_batch)
        print(f"{model_name}:")
        print(f"  Input shape: {tuple(sample_batch.shape)}")
        print(f"  Output shape: {tuple(output.shape)}")
        print(f"  Trainable parameters: {count_trainable_parameters(model):,}")


if __name__ == "__main__":
    main()
