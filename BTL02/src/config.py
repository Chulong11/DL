"""Cấu hình dùng chung cho dự án nhận diện cảm xúc FER2013."""
from pathlib import Path


# Xác định đường dẫn theo vị trí file, nhờ đó chương trình có thể chạy từ
# bất kỳ thư mục làm việc nào.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
PLOTS_DIR = PROJECT_ROOT / "plots" / "data_exploration"
RESULTS_DIR = PROJECT_ROOT / "results"

# Ba tập dữ liệu đã được tạo bởi prepare_data.py.
CSV_PATHS = {
    "training": DATA_DIR / "training" / "training.csv",
    "validation": DATA_DIR / "publicTest" / "public_test.csv",
    "testing": DATA_DIR / "privateTest" / "private_test.csv",
}

# Tên file tensor sau tiền xử lý.
TENSOR_PATHS = {
    split: PROCESSED_DIR / f"{split}.pt" for split in CSV_PATHS
}

IMAGE_HEIGHT = 48
IMAGE_WIDTH = 48
NUM_CLASSES = 7

# Thứ tự nhãn chính thức của FER2013.
CLASS_NAMES = (
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Sad",
    "Surprise",
    "Neutral",
)

# ==================================================
# TRAINING CONFIGURATION
# ==================================================

# Thông số mô hình
MODEL_NAME = "LARGE_CNN"
DROPOUT = 0.3
# Siêu tham số huấn luyện
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.001
# Hàm mất mát và thuật toán tối ưu
LOSS_FUNCTION = "cross_entropy"
OPTIMIZER = "adam"
# Cấu hình Early Stopping và Checkpoint
PATIENCE = 10
MONITOR = "val_loss"
# Cấu hình thực nghiệm
SEED = 42
USE_AUGMENTATION = True
NUM_WORKERS = 0
# Đường dẫn lưu kết quả huấn luyện
MODELS_DIR = PROJECT_ROOT / "models"
TRAINING_RESULTS_DIR = RESULTS_DIR / "training"
TRAINING_PLOTS_DIR = PROJECT_ROOT / "plots" / "training"

# Đường dẫn lưu kết quả của giai đoạn đánh giá cuối cùng.
EVALUATION_RESULTS_DIR = RESULTS_DIR / "evaluation"
EVALUATION_PLOTS_DIR = PROJECT_ROOT / "plots" / "evaluation"

# Đường dẫn lưu bảng và biểu đồ so sánh các model/tập dữ liệu.
COMPARISON_RESULTS_DIR = RESULTS_DIR / "comparison"
COMPARISON_PLOTS_DIR = PROJECT_ROOT / "plots" / "comparison"
