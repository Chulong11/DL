# Nhận diện cảm xúc khuôn mặt với CNN (FER2013)

Mã nguồn chuẩn bị dữ liệu được chia thành ba quy trình độc lập. Mỗi file có
một mục đích chính, có thể chạy và trình bày riêng trong báo cáo.

## Cài đặt

```bash
cd /home/ndluan/baitap/DL/repo/BTL02
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## 1. Data Preprocessing

File: `src/data_preprocessing.py`

Nhiệm vụ:

- Đọc ba file CSV.
- Chuyển ảnh thành tensor `[N, 1, 48, 48]`.
- Tạo nhãn số nguyên `[N]` và one-hot `[N, 7]`.
- Lưu thành `training.pt`, `validation.pt` và `testing.pt`.

Chạy:

```bash
python3 src/data_preprocessing.py
```

Kết quả:

```text
data/processed/
├── training.pt
├── validation.pt
└── testing.pt
```

## 2. Data Loading

File: `src/data_loading.py`

Nhiệm vụ:

- Nạp file `.pt` bằng `FER2013Dataset`.
- Chuẩn hóa ảnh từ `[0, 255]` về `[0, 1]`.
- Tạo `DataLoader` theo batch.
- Cho phép chọn nhãn số nguyên hoặc one-hot.

Kiểm tra một batch training dùng nhãn số nguyên:

```bash
python3 src/data_loading.py --split training --batch-size 64
```

Kiểm tra one-hot label:

```bash
python3 src/data_loading.py --split training --batch-size 64 --one-hot
```

Trong quá trình huấn luyện với `torch.nn.CrossEntropyLoss`, nên dùng nhãn số
nguyên. One-hot được lưu để minh họa quá trình mã hóa hoặc sử dụng với hàm
loss yêu cầu target dạng phân phối.

Ví dụ dùng trong file huấn luyện:

```python
from config import TENSOR_PATHS
from data_loading import create_data_loader

train_loader = create_data_loader(
    TENSOR_PATHS["training"],
    batch_size=64,
    shuffle=True,
    target_format="index",
)
```

## 3. Data Exploration

File: `src/data_exploration.py`

Nhiệm vụ:

- Thống kê shape, miền pixel, trung bình và độ lệch chuẩn.
- Thống kê số lượng và tỷ lệ của bảy cảm xúc.
- Vẽ phân phối lớp, ảnh mẫu và histogram pixel.

Chạy:

```bash
python3 src/data_exploration.py
```

Kết quả:

```text
results/
└── data_exploration_summary.json

plots/data_exploration/
├── class_distribution.png
├── pixel_histogram.png
├── training_samples.png
└── validation_samples.png
```

## Thứ tự chạy toàn bộ quy trình

```bash
python3 src/data_preprocessing.py
python3 src/data_loading.py --split training --batch-size 64
python3 src/data_exploration.py
```

Ba bước tách biệt nhưng thống nhất qua đường dẫn và hằng số trong
`src/config.py`. Các file `.pt` hiện có vẫn tương thích với cấu trúc mới.

Pipeline giả định các CSV đầu vào đã được kiểm định và đáng tin cậy, vì vậy
không lặp lại các bước rà soát dữ liệu thiếu, nhãn sai hoặc pixel ngoài miền.
Mỗi lần chạy Data Preprocessing sẽ tạo mới và ghi đè ba file `.pt`.

## Các CNN dùng trong thí nghiệm

File `src/model.py` định nghĩa ba kiến trúc dùng chung global average pooling,
dropout và tầng phân loại 7 cảm xúc:

- `SmallEmotionCNN`: 3 convolution, channels `16 → 32 → 64`.
- `MediumEmotionCNN`: 6 convolution, channels `16 → 32 → 64`.
- `LargeEmotionCNN`: 6 convolution, channels `32 → 64 → 128`.

Hàm `create_model()` chọn kiến trúc dựa trên `MODEL_NAME` trong `config.py`.

Kiểm tra kiến trúc, shape đầu ra và số tham số:

```bash
python3 src/model.py
```

Các model nhận batch ảnh `[N, 1, 48, 48]` và trả về logits `[N, 7]`. Tầng cuối
không dùng Softmax vì quá trình huấn luyện sẽ sử dụng `CrossEntropyLoss`.

## Training phase

File `src/train.py` thực hiện Training, Validation, Early Stopping và lưu
checkpoint tốt nhất theo `MONITOR` trong `config.py`.

Chạy huấn luyện:

```bash
python3 src/train.py
```

Kết quả được tạo tại:

```text
models/
└── small_cnn_best.pt

results/training/
├── small_cnn_history.csv
└── small_cnn_summary.json

plots/training/
└── small_cnn_training_curves.png
```

File này chỉ dùng Training và Validation. Tập Testing được giữ lại cho bước
đánh giá cuối cùng trong `evaluate.py`.

## Evaluation phase

File `src/evaluate.py` nạp checkpoint tốt nhất, dự đoán toàn bộ tập Testing,
tính metric và tạo các kết quả phân tích:

```bash
python3 src/evaluate.py
```

Kết quả được lưu tại:

```text
results/evaluation/small_cnn/
├── testing_predictions.csv
├── evaluation_metrics.json
├── classification_report.csv
├── confusion_matrix.csv
├── wrong_cases.csv
└── correct_cases.csv

plots/evaluation/small_cnn/
├── class_distribution.png
├── evaluation_samples.png
├── confusion_matrix.png
├── confusion_matrix_normalized.png
├── wrong_cases.png
├── correct_cases.png
└── final_conv_filters.png
```

`testing_predictions.csv` chứa nhãn thật, nhãn dự đoán, confidence và xác
suất của bảy cảm xúc cho từng ảnh. Model chỉ chạy inference một lần; tất cả
metric và biểu đồ dùng chung kết quả của lần inference đó.

Tên thư mục con được lấy từ tên checkpoint. Khi bổ sung `medium_cnn_best.pt`
hoặc `large_cnn_best.pt`, kết quả sẽ tự động được lưu vào `medium_cnn/` hoặc
`large_cnn/` và không ghi đè kết quả của `small_cnn/`.

## So sánh Training và Testing

File `src/compare_models.py` đánh giá cùng checkpoint trên Training và Testing
ở chế độ `eval()`, không augmentation. Chương trình vẽ Accuracy và Loss theo
epoch giống bố cục demo report, chỉ gồm hai đường Training và Validation:

```bash
python3 src/compare_models.py
```

Kết quả:

```text
results/comparison/
├── small_cnn_train_test.csv
├── medium_cnn_train_test.csv
├── large_cnn_train_test.csv
└── model_comparison.csv

plots/comparison/
├── small_cnn_learning_curves.png
├── medium_cnn_learning_curves.png
├── large_cnn_learning_curves.png
└── all_models_learning_curves.png
```
