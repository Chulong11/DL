# Nhận diện cảm xúc khuôn mặt với CNN trên FER2013

Đồ án xây dựng một pipeline PyTorch hoàn chỉnh để nhận diện 7 cảm xúc khuôn
mặt từ ảnh xám FER2013 kích thước `48 × 48`. Pipeline bao gồm chuẩn bị dữ
liệu, khám phá dữ liệu, augmentation, huấn luyện, đánh giá và so sánh ba kiến
trúc CNN có độ phức tạp tăng dần.

Ba model được thực nghiệm:

- `SMALL_CNN`: baseline nhỏ, ưu tiên tốc độ.
- `MEDIUM_CNN`: tăng chiều sâu so với baseline.
- `LARGE_CNN`: tăng cả chiều sâu và số feature maps.

## 1. Dataset

Nguồn dữ liệu chính là `data/icml_face_data.csv`. Cột `Usage` của FER2013
được dùng để tạo ba tập chuẩn:

| Tập | Usage gốc | Số ảnh | Mục đích |
|---|---|---:|---|
| Training | `Training` | 28.709 | Cập nhật trọng số model |
| Validation | `PublicTest` | 3.589 | Checkpoint và early stopping |
| Testing | `PrivateTest` | 3.589 | Đánh giá cuối cùng |

Ánh xạ nhãn:

| Label | Emotion |
|---:|---|
| 0 | Angry |
| 1 | Disgust |
| 2 | Fear |
| 3 | Happy |
| 4 | Sad |
| 5 | Surprise |
| 6 | Neutral |

Testing không được sử dụng để cập nhật model hoặc lựa chọn checkpoint.

## 2. Pipeline tổng quát

```text
icml_face_data.csv
        ↓
Chia Training / PublicTest / PrivateTest
        ↓
Data Preprocessing → PyTorch tensors (.pt)
        ↓
Data Loading + Data Exploration
        ↓
Data Augmentation (chỉ Training)
        ↓
Training + Validation + Early Stopping
        ↓
Checkpoint tốt nhất
        ↓
Evaluation trên Testing
        ↓
Comparison: Small / Medium / Large CNN
```

## 3. Cấu trúc dự án

```text
BTL02/
├── data/
│   ├── icml_face_data.csv
│   ├── training/training.csv
│   ├── publicTest/public_test.csv
│   ├── privateTest/private_test.csv
│   └── processed/
│       ├── training.pt
│       ├── validation.pt
│       └── testing.pt
├── models/
│   ├── small_cnn_best.pt
│   ├── medium_cnn_best.pt
│   └── large_cnn_best.pt
├── plots/
│   ├── data_exploration/
│   ├── data_augmentation/
│   ├── training/
│   ├── evaluation/
│   └── comparison/
├── results/
│   ├── training/
│   ├── evaluation/
│   └── comparison/
├── src/
│   ├── config.py
│   ├── prepare_data.py
│   ├── data_preprocessing.py
│   ├── data_loading.py
│   ├── data_exploration.py
│   ├── data_augmentation.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── compare_models.py
├── requirements.txt
└── README.md
```

## 4. Cài đặt môi trường

Dự án đã được thực nghiệm trong Miniconda `base`:

```bash
conda activate base
cd /home/ndluan/baitap/DL/repo/BTL02
python -m pip install -r requirements.txt
```

Kiểm tra PyTorch và CUDA:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

Các lần huấn luyện hiện tại được thực hiện trên CPU. Nếu CUDA khả dụng,
`train.py` và `evaluate.py` sẽ tự động sử dụng GPU.

## 5. Cấu hình thực nghiệm

Các tham số được quản lý tập trung trong `src/config.py`:

```python
MODEL_NAME = "LARGE_CNN"  # SMALL_CNN, MEDIUM_CNN hoặc LARGE_CNN
DROPOUT = 0.3
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 0.001
LOSS_FUNCTION = "cross_entropy"
OPTIMIZER = "adam"
PATIENCE = 10
MONITOR = "val_loss"
SEED = 42
USE_AUGMENTATION = True
NUM_WORKERS = 0
```

`EPOCHS` là số epoch tối đa. Training có thể dừng sớm nếu `val_loss` không
cải thiện trong 10 epoch liên tiếp.

## 6. Data Processing

### 6.1. Chia dữ liệu

Chỉ cần chạy lại bước này khi bắt đầu từ `icml_face_data.csv`:

```bash
python src/prepare_data.py
```

Nếu ba CSV đầu ra đã tồn tại và cần tạo lại:

```bash
python src/prepare_data.py --overwrite
```

### 6.2. Data Preprocessing

`data_preprocessing.py` đọc ba CSV, chuyển ảnh thành tensor
`[N, 1, 48, 48]`, tạo nhãn số nguyên và one-hot rồi lưu `.pt`:

```bash
python src/data_preprocessing.py
```

Kết quả:

```text
data/processed/
├── training.pt
├── validation.pt
└── testing.pt
```

Mỗi lần chạy sẽ tạo mới và ghi đè ba file `.pt`.

### 6.3. Data Loading

`FER2013Dataset` chuyển ảnh từ `uint8` sang `float32` và chuẩn hóa pixel về
`[0, 1]`. Kiểm tra một batch:

```bash
python src/data_loading.py --split training --batch-size 64
```

Kiểm tra nhãn one-hot:

```bash
python src/data_loading.py --split training --batch-size 64 --one-hot
```

Training dùng nhãn số nguyên vì `CrossEntropyLoss` nhận class index, không
cần one-hot.

### 6.4. Data Exploration

```bash
python src/data_exploration.py
```

Đầu ra chính:

```text
results/data_exploration_summary.json
plots/data_exploration/class_distribution.png
plots/data_exploration/pixel_histogram.png
plots/data_exploration/training_samples.png
plots/data_exploration/validation_samples.png
```

## 7. Data Augmentation

Training sử dụng:

- Lật ngang với xác suất 50%.
- Xoay tối đa 10 độ.
- Dịch ngang/dọc tối đa 10%.
- Zoom trong khoảng 90–110%.

Validation và Testing không augmentation. Tạo hình minh họa:

```bash
python src/data_augmentation.py
```

Kết quả:

```text
plots/data_augmentation/augmentation_samples.png
```

## 8. Các kiến trúc CNN

`src/model.py` định nghĩa ba model và hàm `create_model()`:

| Model | Conv layers | Channels | Trainable parameters |
|---|---:|---|---:|
| SMALL_CNN | 3 | 16 → 32 → 64 | 23.863 |
| MEDIUM_CNN | 6 | 16 → 32 → 64 | 72.471 |
| LARGE_CNN | 6 | 32 → 64 → 128 | 287.783 |

Cả ba model sử dụng Batch Normalization, ReLU, Max Pooling, Global Average
Pooling, Dropout và Linear classifier 7 lớp. Model trả về logits, không đặt
Softmax ở tầng cuối khi training.

Kiểm tra shape và số tham số:

```bash
python src/model.py
```

## 9. Training Phase

Chọn model trong `src/config.py`, ví dụ:

```python
MODEL_NAME = "MEDIUM_CNN"
```

Sau đó chạy:

```bash
python src/train.py
```

`train.py` thực hiện:

1. Thiết lập seed và CPU/GPU.
2. Tạo Training/Validation DataLoader.
3. Chọn kiến trúc bằng `create_model()`.
4. Training và validation từng epoch.
5. Tính loss, accuracy và validation macro F1.
6. Lưu checkpoint có `val_loss` tốt nhất.
7. Early stopping và lưu lịch sử/biểu đồ.

Tên output được tạo theo `MODEL_NAME`:

```text
models/<model>_best.pt
results/training/<model>_history.csv
results/training/<model>_summary.json
plots/training/<model>_training_curves.png
```

Chạy lại cùng một model sẽ ghi đè checkpoint, history, summary và plot của
model đó. Ba checkpoint hiện tại đã được huấn luyện đầy đủ nên không cần chạy
lại nếu chỉ muốn tái tạo evaluation/comparison.

## 10. Evaluation Phase

Đặt `MODEL_NAME` trùng với checkpoint cần đánh giá rồi chạy:

```bash
python src/evaluate.py
```

Ví dụ với `MODEL_NAME = "MEDIUM_CNN"`, output nằm tại:

```text
results/evaluation/medium_cnn/
├── testing_predictions.csv
├── evaluation_metrics.json
├── classification_report.csv
├── confusion_matrix.csv
├── wrong_cases.csv
└── correct_cases.csv

plots/evaluation/medium_cnn/
├── class_distribution.png
├── evaluation_samples.png
├── confusion_matrix.png
├── confusion_matrix_normalized.png
├── wrong_cases.png
├── correct_cases.png
└── final_conv_filters.png
```

Evaluation thực hiện một lần inference trên Testing rồi tái sử dụng kết quả
cho metrics và biểu đồ. Các trường hợp đúng/sai được chọn ngẫu nhiên với seed
cố định để có thể tái lập hình trong báo cáo.

## 11. Comparison Phase

Sau khi đã có checkpoint và evaluation của cả ba model, chạy:

```bash
python src/compare_models.py
```

Script tự đọc cả ba model, không phụ thuộc `MODEL_NAME` hiện tại. Kết quả:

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

Learning curves chỉ thể hiện Training và Validation theo epoch. Testing được
đánh giá một lần bằng checkpoint tốt nhất và lưu trong bảng CSV.

## 12. Kết quả thực nghiệm

| Model | Best epoch | Train loss¹ | Train acc¹ | Val loss | Val acc | Test loss | Test acc | Test macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SMALL_CNN | 67 | 1,1490 | 56,75% | 1,1919 | 54,61% | 1,1713 | 55,39% | 45,20% |
| MEDIUM_CNN | 40 | 0,9159 | 65,66% | 1,0343 | 61,80% | 0,9965 | 62,30% | 53,95% |
| LARGE_CNN | 18 | 0,8882 | 66,84% | 1,0107 | 62,55% | 0,9718 | 64,00% | 58,46% |

¹ Training loss/accuracy được tính lại bằng checkpoint trong `eval()` và
không augmentation để so sánh công bằng với Testing.

Nhận xét:

- MEDIUM_CNN cải thiện rõ rệt so với baseline với mức tăng tham số vừa phải.
- LARGE_CNN đạt Test Accuracy và Macro F1 cao nhất.
- Mức cải thiện từ Medium lên Large nhỏ hơn mức tăng chi phí tính toán.
- MEDIUM_CNN phù hợp khi cần cân bằng hiệu năng và độ phức tạp; LARGE_CNN phù
  hợp khi ưu tiên chất lượng dự đoán.

Chi tiết đầy đủ nằm tại `results/comparison/model_comparison.csv`.

## 13. Quy trình chạy nhanh

Nếu dữ liệu `.pt` và các checkpoint đã tồn tại, chỉ cần:

```bash
conda activate base
cd /home/ndluan/baitap/DL/repo/BTL02

# Chọn model trong src/config.py trước khi evaluation
python src/evaluate.py

# Tổng hợp cả ba model
python src/compare_models.py
```

Để tái tạo toàn bộ từ dữ liệu CSV:

```bash
python src/data_preprocessing.py
python src/data_loading.py --split training --batch-size 64
python src/data_exploration.py
python src/data_augmentation.py

# Chọn MODEL_NAME rồi chạy riêng cho SMALL, MEDIUM và LARGE
python src/train.py
python src/evaluate.py

# Chạy sau khi cả ba model đã hoàn tất
python src/compare_models.py
```

## 14. Lưu ý

- Dataset và tensor `.pt` có dung lượng lớn và được loại khỏi Git bằng
  `.gitignore`.
- Không dùng Softmax trước `CrossEntropyLoss`; Softmax chỉ được dùng khi tạo
  xác suất dự đoán trong evaluation.
- Không sử dụng Testing để early stopping hoặc lựa chọn checkpoint.
- Cùng `MODEL_NAME` sẽ ghi đè kết quả cũ của model đó.
- `SEED = 42` và chế độ deterministic được dùng để tăng khả năng tái lập.
