BẢN CHUYỂN ĐỔI PYTORCH

## Cài đặt và chạy notebook

Từ thư mục gốc dự án, cài các thư viện vào đúng môi trường Python/kernel sẽ chạy notebook:

```powershell
python -m pip install -r examples/requirements.txt
```
## Nếu chạy trên vscode gặp lỗi hãy tạo môi trường cho thư mục tải lại
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

## VSCODE chọn môi trường
bấm bên gốc trên bên trái để chọn Select kernel + Create Python Environment ở dòng đầu tiên.
1. Chọn Venv.
2. Khi VS Code hỏi dùng Python nào để tạo môi trường, chọn Python 3.14.7 — Recommended có dấu "sao". 

Trong VS Code, chọn kernel của môi trường vừa cài, sau đó mở notebook và chạy các ô từ trên xuống. Nếu vừa cài hoặc cập nhật thư viện, hãy khởi động lại kernel trước khi chạy lại. Các notebook dùng PyTorch (`torch.nn`, `torch.optim`) và có các hàm huấn luyện hỗ trợ nhúng sẵn.

## Chạy trên Google Colab

1. Tải notebook lên Colab hoặc mở bản đặt trong Google Drive.
2. Chọn **Runtime > Change runtime type > T4 GPU** (nếu tùy chọn GPU khả dụng), rồi chạy `import torch; print(torch.cuda.is_available())` để xác nhận GPU. Nếu kết quả là `False`, notebook vẫn chạy được trên CPU nhưng sẽ chậm hơn.
3. Notebook cần các tệp dữ liệu thì phải tải chúng lên phiên Colab hoặc mount Google Drive và sửa đường dẫn trong notebook cho khớp. Tệp dữ liệu không tự có trong runtime Colab.
4. Chạy các ô theo thứ tự. Colab thường đã có PyTorch; chỉ cài thêm gói nếu notebook báo thiếu, rồi khởi động lại runtime khi được yêu cầu.

## Dữ liệu và yêu cầu riêng từng bài

- MNIST được tải tự động qua `torchvision`.
- WIKI và FER2013 cần các tệp NPY/CSV được nêu trong notebook gốc
- `4. Training Utilities/2_Human_Gender_CNN.ipynb` cần tải bộ dữ liệu từ liên kết trong notebook.
- SegNet và bài phát hiện xe dùng ZIP dữ liệu đi kèm; giải nén nếu thư mục dữ liệu chưa tồn tại.
## Huấn luyện và báo cáo kết quả

- Một số notebook có giới hạn epoch rất lớn nhưng dùng EarlyStopping; số epoch thực chạy phụ thuộc validation loss. Ghi lại số epoch thực tế, thời gian chạy, thiết bị (CPU/GPU), loss và accuracy thực đo.
- Nếu hết bộ nhớ GPU (OOM), giảm `batch_size` (ví dụ 128 xuống 64 hoặc 32). Giảm batch size không làm giảm số epoch và có thể khiến mỗi epoch chậm hơn. Muốn giới hạn thời gian thử nghiệm, giảm `epochs`; giữ scheduler patience thấp hơn early-stopping patience để scheduler có cơ hội giảm learning rate.
- Với Human Gender CNN, lịch sử được lưu trong `history`; checkpoint và log TensorBoard được tạo khi huấn luyện chạy thành công. Kết quả/ảnh có sẵn trong notebook là minh họa từ tài liệu gốc, không phải kết quả của lần chạy hiện tại.
- Thời gian GTX 1080 và accuracy trong Markdown là số liệu tham khảo của bản gốc, không đảm bảo lặp lại trên Colab hoặc bộ chia dữ liệu khác.
- Không chuyển trọng số Keras cũ. Kết quả PyTorch có thể khác do khởi tạo, augmentation và khác biệt framework.

## Thành phần

Bản chuyển đổi giữ cấu trúc 13 notebook (246 cell). `requirements.txt` chứa thư viện dùng trực tiếp và một số dependency thường bị thiếu của TensorBoard, scikit-learn và Matplotlib. PyTorch/CUDA có thể phụ thuộc hệ điều hành và phần cứng; với GPU NVIDIA, kiểm tra `torch.cuda.is_available()` sau khi chọn/cài đúng bản PyTorch.
