# AI-Based Lung Disease Classification from Chest X-ray Images

Phân loại bệnh phổi từ ảnh X-quang ngực bằng deep learning (PyTorch). Dự án giải bài toán **multi-label classification**: một ảnh có thể chứa đồng thời nhiều bệnh.

Dựa trên bộ dữ liệu [NIH ChestX-ray8 (CXR8)](https://nihcc.app.box.com/v/ChestXray-NIHCC).

## Mục tiêu

Huấn luyện mô hình CNN để dự đoán các bất thường trên ảnh X-quang ngực, gồm **15 nhãn**:

| Nhãn | Mô tả ngắn |
|------|------------|
| Atelectasis | Xẹp phổi |
| Cardiomegaly | Tim to |
| Consolidation | Đông đặc |
| Edema | Phù phổi |
| Effusion | Tràn dịch |
| Emphysema | Khí phế thũng |
| Fibrosis | Xơ hóa |
| Hernia | Thoát vị |
| Infiltration | Thâm nhiễm |
| Mass | Khối |
| Nodule | Nốt |
| Pleural_Thickening | Dày màng phổi |
| Pneumonia | Viêm phổi |
| Pneumothorax | Tràn khí màng phổi |
| No Finding | Không phát hiện bất thường |

## Tính năng chính

- Phân tích và cân bằng dữ liệu (giảm mẫu `No Finding`, xử lý mất cân bằng lớp)
- Huấn luyện 2 kiến trúc: **DenseNet-121** và **EfficientNet-B3** (transfer learning ImageNet)
- Đánh giá bằng F1-score (macro) và classification report
- Dự đoán ảnh X-quang mới
- Trực quan hóa vùng mô hình chú ý bằng **Grad-CAM**

## Cấu trúc dự án

```
.
├── dataprocessing/dataprocessing/
│   ├── data_analyses_44999.ipynb   # Phân tích & cân bằng metadata
│   ├── check_map.ipynb             # Kiểm tra mapping ảnh–nhãn
│   └── data/
│       ├── Data_Entry_2017_v2020.csv
│       └── final_balanced_metadata_42999.csv
├── create/create/
│   ├── train_DenseNet121_5bodataset.ipynb
│   └── efficientnet_b3_fulldataset___1.ipynb
└── run/run/
    ├── run main.ipynb              # Pipeline chạy chính (EfficientNet)
    ├── run_of_me.ipynb             # Đánh giá, dự đoán, Grad-CAM
    └── weight/
        └── densenet_121.pth        # Trọng số DenseNet đã huấn luyện
```

## Yêu cầu

### Phần mềm

- Python 3.10+
- Google Colab (khuyến nghị, GPU) **hoặc** máy local có GPU
- Các thư viện chính:

```bash
pip install torch torchvision pandas numpy scikit-learn matplotlib tqdm pillow opencv-python
```

### Dữ liệu

1. Tải ảnh ChestX-ray từ [NIH ChestX-ray8](https://nihcc.app.box.com/v/ChestXray-NIHCC) (các file `images_001` … `images_012`).
2. Metadata gốc: `Data_Entry_2017_v2020.csv` (đã có trong `dataprocessing/dataprocessing/data/`).
3. Metadata đã cân bằng sẵn: `final_balanced_metadata_42999.csv` (~42.999 ảnh).

> Ảnh gốc không nằm trong repository (dung lượng lớn). Bạn cần tự tải và cập nhật đường dẫn trong notebook.

## Cách chạy

Các notebook được viết chủ yếu cho **Google Colab**. Trước khi chạy, mở notebook và **sửa đường dẫn** ảnh / CSV / weight cho đúng máy hoặc Drive của bạn.

### 1. Tiền xử lý dữ liệu

Mở:

```
dataprocessing/dataprocessing/data_analyses_44999.ipynb
```

Các bước chính:

1. Mount Google Drive (nếu dùng Colab).
2. Lọc metadata theo danh sách ảnh có sẵn.
3. Phân tích phân bố nhãn và độ mất cân bằng.
4. Tạo bộ dữ liệu cân bằng (ví dụ giảm `No Finding` xuống ~7000 mẫu) → `final_balanced_metadata_42999.csv`.

Có thể dùng thêm `check_map.ipynb` để kiểm tra ánh xạ ảnh–nhãn.

### 2. Huấn luyện mô hình

#### DenseNet-121

```
create/create/train_DenseNet121_5bodataset.ipynb
```

- Pretrained ImageNet → fine-tune classifier cho 15 lớp
- Loss: `BCEWithLogitsLoss`
- Batch size: 32, Epochs: 20
- Split train / val / test ≈ 80% / 10% / 10%

#### EfficientNet-B3

```
create/create/efficientnet_b3_fulldataset___1.ipynb
```

- Pretrained ImageNet
- Hỗ trợ `pos_weight` và tăng cường dữ liệu mạnh hơn cho lớp hiếm
- Batch size: 32, Epochs: 20

**Cập nhật trước khi train:**

```python
LOCAL_IMAGE_FOLDER = "đường/dẫn/tới/thư/mục/ảnh"
OUTPUT_FILE = "đường/dẫn/tới/final_balanced_metadata_42999.csv"
```

Model tốt nhất được lưu dưới dạng file `.pth`.

### 3. Chạy inference / demo

Mở:

```
run/run/run_of_me.ipynb
```

hoặc

```
run/run/run main.ipynb
```

Các bước:

1. Mount Drive / cài thư viện.
2. Load metadata và tạo `label_map` (15 nhãn).
3. Load model + weight (ví dụ `run/run/weight/densenet_121.pth`).
4. Đánh giá trên tập test (loss, F1, classification report).
5. Dự đoán một ảnh mới bằng `predict_image(...)`.
6. Xem Grad-CAM để hiểu vùng model tập trung.

Ví dụ gọi dự đoán (trong notebook):

```python
predict_image(model, "path/to/your_xray.jpg", ALL_LABELS, threshold=0.5)
```

## Cấu hình đường dẫn (quan trọng)

Notebooks dùng đường dẫn cứng theo môi trường lúc phát triển (Google Drive / máy local). Hãy tìm và sửa các biến tương tự:

| Biến | Ý nghĩa |
|------|---------|
| `LOCAL_IMAGE_FOLDER` | Thư mục chứa ảnh `.png` |
| `ALL_CSV_FILE` / `OUTPUT_FILE` | File metadata CSV |
| `MODEL_SAVE_PATH` | Nơi lưu / load weight `.pth` |

Ví dụ cấu hình local:

```python
LOCAL_IMAGE_FOLDER = r"D:\data"
OUTPUT_FILE = r"dataprocessing\dataprocessing\data\final_balanced_metadata_42999.csv"
MODEL_SAVE_PATH = r"run\run\weight\densenet_121.pth"
```

## Pipeline tổng quát

```text
Ảnh CXR8 + Data_Entry CSV
        │
        ▼
  Phân tích & cân bằng dữ liệu
        │
        ▼
  Train DenseNet-121 / EfficientNet-B3
        │
        ▼
  Đánh giá (F1) → Dự đoán ảnh mới → Grad-CAM
```

## Ghi chú kỹ thuật

- Bài toán **multi-label**: nhãn được mã hóa one-hot multi-hot từ cột `Finding Labels` (các nhãn cách nhau bởi `|`).
- Metric chính: **F1-score macro**.
- Khuyến nghị chạy trên GPU; CPU chạy được nhưng rất chậm.
- DenseNet-121 trong notebook huấn luyện báo cáo Test F1 macro khoảng **0.70** (trên cấu hình tương ứng lúc train).

## Disclaimer

Dự án mang tính nghiên cứu / học thuật. Kết quả mô hình **không thay thế** chẩn đoán của bác sĩ chuyên khoa.
