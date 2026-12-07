# Predicting Credit Card Fraud

Dự án bài tập lớn môn Học máy xây dựng, đánh giá và so sánh các mô hình Machine
Learning/Deep Learning cho bài toán dự đoán xác suất `is_fraud` trên Kaggle
Playground Series S6E11.

Repository hiện có data audit, notebook EDA, validation protocol, ML/DL training
và inference pipelines, tests và experiment metadata. So sánh thực tế và quyết
định model cuối gần nhất được ghi tại
[`experiments/comparison/summary.md`](experiments/comparison/summary.md);
baseline tích hợp ML/DL được ghi tại
[`docs/03_MODEL_COMPARISON.md`](docs/03_MODEL_COMPARISON.md). Model checkpoints,
serialized ML pipelines và submissions là generated artifacts bị `.gitignore`
loại khỏi Git; cần có các artifact tương ứng trong workspace để chạy inference.

## Tái tạo submission Optimal V6/V7 từ artifact đã lưu

Từ thư mục gốc, dùng entry point chỉ đọc prediction NPZ và manifest; chọn thư mục đầu ra mới, tách khỏi `outputs/submissions/`:

```powershell
python -m scripts.rebuild_final_submissions --version v6 --output-dir outputs/rebuilt_fin03
python -m scripts.rebuild_final_submissions --version v7 --output-dir outputs/rebuilt_fin03
```

Lệnh kiểm tra checksum dependency và CSV dựng lại trước khi ghi, không train hoặc thay submission gốc. [Bản đồ source và dependency chain](docs/06_SOURCE_STRUCTURE.md) phân biệt pipeline chính với script thực nghiệm.

## Dữ liệu

Các tệp dữ liệu hiện có được giữ nguyên tại:

- `datasets/raw/train.csv`
- `datasets/raw/test.csv`
- `datasets/raw/sample_submission.csv`


## Cấu trúc repository

```text
.
├── configs/                  # Cấu hình ML và các run DL
├── datasets/
│   ├── raw/                  # Các CSV gốc, chỉ đọc
│   │   ├── train.csv
│   │   ├── test.csv
│   │   └── sample_submission.csv
│   └── processed/            # Dữ liệu sinh ra sau nếu thực sự cần
├── docs/                     # Tài liệu dự án
├── experiments/
│   ├── ml/                    # Kết quả, manifests ML
│   ├── dl/                    # Config, metrics và validation predictions DL
│   └── comparison/            # Bảng so sánh và quyết định INT-02
├── notebooks/                # Notebook khảo sát và thử nghiệm có kiểm soát
├── outputs/
│   ├── models/               # Model và checkpoint sinh tự động
│   ├── figures/              # Biểu đồ sinh tự động
│   ├── logs/                 # Log chạy sinh tự động
│   └── submissions/          # Các submission.csv sinh tự động
├── src/
│   ├── __init__.py
│   ├── data/                 # Đọc dữ liệu, split và preprocessing
│   ├── models/               # ML feature engineering và MLP
│   ├── training/             # ML/DL training workflows
│   ├── evaluation/           # Validation metrics
│   └── prediction/           # ML/DL inference, ensemble và submission checks
├── tests/                    # Kiểm thử tự động
├── .gitignore                # Quy tắc loại trừ tệp cục bộ/sinh tự động
├── README.md                 # Tổng quan và hướng dẫn sử dụng dự án
├── requirements.txt          # Dependency nền tảng
└── roadmap.md                # Kế hoạch dự án, giữ tại thư mục gốc
```

## Thiết lập môi trường

Khuyến nghị Python 3.10 trở lên. Từ thư mục gốc của repository:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Trên macOS/Linux, kích hoạt môi trường bằng:

```bash
source .venv/bin/activate
```

Lệnh cài đặt chỉ là hướng dẫn; giai đoạn khởi tạo này không tự động cài bất kỳ
thư viện nào.

## Quy trình và kiểm thử

1. Dùng `docs/02_VALIDATION_PROTOCOL.md` và artifact validation IDs làm nguồn sự thật
   cho split, feature contract và metric.
2. Chạy ML theo config bằng `python -m src.training.train_ml --model all`.
   Mỗi lần chạy sinh run IDs mới, model artifacts, validation/test predictions và
   manifests; không tái sử dụng tên run cũ.
3. Với submission DL, chỉ dùng checkpoint, preprocessor và config cùng một `run_id`;
   inference CLI hỗ trợ `--checkpoint`, `--preprocessor`, `--config` và `--output`.
4. Chạy tests. Nếu môi trường Windows không cho pytest quét temp mặc định, dùng
   thư mục tạm bị ignore trong workspace:

   ```powershell
   New-Item -ItemType Directory -Force tmp\pytest | Out-Null
   python -m pytest -q --basetemp tmp\pytest
   ```
5. Đối chiếu validation predictions theo ID, label và `split_id`; xem
   [`docs/03_MODEL_COMPARISON.md`](docs/03_MODEL_COMPARISON.md) trước khi chọn model.
6. Inference chỉ tạo CSV riêng tại đường dẫn `--output`; kiểm tra lại với
   `sample_submission.csv`. Không upload Kaggle tự động.

## Nguyên tắc làm việc

- Không chỉnh sửa dữ liệu gốc; mọi sản phẩm trung gian phải được tái tạo bằng mã.
- Không commit dữ liệu lớn, checkpoint, hình vẽ hoặc submission sinh tự động.
- Không lưu khóa API, token, thông tin đăng nhập hoặc cấu hình bí mật trong Git.
- Mọi quyết định về thuật toán, validation và metric phải được đưa ra sau bước
  khảo sát dữ liệu và được ghi nhận trong tài liệu/thực nghiệm.

