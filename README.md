# Dự đoán gian lận giao dịch thẻ tín dụng

Dự án môn Học máy dự đoán `is_fraud` cho Kaggle Playground Series S6E11. Nhóm triển khai hai giai đoạn: (1) khảo sát dữ liệu, xây dựng và so sánh ML, DL, ensemble cơ sở; (2) thử nghiệm Optimal V1–V7. Metric chính là ROC-AUC. OOF và holdout là đánh giá nội bộ; Public và Private là điểm trên hai phần test ẩn của Kaggle. Cột `is_fraud` trong submission nhận giá trị trong `[0, 1]`: model đơn lẻ thường xuất xác suất dự đoán, còn rank blend xuất *prediction score*. Với ROC-AUC, score chủ yếu cần bảo toàn thứ tự xếp hạng; rank score không mặc nhiên là xác suất đã hiệu chuẩn. Không diễn giải giá trị `0,8` của rank score là rủi ro gian lận 80%.

Trong 12 submission đã ghi nhận, **Optimal V6 có Private ROC-AUC cao nhất 0,94746** và **Optimal V7 có Public ROC-AUC cao nhất 0,95024**. Hai phiên bản dùng refit full-data nên không có holdout/OOF trung thực mới cho chính CSV cuối. Bảng đầy đủ và ảnh minh chứng nằm tại [kết quả Kaggle](docs/06_KAGGLE_RESULTS.md).

## Tài liệu

| Giai đoạn | Tài liệu |
|---|---|
| Mô hình cơ sở | [Phân tích dữ liệu](docs/01_DATA_ANALYSIS.md), [giao thức đánh giá](docs/02_VALIDATION_PROTOCOL.md), [triển khai mô hình](docs/03_MODEL_IMPLEMENTATION.md), [đánh giá mô hình](docs/04_MODEL_EVALUATION.md) |
| Nghiên cứu cải tiến | [Optimal V1–V7](docs/05_MODEL_OPTIMIZATION.md), [điểm Kaggle](docs/06_KAGGLE_RESULTS.md), [tái tạo submission](docs/07_REPRODUCIBILITY.md) |

`experiments/` giữ nguyên log, cấu hình, metric, CSV kết quả và manifest theo từng run. Ảnh chụp Kaggle nằm trong `docs/evidences/`.

## Cấu trúc repository

| Thư mục | Nội dung |
|---|---|
| `datasets/raw/` | `train.csv`, `test.csv`, `sample_submission.csv` |
| `notebooks/` | Notebook EDA |
| `configs/` | Cấu hình ML và các run MLP |
| `src/data/`, `src/models/` | Đọc dữ liệu, tiền xử lý, feature engineering và model |
| `src/training/`, `src/prediction/`, `src/evaluation/` | Huấn luyện, suy luận, ensemble và metric |
| `experiments/` | Kết quả và nhật ký nghiên cứu |
| `outputs/` | Model, prediction, submission và artifact bundle sinh ra |
| `tests/` | Kiểm thử dữ liệu, split, pipeline và prediction |

## Cài đặt

Môi trường đã được kiểm chứng với **Python 3.12.7** trên Windows. Từ thư mục gốc repository, cài dependency trong `requirements.txt`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Trên macOS/Linux, kích hoạt bằng `source .venv/bin/activate`. Dữ liệu gốc cần có tại `datasets/raw/`. Model và checkpoint có thể bị Git ignore; lệnh suy luận cần đúng artifact của run tương ứng.

## Chạy quy trình cơ sở

Chạy notebook EDA bằng Jupyter (đã khai báo trong `requirements.txt`):

```powershell
python -m jupyter lab
```

Trong giao diện, mở `notebooks/01_eda.ipynb`, chọn kernel của `.venv` và chạy các cell theo thứ tự. Notebook tự tìm gốc dự án khi được mở từ `notebooks/`. Giao thức chia dữ liệu cố định được mô tả tại [02_VALIDATION_PROTOCOL.md](docs/02_VALIDATION_PROTOCOL.md).

```powershell
python -m src.training.train_ml --model all --config configs/ml.yaml
python -m src.training.train_dl --config configs/dl_v2.yaml
```

Lệnh training tạo run và artifact mới. Các lệnh prediction dưới đây ghi CSV vào `outputs/submissions/`; đường dẫn sau `--output` cần mới hoặc được chọn có chủ ý để tránh ghi đè. Để tạo prediction từ model ML hoặc DL đã lưu:

```powershell
python -m src.prediction.predict_ml --config configs/ml.yaml --output outputs/submissions/ml_review.csv
python -m src.prediction.predict_dl --config experiments/dl/dl_mlp_seed42_baseline_v2/config.yaml --checkpoint outputs/models/dl_mlp_seed42_baseline_v2.pt --preprocessor experiments/dl/dl_mlp_seed42_baseline_v2/preprocessor.joblib --output outputs/submissions/dl_review.csv
```

Với DL, ba tệp config, checkpoint và preprocessor phải thuộc cùng `run_id`. Có thể chạy kiểm thử bằng `python -m pytest -q`. Trên Windows, nếu pytest không ghi được thư mục tạm mặc định, tạo `tmp/pytest` rồi dùng `python -m pytest -q --basetemp tmp/pytest`.

## Tái tạo submission V6/V7

Nếu đã có `outputs/reproducibility/v6_v7_artifact_bundle.zip`, giải nén vào thư mục trống, giữ nguyên cây đường dẫn rồi chạy từ gốc thư mục đã giải nén:

```powershell
python -m scripts.rebuild_final_submissions --version v6 --output-dir outputs/rebuilt_review
python -m scripts.rebuild_final_submissions --version v7 --output-dir outputs/rebuilt_review
```

Script kiểm tra checksum của artifact và CSV đầu ra. Đây là cách dựng lại submission từ prediction đã lưu, không huấn luyện lại mô hình. Hướng dẫn bundle và hash kỳ vọng nằm tại [07_REPRODUCIBILITY.md](docs/07_REPRODUCIBILITY.md).
