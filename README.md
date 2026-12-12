# Predicting Credit Card Fraud

Bài tập lớn Học máy dự đoán `is_fraud` trên dữ liệu của [Kaggle Playground Series S6E11](https://www.kaggle.com/competitions/playground-series-s6e11). Chỉ số đánh giá chính là ROC-AUC.

## Phương pháp tiếp cận

Nhóm thực hiện hai giai đoạn: xây dựng mô hình cơ sở từ EDA, ML, MLP, đánh giá và ensemble; sau đó nghiên cứu các biến thể Optimal V1–V7. Mô hình đơn lẻ xuất xác suất dự đoán, còn rank ensemble xuất score xếp hạng trong `[0, 1]`; score này không mặc nhiên là xác suất đã hiệu chuẩn. OOF và holdout là kết quả nội bộ, tách biệt với điểm Public/Private trên test ẩn của Kaggle.

## Kết quả thực nghiệm nổi bật

| Submission | Public ROC-AUC | Private ROC-AUC |
|---|---:|---:|
| MLP | 0.94320 | 0.93858 |
| XGBoost | 0.94603 | 0.94246 |
| ML/DL Ensemble | 0.94678 | 0.94290 |
| Optimal V6 | 0.95017 | **0.94746** |
| Optimal V7 | **0.95024** | 0.94738 |

V6 có Private cao nhất, V7 có Public cao nhất trong 12 submission được ghi nhận. V6 refit bốn nhánh XGBoost trên toàn bộ dữ liệu, nhưng dùng lại dự đoán EBM V4 và prior ML/DL. V7 refit EBM trên toàn bộ dữ liệu, dùng lại XGBoost V6 và prior ML/DL. Vì phần holdout cũ đã tham gia refit, không có metric OOF/holdout độc lập mới cho hai CSV cuối. Bảng đủ 12 kết quả và ảnh minh chứng nằm tại [kết quả Kaggle](docs/06_KAGGLE_RESULTS.md).

## Cấu trúc dự án

| Thư mục | Nội dung |
|---|---|
| `datasets/raw/` | `train.csv`, `test.csv`, `sample_submission.csv` |
| `notebooks/` | Notebook EDA |
| `configs/` | Cấu hình ML và các run MLP |
| `src/data/`, `src/models/` | Đọc dữ liệu, tiền xử lý, feature engineering và model |
| `src/training/`, `src/prediction/`, `src/evaluation/` | Huấn luyện, suy luận, ensemble và metric |
| `scripts/` | Kiểm chứng EDA, xuất phân tích và tái tạo submission từ artifact |
| `experiments/` | Kết quả và nhật ký nghiên cứu |
| `outputs/` | Model, prediction, submission và artifact bundle sinh ra |
| `tests/` | Kiểm thử dữ liệu, split, pipeline và prediction |

## Cài đặt môi trường

Môi trường đã được kiểm chứng với **Python 3.12.7** trên Windows. Từ thư mục gốc repository, cài dependency trong `requirements.txt`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Trên macOS/Linux, kích hoạt bằng `source .venv/bin/activate`. Dữ liệu gốc cần có tại `datasets/raw/`. Model và checkpoint có thể bị Git ignore; lệnh suy luận cần đúng artifact của run tương ứng.

## Chạy EDA, training, prediction và testing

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
python -m scripts.rebuild_final_submissions --version v6 --output-dir outputs/rebuilt
python -m scripts.rebuild_final_submissions --version v7 --output-dir outputs/rebuilt
```

Script kiểm tra checksum của artifact và CSV đầu ra. Đây là cách dựng lại submission từ prediction đã lưu, không huấn luyện lại mô hình. Hướng dẫn bundle và hash kỳ vọng nằm tại [07_REPRODUCIBILITY.md](docs/07_REPRODUCIBILITY.md).

## Tài liệu kỹ thuật

| Giai đoạn | Tài liệu |
|---|---|
| Mô hình cơ sở | [Phân tích dữ liệu](docs/01_DATA_ANALYSIS.md), [giao thức đánh giá](docs/02_VALIDATION_PROTOCOL.md), [triển khai mô hình](docs/03_MODEL_IMPLEMENTATION.md), [đánh giá mô hình](docs/04_MODEL_EVALUATION.md) |
| Nghiên cứu cải tiến | [Optimal V1–V7](docs/05_MODEL_OPTIMIZATION.md), [điểm Kaggle](docs/06_KAGGLE_RESULTS.md), [tái tạo submission](docs/07_REPRODUCIBILITY.md) |

`experiments/` lưu log, cấu hình, metric, CSV kết quả và manifest theo từng run; ảnh chụp Kaggle nằm trong `docs/evidences/`.
