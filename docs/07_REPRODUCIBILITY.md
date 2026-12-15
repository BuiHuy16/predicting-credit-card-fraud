# Tái tạo submission V6/V7

## Kết quả

Việc tái tạo submission từ saved predictions đã được kiểm tra thành công. Bộ bàn giao [`outputs/reproducibility/v6_v7_artifact_bundle.zip`](../outputs/reproducibility/v6_v7_artifact_bundle.zip) được giải nén vào workspace độc lập; `sample_submission.csv` được cung cấp từ bên ngoài ZIP. Cả hai CSV dựng lại có SHA-256 trùng manifest gốc:

| CSV dựng lại | SHA-256 |
|---|---|
| Optimal V6 | `23155ee2807e0bbb93ef1543e6d7a55c544712cce1450400895fd8dca0fccdb2` |
| Optimal V7 | `2213137e2765ed9cc11b18125e2c41cdadaf4fcf7e240db86f57161f19f1f79e` |

Không chạy training, tuning hoặc sửa submission/artifact gốc. Kết quả này **không chứng minh tái lập toàn bộ quá trình training từ đầu**: bundle dùng saved test predictions; không chứa `train.csv`, `test.csv`, toàn bộ source training, lịch sử 27 vòng hoặc đủ môi trường/tài nguyên để refit. V6 là partial refit dùng EBM V4; V7 dùng XGBoost V6, EBM V7 và prior ML/DL đóng băng.

### Tải dữ liệu cần thiết từ Kaggle

Các file trong `datasets/raw/` không còn được Git theo dõi ở phiên bản hiện tại; lịch sử Git cũ không bị viết lại. Để lấy riêng file ID đầu vào cần cho bước dựng lại, tham gia cuộc thi và chấp nhận điều khoản trên Kaggle, cấu hình Kaggle CLI ngoài repository, rồi chạy từ thư mục gốc của workspace đã giải nén:

```powershell
New-Item -ItemType Directory -Force datasets/raw | Out-Null
kaggle competitions download -c playground-series-s6e11 -f sample_submission.csv -p datasets/raw
```

File phải nằm tại `datasets/raw/sample_submission.csv`. Thay bản có sẵn trong workspace đã giải nén bằng file bạn tự tải. Bản đã dùng để tạo artifact có SHA-256 `13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa`; script còn kiểm tra header, số dòng, thứ tự ID so với prediction artifacts và hash của CSV đầu ra. Nếu ID hoặc thứ tự khác, quá trình sẽ dừng thay vì tạo submission sai.

Để chạy EDA hoặc huấn luyện lại toàn bộ mô hình, tải và giải nén cả bộ dữ liệu cuộc thi theo hướng dẫn tại [README](../README.md). Các lệnh download không đưa dữ liệu vào Git.

## Danh sách bàn giao và checksum

Manifest chi tiết [reproducibility_manifest.json](../experiments/reproducibility/reproducibility_manifest.json) ghi **đường dẫn tương đối, byte và SHA-256 của từng file**. Danh sách gộp theo hai final manifest, không nhân đôi artifact dùng chung:

| Nhóm | Số file |
|---|---:|
| XGBoost V6: 4 nhánh × 5 fold × (NPZ prediction + joblib model) | 40 |
| EBM V4 reused prediction NPZ | 1 |
| EBM V7: 5 fold × (NPZ prediction + joblib model) | 10 |
| Prior ML/DL `aggregate_predictions.npz` | 1 |
| **Artifact duy nhất** | **52** |

V6 manifest liệt kê 40 artifact; V7 liệt kê 31, trong đó 20 NPZ XGBoost V6 trùng nhau. Tính cả EBM V4 và prior dùng lại, bộ bàn giao có **52 artifact duy nhất**, **88.182.871 byte**. ZIP còn chứa `sample_submission.csv`, hai final manifest, script dựng lại, dependency và hướng dẫn khôi phục: tổng **59 file**. Manifest hợp nhất ghi byte và SHA-256 để kiểm tra từng file sau khi giải nén.

- **ZIP:** `outputs/reproducibility/v6_v7_artifact_bundle.zip` — **76.325.114 byte** (khoảng 72,8 MiB).
- **SHA-256 ZIP:** `66e7b2c0af00b07021e2928d1bcd6d94e578a06a7b5e6921749482f2e88ccc00`.
Bundle bị Git ignore và phải bàn giao riêng. Bundle gốc được giữ nguyên; nó vẫn có `sample_submission.csv` bên trong. Giữ nguyên cây đường dẫn khi giải nén để script tìm được artifact và manifest.

**Quyền phân phối chưa được xác minh:** các prediction artifacts chứa test IDs; một số còn chứa train/holdout IDs hoặc nhãn, và submission CSV chứa test IDs. Điều khoản cuộc thi hạn chế chia sẻ Competition Data với người không tham gia. Không công bố bundle, prediction artifacts hoặc submission CSV cho tới khi Kaggle xác nhận rõ quyền phân phối. Tài liệu này chỉ hướng dẫn tái tạo cục bộ.

## Khôi phục

Giải nén ZIP **vào thư mục trống** và giữ nguyên cây đường dẫn. Từ thư mục đó, dùng Python có `numpy`, `pandas`, `scipy` phù hợp với `requirements.txt`:

```powershell
Expand-Archive -LiteralPath outputs/reproducibility/v6_v7_artifact_bundle.zip -DestinationPath D:\repro-v6-v7
Set-Location D:\repro-v6-v7
python -m scripts.rebuild_final_submissions --version v6 --output-dir reproduced
python -m scripts.rebuild_final_submissions --version v7 --output-dir reproduced
```

Entry point kiểm tra các artifact trong final manifest (kể cả joblib), EBM/prior dùng lại, ID test và hash CSV trước khi ghi. Nó tạo file trong `reproduced/` mới, không ghi đè file có sẵn. Hướng dẫn khôi phục đi kèm ZIP ghi cùng quy trình.

## Giới hạn

Bộ ZIP xác nhận khả năng dựng lại hai CSV từ prediction đã lưu và kiểm tra tính toàn vẹn bằng hash. Nó không chứng minh có thể train lại toàn bộ V1–V7 từ đầu, tái tạo chính xác môi trường hay suy ra metric nội bộ mới cho V6/V7 sau full-data refit. Ảnh điểm Kaggle nằm tại [06_KAGGLE_RESULTS.md](06_KAGGLE_RESULTS.md).

## Kiểm chứng cài đặt độc lập

Trong môi trường Python **3.12.7** mới, `pip install -r requirements.txt` hoàn tất và `pip check` báo **No broken requirements found**. Các thư viện khai báo và module chính của dự án import thành công. Test suite đạt **23 passed, 3 subtests passed**; cả **10/10 code cell** của notebook EDA chạy thành công. Lần chạy EDA dùng backend Matplotlib không tương tác, nên **chưa kiểm chứng việc hiển thị biểu đồ trong giao diện JupyterLab**.
