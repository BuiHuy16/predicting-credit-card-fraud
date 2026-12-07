# FIN-04 — Verification & Reproducibility

## Kết quả

**Trạng thái: PASS cho tái tạo submission từ saved predictions.** Bộ bàn giao [`outputs/reproducibility/v6_v7_artifact_bundle.zip`](../outputs/reproducibility/v6_v7_artifact_bundle.zip) đã được giải nén vào workspace độc lập `tmp/fin04_verify_final2/`. Từ source và artifact **chỉ trong ZIP**, lệnh `python -m scripts.rebuild_final_submissions` tạo lại cả hai CSV. SHA-256 trùng manifest gốc:

| CSV dựng lại | SHA-256 |
|---|---|
| Optimal V6 | `23155ee2807e0bbb93ef1543e6d7a55c544712cce1450400895fd8dca0fccdb2` |
| Optimal V7 | `2213137e2765ed9cc11b18125e2c41cdadaf4fcf7e240db86f57161f19f1f79e` |

Không chạy training, tuning hoặc sửa submission/artifact gốc. Kết quả này **không chứng minh tái lập toàn bộ quá trình training từ đầu**: bundle dùng saved test predictions; không chứa `train.csv`, `test.csv`, toàn bộ source training, lịch sử 27 vòng hoặc đủ môi trường/tài nguyên để refit. V6 là partial refit dùng EBM V4; V7 dùng XGBoost V6, EBM V7 và prior ML/DL đóng băng.

## Danh sách bàn giao và checksum

Manifest chi tiết [reproducibility_manifest.json](../experiments/reproducibility/reproducibility_manifest.json) ghi **đường dẫn tương đối, byte và SHA-256 của từng file**. Danh sách gộp theo hai final manifest, không nhân đôi artifact dùng chung:

| Nhóm | Số file |
|---|---:|
| XGBoost V6: 4 nhánh × 5 fold × (NPZ prediction + joblib model) | 40 |
| EBM V4 reused prediction NPZ | 1 |
| EBM V7: 5 fold × (NPZ prediction + joblib model) | 10 |
| Prior ML/DL `aggregate_predictions.npz` | 1 |
| **Artifact duy nhất** | **52** |

V6 manifest liệt kê 40 artifact; V7 liệt kê 31, trong đó 20 NPZ XGBoost V6 trùng nhau. Thêm EBM V4 và prior reuse, hợp nhất thành **52 artifact**, **88.182.871 byte**. Cả 52 hiện diện, có dung lượng đọc được và SHA-256 khớp manifest nguồn. ZIP còn chứa `sample_submission.csv`, hai final manifest, `scripts/rebuild_final_submissions.py`, `requirements.txt`, bản manifest hợp nhất và `RESTORE_FIN04.md`: tổng **59 file**. Sau giải nén, 57 mục file trong manifest hợp nhất được kiểm tra lại byte và SHA-256.

- **ZIP:** `outputs/reproducibility/v6_v7_artifact_bundle.zip` — **76.325.114 byte** (khoảng 72,8 MiB).
- **SHA-256 ZIP:** `66e7b2c0af00b07021e2928d1bcd6d94e578a06a7b5e6921749482f2e88ccc00`.
- Tên ZIP bên ngoài đã được chuẩn hóa; nội dung và SHA-256 không đổi. Bên trong ZIP vẫn dùng đường dẫn lịch sử `experiments/reproducibility/fin04_bundle_manifest.json` để giữ nguyên bộ bàn giao đã kiểm chứng.
- Bundle bị Git ignore và phải bàn giao riêng; manifest JSON, source đóng gói và hướng dẫn này được giữ trong repo.

## Khôi phục

Giải nén ZIP **vào thư mục trống** và giữ nguyên cây đường dẫn. Từ thư mục đó, dùng Python có `numpy`, `pandas`, `scipy` phù hợp với `requirements.txt`:

```powershell
Expand-Archive -LiteralPath outputs/reproducibility/v6_v7_artifact_bundle.zip -DestinationPath D:\repro-v6-v7
Set-Location D:\repro-v6-v7
python -m scripts.rebuild_final_submissions --version v6 --output-dir reproduced
python -m scripts.rebuild_final_submissions --version v7 --output-dir reproduced
```

Entry point kiểm tra các artifact trong final manifest (kể cả joblib), EBM/prior reuse, ID test và hash CSV trước khi ghi. Nó tạo `reproduced/` mới, không ghi đè file có sẵn. `RESTORE_FIN04.md` bên trong ZIP ghi cùng quy trình.

## Requirements, Python và EDA

- Python kiểm chứng: **3.12.7** (Windows). `pip check`: **No broken requirements found**. Môi trường có `numpy 2.4.5`, `pandas 3.0.3`, `scipy 1.17.1`, `joblib 1.5.3`, `scikit-learn 1.8.0`, `torch 2.12.0`, `xgboost 2.1.4`, `lightgbm 4.7.0`, `catboost 1.2.10`, `psutil 7.2.2`, `interpret 0.7.8`.
- `requirements.txt` được bổ sung **scipy, joblib, psutil, interpret, ipython** vì code V6/V7, entry point hoặc runner EDA import trực tiếp các package này. Không đổi phiên bản các package đã có. Môi trường Python hiện tại **thiếu seaborn và jupyterlab**, dù chúng đã được khai báo trong requirements; vì vậy không gọi môi trường hiện tại là cài đặt đầy đủ.
- Notebook EDA gốc có **10 code cell**, output lưu sẵn không có error. Chạy lại 10/10 code cell theo thứ tự bằng `scripts/verify_eda_notebook.py` sau khi cài `seaborn 0.13.2` từ requirement vào thư mục tạm; không sửa notebook hoặc CSV gốc. Chế độ Matplotlib Agg không hiển thị hình tương tác và phát cảnh báo tương ứng. Đây là kiểm chứng chạy code cell, không phải kiểm tra trực quan từng biểu đồ trong giao diện Jupyter.

## Test và giới hạn

Toàn bộ test suite chạy **một lần**: **23 passed, 3 subtests passed**, 2 cảnh báo deprecation từ LightGBM (`eval_set`). Pytest dùng `tmp/fin04_pytest` vì thư mục Temp mặc định từng bị Windows từ chối truy cập. Chưa kiểm chứng train lại V6/V7 từ đầu, môi trường sạch cài mới từ requirements, hay giao diện JupyterLab thực tế. Ảnh/URL/thời điểm nộp Kaggle vẫn không có trong repo như đã ghi ở FIN-02B.
