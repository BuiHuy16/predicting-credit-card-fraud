# FIN-03 — Bản đồ source và tái tạo submission

## Pipeline chính và script thực nghiệm

| Phần | Source đang dùng | Vai trò |
|---|---|---|
| Data/EDA | `src/data/{loading,splitting,preprocessing}.py`; `notebooks/01_eda.ipynb` | Đọc dữ liệu, split, preprocessing; notebook là bằng chứng EDA, giữ nguyên. |
| ML | `src/models/{ml,ml_features}.py`, `src/training/train_ml.py`, `src/prediction/predict_ml.py` | Model, feature engineering, train và inference ML cơ sở. |
| DL | `src/models/mlp.py`, `src/training/train_dl.py`, `src/prediction/predict_dl.py` | MLP, training và inference DL cơ sở. |
| Integration | `src/evaluation/metrics.py`, `src/prediction/ensemble.py`, `src/training/{final_cv_ensemble,collect_final_cv}.py` | Metric, ensemble và prior ML/DL đóng băng. |
| Optimal V6/V7 | `src/training/optimal_v6.py`, `src/training/optimal_v7.py`, `src/training/optimal_v7_finalize.py` | Lịch sử tạo fold artifacts/final CSV; **không chạy lại training** để tái tạo CSV. |
| Tái tạo CSV | `scripts/rebuild_final_submissions.py` | Entry point chỉ đọc predictions và manifest, tạo CSV V6/V7 mới ở thư mục riêng. |
| Đánh giá FIN-02B | `scripts/export_model_evaluation.py`, `experiments/evaluation/model_analysis/` | Số liệu/biểu đồ đã công bố; giữ nguyên. |

Các file `src/training/optimal_v1.py`, `optimal_v2.py`, `optimal_v3.py`, `optimal_v4.py`, các biến thể `optimal_v5*`, `optimal_v7_ebm_screen.py`, `optimal_v7_loo.py` và các script verify là **mã thực nghiệm/lịch sử**. Một số còn là dependency của V6/V7: V6 import `digit_target_features` từ V1, `encode`/`params` từ V2 và `encode` từ V3; V7 import `encode` từ V3. Giữ nguyên chúng cùng 27 vòng kết quả; không xóa khi chưa xác định hết cách sử dụng. Lệnh cũ trong nhật ký V1 dùng tên module `deep_optimal_v1`; entry point hiện tại là `python -m src.training.optimal_v1 <stage>`.

## Dependency chain của CSV cuối

```text
Optimal V6 CSV
  ├─ 20 NPZ: 4 nhánh XGBoost × 5 fold, optimal_v6/round26_*
  ├─ EBM V4: optimal_v4/ebm_predictions.npz
  ├─ prior ML/DL: comparison/final_cv_ensemble_seed42/aggregate_predictions.npz
  └─ sample_submission.csv (thứ tự ID)

Optimal V7 CSV
  ├─ cùng 20 NPZ XGBoost V6
  ├─ 5 NPZ EBM V7: optimal_v7/ebm_fold0..4.npz
  ├─ cùng prior ML/DL
  └─ sample_submission.csv (thứ tự ID)
```

Các `.joblib` fold là bằng chứng model và nằm trong manifest, nhưng phép dựng lại CSV **chỉ cần test predictions trong NPZ**. Entry point kiểm tra SHA-256 của **mọi artifact trong manifest** (kể cả `.joblib`), EBM/prior tái dùng, ID test và hash CSV cuối. V6 dùng EBM V4 vì refit V6 bị RAM guard dừng; V7 dùng EBM full-data V7. Prior ML/DL ở cả hai phiên bản vẫn đóng băng. Các trọng số, rank averaging và cách ghi CSV trong entry point sao lại đúng finalize script gốc; hash đầu ra được so với manifest trước khi ghi.

Từ thư mục gốc repo:

```powershell
python -m scripts.rebuild_final_submissions --version v6 --output-dir outputs/rebuilt_fin03
python -m scripts.rebuild_final_submissions --version v7 --output-dir outputs/rebuilt_fin03
```

Lệnh không fit model, không sửa manifest hay CSV gốc, không ghi đè file đã có. Chọn thư mục đầu ra mới nếu chạy lại. SHA-256 kỳ vọng: V6 `23155ee2807e0bbb93ef1543e6d7a55c544712cce1450400895fd8dca0fccdb2`; V7 `2213137e2765ed9cc11b18125e2c41cdadaf4fcf7e240db86f57161f19f1f79e`.

## Cleanup đã thực hiện

Chỉ bỏ các import không được tham chiếu trong `src/models/ml.py`, `src/models/ml_features.py`, `src/evaluation/metrics.py` và `src/training/optimal_v7.py`. Không thấy debug branch có thể xóa chắc chắn trong đường tạo V6/V7. Các `print` trong script gốc là log tiến độ/manifest, không phải debug code. Không gộp công thức ensemble trùng nhau giữa finalize script lịch sử để tránh thay đổi logic hoặc bằng chứng tái lập.
