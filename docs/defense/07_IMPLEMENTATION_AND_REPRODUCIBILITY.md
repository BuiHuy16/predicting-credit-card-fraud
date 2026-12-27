# Giai đoạn 7 · Đọc source và tái tạo submission

[Mục lục](00_STUDY_ROADMAP.md). Khi mở code, hãy chỉ ra input, output, dữ liệu được phép fit, một invariant và một lỗi bị chặn. Không cần học thuộc số dòng.

## I1 · Data → train → metrics

**Mục tiêu · 55 phút · P1 · Tiên quyết D1–D4, L3.** Trace một giao dịch qua loader, split, fit và metric. Các định danh quan trọng có vai trò khác nhau: `split_id` xác định hàng đánh giá, `run_id` gắn config, biểu diễn và model.

| Mở file | Tìm đoạn và giải thích |
|---|---|
| [Data loader](../../src/data/loading.py) | `validate_train`, `validate_test`, `load_train_test`. Cột đúng thứ tự, ID duy nhất, nhãn có hai lớp, không giao ID. |
| [Split](../../src/data/splitting.py) | `create_validation_ids`, `load_split`. Tập holdout cố định từ CSV ID. |
| [Preprocessor chung](../../src/data/preprocessing.py) · [MLPipeline](../../src/models/ml.py) | `make_preprocessor`, `MLPipeline.fit`. Tách `fit_transform` trên train và `transform` trên validation. |
| [Train ML](../../src/training/train_ml.py) · [Train DL](../../src/training/train_dl.py) | `train_single_model`, `train_baseline`, `make_criterion`, `evaluate`. Khi nào ghi artifact, checkpoint, run config và metric. |
| [Metric](../../src/evaluation/metrics.py) · [Xuất đánh giá](../../scripts/export_model_evaluation.py) | `compute_metrics`, `checked_predictions`. Nhãn, ID, score, ngưỡng và file phân tích. |

**Ví dụ.** Một ID validation lạ phải bị từ chối trước khi fit. Một hàng hợp lệ không mang `id` hay `is_fraud` vào X. Sơ đồ shape dùng B×d → B×1 ở MLP. **Tự kiểm/qua bài.** Mở lần lượt split, trainer DL và metric, trình bày một phút mỗi file rồi trả lời “fit lúc nào, trên tập nào?” [Test split](../../tests/test_split.py) · [Test schema](../../tests/test_data_schema.py). Script [kiểm tra notebook](../../scripts/verify_eda_notebook.py) đọc notebook và chạy cell trong lần kiểm chứng riêng.

## I2 · Prediction, Integration và submission contract

**Mục tiêu · 55 phút · P1 · Tiên quyết I1, E2.** Giải thích đường đi từ checkpoint tới file nộp và cách kiểm tra đối chiếu.

- ML ở chế độ `--config` dùng `run_prediction_from_config` chọn theo ROC-AUC rồi AP từ bảng run. Đoạn log có chữ “OOF” nhưng dùng `split.X_validation`, tức holdout. Ngoài `--output`, mode này ghi prediction theo run ID. [Predict ML](../../src/prediction/predict_ml.py) · [Bảng ML](../../experiments/ml/results.csv)
- DL `_load_run` đọc config, checkpoint, preprocessor tương ứng. `predict_probabilities` dùng batch, eval và sigmoid, `build_submission` và `validate_submission` kiểm tra ID, cột, miền score. [Predict DL](../../src/prediction/predict_dl.py)
- `load_and_validate_val_predictions` đối chiếu ID/nhãn và miền score, `load_and_validate_test_predictions` làm tương tự với artifact test trong Integration. CSV cuối đủ số hàng mẫu, đúng `id,is_fraud`, score hữu hạn trong [0,1], ID duy nhất đúng thứ tự. [Ensemble](../../src/prediction/ensemble.py) · [Test prediction](../../tests/test_prediction_contract.py)

**Ví dụ.** Hai file cùng 3 dòng score `0.9,0.1,0.4` nhưng ID [7,8,9] và [8,7,9]. Cộng theo vị trí đã gán nhầm ít nhất hai score. Giải thích vì sao so hash và so thứ tự ID trả lời hai câu khác nhau. **Tự kiểm/qua bài.** Theo dấu một hàng từ dense array đến CSV, nêu được tối thiểu ba tình huống validation từ chối. [Test category mới](../../tests/test_preprocessing.py) · [Test OOF/serialization](../../tests/test_ml_pipeline.py)

## I3 · Artifact, manifest và dựng hai CSV cuối

**Mục tiêu · 50 phút · P1 · Tiên quyết O6–O7, I2.** Phân biệt khôi phục đầu ra từ prediction đã lưu với training reproducibility. Source nằm ở `src/`, tham số ở `configs/` hoặc `experiments/`, kết quả tracked ở `experiments/`, nhiều binary/CSV sinh ra cục bộ dưới `outputs/`. Manifest ghi đường dẫn, model/metric tùy run và hash; working tree hiện không có CSV raw trong `datasets/raw/`.

- Bundle V6/V7 có 52 artifact riêng biệt, 59 file khi tính cả hỗ trợ và manifest. ZIP cục bộ chứa `sample_submission.csv`. Giải nén vào thư mục trống, giữ nguyên đường dẫn. Từ gốc đã giải nén, dùng môi trường có NumPy/pandas/SciPy và chạy:

```powershell
python -m scripts.rebuild_final_submissions --version v6 --output-dir rebuilt
python -m scripts.rebuild_final_submissions --version v7 --output-dir rebuilt
```

- `checked_npz` đọc score và ID sau khi hash khớp. `rebuild` kiểm tra các artifact trong manifest, lấy mean theo fold, tính blend O7, đối chiếu SHA-256 CSV và ghi nếu chưa có file đích. `build_reproducibility_bundle` đóng gói artifact, không phải bước luyện bắt buộc. Chỉ đọc tài liệu/trace code là đủ cho vấn đáp. [Script dựng lại](../../scripts/rebuild_final_submissions.py) · [Script đóng bundle](../../scripts/build_reproducibility_bundle.py) · [Manifest gộp](../../experiments/reproducibility/reproducibility_manifest.json) · [Hướng dẫn và hash](../07_REPRODUCIBILITY.md)
- **Ví dụ.** CSV có score đúng nhưng đảo hai ID hoặc đổi thứ tự cột sẽ không thỏa hợp đồng, và byte thay đổi làm hash khác. Hash trùng chứng minh đầu ra khớp với CSV chuẩn. Điều kiện tái lập toàn bộ training gồm dữ liệu gốc, version, seed, fold, artifact/config lịch sử và nguồn tài nguyên.

**Tự kiểm/qua bài.** Từ manifest V7 chỉ ra đâu là 20 NPZ dùng lại, 5 prediction EBM và prior; giải thích lần kiểm chứng trước chứng minh điều gì. [Manifest V6](../../experiments/deep_optimization/optimal_v6/final_manifest.json) · [Manifest V7](../../experiments/deep_optimization/optimal_v7/final_manifest.json)
