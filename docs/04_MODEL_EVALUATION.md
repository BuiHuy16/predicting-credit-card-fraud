# Đánh giá mô hình cơ sở

**Phạm vi:** 7 ML run ngày 30/11, 5 MLP run, và 12 điểm Kaggle đã tổng hợp. Không train/tune lại, không thay logic model, không đánh giá lại V6/V7 trên holdout cũ. Script xuất số liệu/biểu đồ: [`scripts/export_model_evaluation.py`](../scripts/export_model_evaluation.py), chạy bằng `python -m scripts.export_model_evaluation`. Dữ liệu xuất nằm trong [`experiments/evaluation/model_analysis/`](../experiments/evaluation/model_analysis/).

## Giao thức và cách tính

- Split cố định `stratified-holdout-v1-seed42-val20-34abc885ee94`: 559.968 train (9.351 fraud), 139.992 validation (2.338 fraud); ID validation từ `experiments/validation/validation_ids_seed42.csv`. Prediction được kiểm tra đúng ID, nhãn, split, miền xác suất; ML model load lại cho prediction validation khớp file đã lưu.
- ROC-AUC dùng xác suất fraud; PR-AUC trong bảng là **average precision** (`average_precision_score`), không phải diện tích nội suy bằng hình thang. Precision, Recall, F1 và confusion matrix dùng quy tắc **dự đoán fraud khi xác suất ≥ 0,50**. Ngưỡng là mốc báo cáo của protocol, không tối ưu trên validation và không áp lên submission Kaggle.
- Train–Validation Gap ML = metric trên train trừ metric trên validation. Train score lấy bằng **suy luận từ estimator đã lưu** trên biểu diễn train có target encoding 5 fold ngoài fold được tái tạo theo đúng transformer/seed gốc; không fit estimator. Validation score tính từ prediction đã lưu. Đây là dấu hiệu mức độ khớp train so với validation, **không phải** khoảng tin cậy hay ước lượng hiệu quả trên dữ liệu mới. Validation đã tham gia early stopping/chọn ứng viên ở một số run, nên không coi gap là kiểm định độc lập.
- Feature importance lấy trực tiếp từ model đã lưu, gắn tên feature **sau preprocessing**. Logistic dùng trị tuyệt đối hệ số sau scale/encoding; Random Forest dùng mean decrease impurity; XGBoost dùng gain chuẩn hóa theo API sklearn; LightGBM dùng số lần split; CatBoost dùng `PredictionValuesChange`. Chỉ so thứ tự **trong cùng model**, vì thang đo và thiên lệch giữa phương pháp khác nhau. Feature tương quan, one-hot và biến tổ hợp có thể chia sẻ tầm quan trọng; không suy ra quan hệ nhân quả.

## ML: gap, importance và lỗi

| Run | Train ROC-AUC | Val ROC-AUC | Gap | Train AP | Val AP | AP gap |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.943450 | 0.939222 | 0.004228 | 0.492985 | 0.473676 | 0.019309 |
| Random Forest | 0.965167 | 0.924625 | 0.040543 | 0.539619 | 0.357432 | 0.182188 |
| XGBoost cơ bản | 0.964955 | 0.942850 | 0.022105 | 0.620682 | 0.488621 | 0.132062 |
| LightGBM cơ bản | 0.983049 | 0.942481 | 0.040569 | 0.685193 | 0.487108 | 0.198085 |
| CatBoost | 0.950516 | 0.942661 | 0.007855 | 0.569129 | 0.492784 | 0.076344 |
| XGBoost feature mở rộng | 0.964861 | 0.943388 | 0.021473 | 0.622127 | 0.492438 | 0.129688 |
| LightGBM feature mở rộng | 0.986389 | 0.943060 | 0.043329 | 0.714796 | 0.488550 | 0.226246 |

Random Forest và hai LightGBM có gap lớn hơn các run còn lại trên cùng split, là dấu hiệu cần thận trọng khi diễn giải khả năng tổng quát hóa. Gap nhỏ của Logistic/CatBoost không đồng nghĩa metric validation cao nhất. [Bảng đầy đủ](../experiments/evaluation/model_analysis/ml_train_validation_gap.csv) chứa run ID, split, ngưỡng và confusion matrix; [biểu đồ gap](../experiments/evaluation/model_analysis/ml_train_validation_gap.png).

Ở XGBoost feature mở rộng (`20261130_191040`), ba feature đứng đầu theo gain chuẩn hóa là `cvv_retry_count` **0.1441**, `risk_flags_count` **0.1397**, `ip_country_mismatch` **0.1143**. Chúng mô tả các phép chia cây đóng góp nhiều cho mục tiêu của model, không phải mức tăng ROC-AUC nếu bỏ feature. `risk_flags_count` là biến tổ hợp; các đặc trưng nguồn và thời điểm khả dụng cần được đối chiếu trước khi diễn giải thực tế. [Bảng importance mọi ML run](../experiments/evaluation/model_analysis/ml_feature_importance.csv); [top 15 XGBoost](../experiments/evaluation/model_analysis/ml_feature_importance_top15.png).

**Error analysis** cho chính XGBoost feature mở rộng trên validation tại ngưỡng 0,50: TN **137.402**, FP **252**, FN **1.626**, TP **712**; precision **0.7386**, recall **0.3045**. Model bỏ sót 1.626/2.338 fraud ở ngưỡng này. Trong số FN, 232 có score dưới 0,01; 334 nằm trong [0,25; 0,50). Online có 639 FN, là **số đếm tuyệt đối** trên nhóm lớn nhất, không đủ để kết luận rủi ro tương đối cao hơn các channel khác. [Bảng theo score](../experiments/evaluation/model_analysis/ml_error_score_bands.csv), [theo channel](../experiments/evaluation/model_analysis/ml_error_by_channel.csv), [biểu đồ](../experiments/evaluation/model_analysis/ml_error_score_bands.png). Các phân nhóm này chỉ mô tả lỗi trên validation, không được dùng để điều chỉnh model hoặc ngưỡng trong lần phân tích này.

## DL: ngưỡng, confusion matrix và learning curves

| MLP run | ROC-AUC | AP | Precision | Recall | F1 | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline v1 | 0.922535 | 0.425522 | 0.751118 | 0.215569 | 0.334995 | 137487 | 167 | 1834 | 504 |
| Baseline v2 | 0.940256 | 0.478447 | 0.762797 | 0.261334 | 0.389296 | 137464 | 190 | 1727 | 611 |
| Dropout 0,30 v2 | 0.940269 | 0.478175 | 0.764103 | 0.254919 | 0.382296 | 137470 | 184 | 1742 | 596 |
| LR 0,0005 v2 | 0.940281 | 0.479217 | 0.735294 | 0.278015 | 0.403476 | 137420 | 234 | 1688 | 650 |
| Pos weight v2 | 0.939942 | 0.476999 | 0.104267 | 0.855004 | 0.185867 | 120481 | 17173 | 339 | 1999 |

Tất cả metric theo nhãn dùng ngưỡng **0,50**. Với run LR 0,0005 (ROC-AUC validation cao nhất trong 5 MLP), confusion matrix được đọc theo **hàng là nhãn thật 0/1, cột là dự đoán 0/1**: `[[137420, 234], [1688, 650]]`. Recall 0,278 nghĩa là phát hiện 650 trong 2.338 fraud, trong khi precision 0,735 nghĩa là 650 trong 884 cảnh báo là fraud. Pos weight tăng recall lên 0,855 nhưng tạo 17.173 FP và F1 0,186 tại cùng ngưỡng; đây là tradeoff quan sát được, không phải lựa chọn ngưỡng mới. [Bảng đầy đủ](../experiments/evaluation/model_analysis/dl_validation_threshold_metrics.csv); [hình confusion matrix](../experiments/evaluation/model_analysis/dl_confusion_matrix_best_mlp.png).

Learning curves lấy nguyên các cột `epoch`, `train_loss`, `validation_loss`, `validation_roc_auc`, `validation_pr_auc`, `learning_rate`, `epoch_seconds` trong 5 `train_log.csv`; [bảng ghép](../experiments/evaluation/model_analysis/dl_learning_curves.csv) và [biểu đồ](../experiments/evaluation/model_analysis/dl_learning_curves.png). Các run v2 thường dừng sau 11 epoch, run LR 0,0005 sau 12 epoch, pos weight sau 8 epoch. Validation ROC-AUC của LR 0,0005 ở best checkpoint/epoch 11 là **0.940281**; biểu đồ theo epoch cho thấy quá trình hội tụ và mức ổn định, không chứng minh hiệu năng trên test ẩn. BCE loss của run pos weight dùng hàm mất mát có trọng số nên không so trực tiếp độ lớn loss với run không trọng số. Không có train ROC-AUC theo epoch trong log; không suy ra gap ROC-AUC của DL.


## Ensemble và phạm vi so sánh

So sánh từng model và ensemble ML/DL trên cùng validation ID được lưu tại [`experiments/comparison/model_comparison.csv`](../experiments/comparison/model_comparison.csv) và [`ensemble_model_comparison.csv`](../experiments/comparison/ensemble_model_comparison.csv). Ba mốc dưới đây lấy từ `ensemble_selection.json`, `optimized_submission_manifest.json` và `final_cv_ensemble_seed42/manifest.json`, đều trên holdout 139.992 hàng cùng split ID. OOF của CV ensemble chỉ tính trên 559.968 hàng còn lại, nên để ở cột riêng.

| Ứng viên | Trọng số XGBoost / CatBoost / LightGBM / MLP | OOF ROC-AUC | Holdout ROC-AUC | Holdout AP |
|---|---|---:|---:|---:|
| Probability Ensemble cơ sở | 0,40 / 0,30 / 0,25 / 0,05 | — | 0,943525 | 0,494312 |
| Optimized Rank Ensemble, feature mở rộng | 0,30 / 0,30 / 0,35 / 0,05 | — | 0,944010 | 0,496160 |
| CV Ensemble, rank average | 0,30 / 0,30 / 0,35 / 0,05 | 0,946629 | 0,943855 | 0,496070 |

Probability Ensemble cộng xác suất; Optimized Rank Ensemble cộng rank chuẩn hóa và chọn trọng số trên lưới bước 0,05 (969 tổ hợp mỗi lượt search). CV Ensemble fit lại bốn base model trong 5 outer fold, dùng cùng trọng số rank; `manifest.json` cũng ghi probability average và logistic stack. Rank average có holdout ROC-AUC cao nhất trong ba ứng viên CV mới, nhưng **thấp hơn** Optimized Rank Ensemble trước đó khoảng 0,000155 trên cùng holdout. Logistic stack đạt holdout 0,943498, nên không được chọn. Đây là bằng chứng không đủ để gọi CV Ensemble là cải thiện so với mốc trước. `experiments/comparison/summary.md` là snapshot lịch sử dùng prediction ML cũ; điểm Public/Private được ghi riêng tại [06_KAGGLE_RESULTS.md](06_KAGGLE_RESULTS.md).
