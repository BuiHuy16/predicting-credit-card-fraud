# Kết quả 12 submission Kaggle — Playground Series S6E11

**Nguồn:** bảng điểm Public/Private do người dùng cung cấp, đã đối chiếu với ảnh chụp trang Kaggle Submissions lưu trong repo và tổng hợp tại [FINAL_EXPERIMENT_SUMMARY.md](FINAL_EXPERIMENT_SUMMARY.md). Ảnh cho thấy tên file, trạng thái Complete và điểm; URL từng lần nộp và thời điểm nộp chính xác không có trong repo. File và manifest của các vòng Optimal nằm trong `experiments/deep_optimization/`; không thay đổi submission V6/V7.

| Submission | File | Public ROC-AUC | Private ROC-AUC | Minh chứng |
|---|---|---:|---:|---|
| MLP | `submission_dl_tuned_v2_trial.csv` | 0.94320 | 0.93858 | [Ảnh](evidences/kaggle%20screenshot%20submissions/submission_dl_tuned_v2_trial.png) |
| XGBoost | `final_submission_xgboost_20261130.csv` | 0.94603 | 0.94246 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_xgboost_20261130.png) |
| ML/DL Ensemble | `final_submission_ml_dl_ensemble.csv` | 0.94678 | 0.94290 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_ml_dl_ensemble.png) |
| Optimized Rank Ensemble | `final_submission_optimized.csv` | 0.94658 | 0.94245 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimized.png) |
| CV Ensemble | `final_submission_cv_ensemble.csv` | 0.94638 | 0.94242 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_cv_ensemble.png) |
| Optimal V1 | `final_submission_optimal_v1_round6.csv` | 0.94951 | 0.94619 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v1_round6.png) |
| Optimal V2 | `final_submission_optimal_v2.csv` | 0.94970 | 0.94702 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v2.png) |
| Optimal V3 | `final_submission_optimal_v3.csv` | 0.94957 | 0.94710 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v3.png) |
| Optimal V4 | `final_submission_optimal_v4.csv` | 0.94978 | 0.94718 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v4.png) |
| Optimal V5 | `final_submission_optimal_v5.csv` | 0.94976 | 0.94723 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v5.png) |
| **Optimal V6** | `final_submission_optimal_v6.csv` | 0.95017 | **0.94746** | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v6.png) |
| **Optimal V7** | `final_submission_optimal_v7.csv` | **0.95024** | 0.94738 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v7.png) |

**Cách đọc:** Public và Private là ROC-AUC trên hai phần test ẩn khác nhau do Kaggle chấm; không có threshold phân lớp. Đây không phải số đo trên split nội bộ `stratified-holdout-v1-seed42-val20-34abc885ee94`. V6 có Private cao nhất trong 12 điểm được cung cấp; V7 có Public cao nhất. So với V6, V7 tăng Public 0.00007 và giảm Private 0.00008. Các chênh lệch nhỏ không xác định nguyên nhân hay độ chắc chắn thống kê. V6/V7 refit full data nên không gán lại holdout/OOF cũ cho artifact cuối.

**Dữ liệu dùng cho báo cáo và slide:** [bảng CSV](../experiments/evaluation/model_analysis/kaggle_submissions.csv) và [biểu đồ Public/Private](../experiments/evaluation/model_analysis/kaggle_scores.png). Bảng CSV sao lại đúng 12 điểm trên, không phải bản xuất trực tiếp từ Kaggle.
