# Kết quả 12 submission Kaggle — Playground Series S6E11

**Nguồn:** bảng điểm Public/Private do người dùng cung cấp sau khi đối chiếu ảnh chụp trang Kaggle Submissions, đã tổng hợp tại [FINAL_EXPERIMENT_SUMMARY.md](FINAL_EXPERIMENT_SUMMARY.md). Ảnh chụp, URL từng lần nộp, thời điểm nộp và trạng thái accepted không có trong repo; vì vậy bảng này ghi điểm đã được cung cấp, không xác nhận các trường còn thiếu. File và manifest của các vòng Optimal nằm trong `experiments/deep_optimization/`; không thay đổi submission V6/V7.

| Submission | File (khi xác định được) | Public ROC-AUC | Private ROC-AUC |
|---|---|---:|---:|
| MLP | Chưa đối chiếu tên file | 0.94320 | 0.93858 |
| XGBoost | Chưa đối chiếu tên file | 0.94603 | 0.94246 |
| ML/DL Ensemble | Chưa đối chiếu tên file | 0.94678 | 0.94290 |
| Optimized Rank Ensemble | Chưa đối chiếu tên file | 0.94658 | 0.94245 |
| CV Ensemble | Chưa đối chiếu tên file | 0.94638 | 0.94242 |
| Optimal V1 | `final_submission_optimal_v1_round6.csv` | 0.94951 | 0.94619 |
| Optimal V2 | `final_submission_optimal_v2.csv` | 0.94970 | 0.94702 |
| Optimal V3 | `final_submission_optimal_v3.csv` | 0.94957 | 0.94710 |
| Optimal V4 | `final_submission_optimal_v4.csv` | 0.94978 | 0.94718 |
| Optimal V5 | `final_submission_optimal_v5.csv` | 0.94976 | 0.94723 |
| **Optimal V6** | `final_submission_optimal_v6.csv` | 0.95017 | **0.94746** |
| **Optimal V7** | `final_submission_optimal_v7.csv` | **0.95024** | 0.94738 |

**Cách đọc:** Public và Private là ROC-AUC trên hai phần test ẩn khác nhau do Kaggle chấm; không có threshold phân lớp. Đây không phải số đo trên split nội bộ `stratified-holdout-v1-seed42-val20-34abc885ee94`. V6 có Private cao nhất trong 12 điểm được cung cấp; V7 có Public cao nhất. So với V6, V7 tăng Public 0.00007 và giảm Private 0.00008. Các chênh lệch nhỏ không xác định nguyên nhân hay độ chắc chắn thống kê. V6/V7 refit full data nên không gán lại holdout/OOF cũ cho artifact cuối.

**Dữ liệu dùng cho báo cáo và slide:** [bảng CSV](../experiments/evaluation/model_analysis/kaggle_submissions.csv) và [biểu đồ Public/Private](../experiments/evaluation/model_analysis/kaggle_scores.png). Bảng CSV sao lại đúng 12 điểm trên, không phải bản xuất trực tiếp từ Kaggle.
