# Giai đoạn 5 · Feature engineering và Integration

[Quay lại lộ trình](00_STUDY_ROADMAP.md).

## E1 · Giải thích feature engineering Phase 1

**Mục tiêu · 55 phút · P1 · Tiên quyết D1–D3, M2.** Đọc được từng nhóm feature và xác định nguồn thống kê.

| Nhóm | Trực giác và ví dụ tính tay |
|---|---|
| Cờ, tỷ số và tốc độ | Hai cờ bật cho tổng 2. Tỷ lệ tiền là amount/(max(balance,0)+1). Burst là velocity×txn_count/(max(hours,0)+0.1), tốc độ suy ra dùng distance với cùng mẫu số giờ. |
| Theo nhóm | Z-score amount theo merchant, tần suất channel/device và từng category. Với amount 80, mean nhóm 50, std 15 thì z=2. Nhóm chưa có cần giá trị dự phòng. |
| Chu kỳ và log | Sin/cos của góc 2π·hour/24 giúp 23h gần 0h hơn với 12h. Log1p dùng cho số tiền, số dư, khoảng cách, giờ, count và velocity sau khi chặn giá trị âm theo code. |
| Tương tác | CVV retry × merchant risk, amount × merchant risk, velocity × foreign, distance × IP mismatch. Thể hiện tình huống hai tín hiệu cùng xuất hiện. |
| Target encoding | Mỗi cột chuỗi có thống kê tỷ lệ fraud làm mượt. Hàng train nhận encoding OOF; validation/test dùng mapping chỉ fit từ train tương ứng. |

**Đọc code.** Dùng `ENGINEERED_NUMERIC_FEATURES`, `fit`, `fit_transform`, `transform` để phân biệt công thức chi tiết, mapping và fallback. Tìm feature chỉ dùng x của hàng và feature cần thống kê từ dữ liệu fit. [Feature engineer](../../src/models/ml_features.py) · [Test OOF](../../tests/test_ml_pipeline.py)

**Tự kiểm.** Tự mô tả rủi ro nếu fit z-score và tần suất trên cả test hoặc tính target mean trước split. **Qua bài** khi truy được một cột mới từ raw đến ma trận đưa vào estimator và giải thích chính xác phạm vi fit.

## E2 · Probability, rank và tìm trọng số

**Mục tiêu · 65 phút · P1 · Tiên quyết D4, L5.** Ghép dự đoán đúng ID trước khi tính score. Với Σw=1, score xác suất là Σwₘpₘ. Rank average thay pₘ bằng thứ hạng chuẩn hóa và chỉ giữ trật tự trong từng stream. Hòa dùng rank trung bình. Một biến đổi đơn điệu giữ AUC của từng stream, nhưng cộng score trước/sau biến đổi có thể đổi thứ tự của ensemble.

- **Ví dụ.** Trên hai hàng A,B, stream 1 cho (0.9,0.6), stream 2 cho (0.1,0.15). Probability 50/50 xếp A cao hơn. Với rank 50/50 hai hàng hòa. Phase 1 dùng (r−1)/(n−1), còn V6/V7 dùng r/n.
- **Grid.** 0.05 tương ứng 20 đơn vị. Bốn thành phần đều dương, số cách chia nguyên dương là C(19,3)=969. Bộ trọng số XGB/Cat/LGB/MLP lần lượt 0.40/0.30/0.25/0.05 cho probability và 0.30/0.30/0.35/0.05 cho optimized rank. Holdout ROC-AUC 0.943525 và 0.944010. Hai kết quả đi cùng bối cảnh feature/ứng viên khác nhau. Kaggle lại cho Probability ML/DL Private 0.94290 cao hơn Optimized Rank 0.94245.
- **Đọc đúng mốc.** `ensemble.py` còn có hàm tối ưu rank cho nhánh so sánh, trong đó `ensemble_results.json` là snapshot khác. Tra manifest lựa chọn để chứng minh xuất xứ CSV đã nộp. [Weight search](../../experiments/comparison/ensemble_selection.json) · [Optimized rank](../../experiments/comparison/optimized_submission_manifest.json) · [Code Integration](../../src/prediction/ensemble.py)

**Tự kiểm.** Nếu một CSV đảo hai ID mà score hợp lệ, ensemble sai ở đâu? Tính tay một blend và nêu vì sao grid trọng số dương chưa đo ablation MLP. **Qua bài** khi chỉ ra được rank formula, nguồn trọng số và điều kiện so sánh.

## E3 · CV ensemble, stacking và model diversity

**Mục tiêu · 65 phút · P1 · Tiên quyết D2, E2.** Tách ba thao tác: tạo base OOF, lấy trung bình prediction fold cho holdout/test, fit tầng meta trên các cột OOF. Phase 1 CV dùng năm fold chung trong phần train 80%, mỗi fold bốn model. CV rank đạt OOF AUC 0.946629 và holdout 0.943855. CV probability 0.943705 holdout, CV logistic stack 0.943498. CV rank thắng trong nhóm CV, đứng dưới Optimized Rank 0.944010 trên holdout.

**Ví dụ.** Hàng H có p của 5 fold [0.1,0.2,0.3,0.4,0.5], mean 0.3. Với stacking hai stream, meta có thể học σ(b+w₁p₁+w₂p₂). V5 dùng logit chuẩn hóa thay p và có protocol riêng ở O5. Diversity có ích khi stream xếp đúng các cặp khác nhau. Rank giảm ảnh hưởng khác thang score, probability giữ mức chênh score, stacking linh hoạt hơn nhưng có thêm nguy cơ chọn quá khớp hoặc leakage tầng meta.

**Tự kiểm.** Vẽ OOF matrix N×4, prediction holdout của 5 fold và vector sau blend. Nếu bỏ MLP, thiết kế so sánh cùng fold và kiểm soát việc tối ưu lại trọng số. **Qua bài** khi giải thích được tại sao chọn rank trong nhóm CV và vì sao chưa kết luận refit CV tốt nhất toàn Phase 1. [CV code](../../src/training/final_cv_ensemble.py) · [CV manifest](../../experiments/comparison/final_cv_ensemble_seed42/manifest.json) · [Đánh giá](../04_MODEL_EVALUATION.md)
