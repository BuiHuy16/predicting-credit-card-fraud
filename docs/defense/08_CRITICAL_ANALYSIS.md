# Giai đoạn 8 · Phân tích và phản biện khoa học

[Mục lục](00_STUDY_ROADMAP.md). Trả lời một câu theo thứ tự: kết luận, phép đo, căn cứ và điều còn chưa biết.

## C1 · Đọc bốn vùng điểm và phân tích lỗi

**Mục tiêu · 65 phút · P1 · Tiên quyết D4, M5, L4, O7.** Khi nêu “cao nhất”, gắn với metric, tập và nhóm ứng viên. So nội bộ trên cùng split, xem AP đi cùng AUC. [Bảng Phase 1](../04_MODEL_EVALUATION.md) · [Ledger Phase 2](../../experiments/comparison/final_results.csv) · [Đủ 12 submission](../06_KAGGLE_RESULTS.md)

| Mốc | OOF AUC | Holdout AUC | Public/Private AUC |
|---|---:|---:|---:|
| XGBoost mở rộng / submission XGBoost | — | 0.943388 | 0.94603 / 0.94246 |
| Probability ML/DL | — | 0.943525 | 0.94678 / 0.94290 |
| Optimized Rank | — | 0.944010 | 0.94658 / 0.94245 |
| CV Rank | 0.946629 | 0.943855 | 0.94638 / 0.94242 |
| V1 vòng 6 | 0.948943 | 0.945997 | 0.94951 / 0.94619 |
| V2 | 0.949599 | 0.946724 | 0.94970 / 0.94702 |
| V3 | 0.949737 | 0.946788 | 0.94957 / 0.94710 |
| V4 | 0.949976 | 0.946940 | 0.94978 / 0.94718 |
| V5 | 0.950294 | 0.947018 | 0.94976 / 0.94723 |
| V6 | — | — | 0.95017 / **0.94746** |
| V7 | — | — | **0.95024** / 0.94738 |

OOF nằm trên phần 80% với mỗi hàng do model ngoài fold của nó dự đoán. Holdout là 20% còn lại của train gốc, đã được quan sát trong quá trình chọn. Public và Private dùng hai phần test ẩn của cuộc thi, Public hiển thị trong cuộc thi, Private dùng khi chốt. Nhóm không có nhãn test để phân tích subgroup hoặc tái tính CI test. Việc xem Public và việc compare nhiều submission giới hạn cách diễn giải. V6/V7 đưa holdout cũ vào các fold refit, cho nên không điền lại ô trống bằng điểm phiên bản cũ.

**Ví dụ.** Chênh V7−V6 là +0.00007 Public và −0.00008 Private. Ở XGBoost mở rộng, TP=712, FP=252, FN=1.626 → precision≈0.739, recall≈0.305 tại ngưỡng 0.50. Gain feature và gap train–validation hỗ trợ chẩn đoán, chưa cho biết nguyên nhân bỏ sót. Train AUC của LightGBM mở rộng 0.986389, holdout 0.943060. Giải thích dấu hiệu overfitting bên cạnh giới hạn chọn holdout.

**Tự kiểm/qua bài.** Nhắm mắt kể bốn vùng điểm và một so sánh hợp lệ cho mỗi vùng. Giải thích vì sao CV ensemble holdout thấp hơn Optimized Rank mà OOF nhìn cao hơn mức holdout trước đó. [Bảng gap](../../experiments/evaluation/model_analysis/ml_train_validation_gap.csv) · [Metric MLP](../../experiments/evaluation/model_analysis/dl_validation_threshold_metrics.csv)

## C2 · Bootstrap, stacking và thiên lệch chọn mô hình

**Mục tiêu · 65 phút · P1 · Tiên quyết D2, O5.** V5 stack tăng holdout AUC khoảng 0.000079 so với V4, CI 95% [−0.000134, 0.000369], theo 120 lần paired stratified bootstrap. Lấy lại có hoàn lại trong mỗi lớp, cùng chỉ số hàng cho cả hai model, tính Δᵦ = AUCᵦ(V5)−AUCᵦ(V4), rồi lấy các phân vị 2.5%, 97.5%. Ví dụ một mẫu bootstrap dương [A,A,C] và âm [B,D,D] phải dùng cho cả hai model. CI chứa 0 cho thấy chưa đủ căn cứ xác lập gain dương. CI có điều kiện trên hai model và tập đánh giá đã dùng; nhiều vòng chọn ứng viên có thể làm đánh giá lạc quan.

**Vẽ leakage gián tiếp.** Giả sử meta-validation là fold A, meta-train dùng base OOF của fold B. Model base tạo score cho B có thể fit trên A. Vì vậy nhãn A có đường ảnh hưởng gián tiếp qua feature của meta-train. Cross-fit tầng meta ngăn việc lấy cùng hàng làm target meta-train và meta-validation trong một lần fit, nhưng đường phụ thuộc base vẫn tồn tại. Nested CV dùng outer test fold hoàn toàn riêng. Toàn bộ chọn feature, model, hyperparameter và stack nằm trong outer train của lần đó.

**Tự kiểm/qua bài.** Trong 90 giây bảo vệ quyết định refit kiến trúc V4 dù V5 cao hơn trên holdout. Nêu CI chứa 0, thiết kế đánh giá của stack và việc V5 vẫn là submission hợp lệ riêng. [Mã bootstrap](../../src/training/optimal_v5_significance.py) · [CI JSON](../../experiments/deep_optimization/optimal_v5/round19_significance.json) · [Protocol](../02_VALIDATION_PROTOCOL.md)

## C3 · Giới hạn ngoại suy, đối chiếu nguồn và hướng phát triển

**Mục tiêu · 55 phút · P1 · Tiên quyết C1–C2, I3.** Nêu giới hạn cụ thể cùng cách kiểm tra nếu nghiên cứu tiếp. Split theo thời gian và khách hàng cần timestamp, group ID đáng tin cậy; kiểm tra availability tại thời điểm score và drift; chọn ngưỡng theo chi phí phản ánh FP, FN, hạn mức đội vận hành; kiểm tra calibration và ablation trên tập đánh giá độc lập. Đây là hướng nghiên cứu và điều kiện triển khai thực tế. **Ví dụ.** Chi phí FN=100, FP=1, với 1.626 FN và 252 FP thì tổng chi phí minh họa là 162.852; chỉ chọn ngưỡng sau khi có giả định chi phí và validation phù hợp.

| Trường hợp cần đối chiếu | Cách trình bày có căn cứ |
|---|---|
| Tài liệu mô tả cây one-hot, source hiện tại ordinal | Dẫn `make_tree_preprocessor` và LaTeX. Khi phát biểu về một run lịch sử, kiểm tra transformer/config của chính run đó. [Mô tả](../03_MODEL_IMPLEMENTATION.md) · [Mã](../../src/models/ml.py) · [LaTeX](../../reports/main.tex) |
| Optimized Rank AP | Manifest xuất ghi 0.4961603336, manifest CV ghi mốc cũ 0.4961579350. Chưa xác minh nguyên nhân, ghi số theo nguồn và phạm vi. [Manifest xuất](../../experiments/comparison/optimized_submission_manifest.json) · [Manifest CV](../../experiments/comparison/final_cv_ensemble_seed42/manifest.json) |
| CV summary cũ và điểm Kaggle | Summary của lượt chạy ghi chưa nộp, bảng Kaggle sau đó có điểm và ảnh của CSV CV. [CV summary](../../experiments/comparison/final_cv_ensemble_seed42/summary.md) · [Kaggle](../06_KAGGLE_RESULTS.md) |
| Log “OOF” trong ML predict | Code xuất dự đoán `split.X_validation` trên holdout. Dùng ngữ nghĩa ở code và split, tránh gọi kết quả đó là cross-validation. [Predict ML](../../src/prediction/predict_ml.py) |
| Dữ liệu và tái lập | README ghi dữ liệu từng có cục bộ. Checkout khảo sát chỉ có placeholder trong raw. Notebook lưu output và bundle chứa sample. Hash CSV khớp từ saved predictions; khả năng train lại toàn bộ chưa được chứng minh. [README](../../README.md) · [Tái lập](../07_REPRODUCIBILITY.md) |
| Học phần | Repo có báo cáo và minh chứng nộp Kaggle. Chưa xác minh rubric, lịch vấn đáp, trạng thái nộp và chấm học phần. [Bối cảnh](../../context.md) |

**Tự kiểm/qua bài.** Chọn ba câu trong báo cáo, nói câu nào có số liệu, câu nào chỉ nêu giả thuyết. Thử phản biện “điểm Kaggle đã chứng minh dùng được ở ngân hàng” bằng ít nhất ba điều kiện kiểm tra cụ thể. [Báo cáo PDF](../../reports/main.pdf)
