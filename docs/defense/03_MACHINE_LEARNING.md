# Giai đoạn 3 · Machine Learning Phase 1

[Quay lại lộ trình](00_STUDY_ROADMAP.md). Kết quả trong chương là holdout cố định của nhóm 7 run ngày 30/11. Giá trị YAML là cấu hình tham chiếu, hãy mở manifest để truy đúng run. [YAML](../../configs/ml.yaml) · [Run ML](../../experiments/ml/run_manifests/) · [Metric](../04_MODEL_EVALUATION.md)

## M1 · Logistic Regression

**Mục tiêu · 45 phút · P1 · Tiên quyết F1–F3, D3.** Giải thích baseline tuyến tính. Fit chọn w,b làm giảm BCE và L2. Khi predict, p=σ(wᵀx+b). Tăng một đơn vị xⱼ làm odds nhân exp(wⱼ) khi giữ nguyên feature khác. Điều này mô tả mô hình và phụ thuộc vào phép scale. Baseline nhanh và hệ số dễ đọc, nhưng ranh giới tuyến tính trong không gian feature đã biến đổi cần feature tương tác để biểu diễn nhiều quan hệ phi tuyến.

**Ví dụ.** wⱼ=ln 2 thì odds gấp đôi. Từ p=0.2, odds 0.25, sau thay đổi odds 0.5 → p=1/3. **Repo.** `C=1`, lbfgs, tối đa 1.000 vòng, class weight balanced. Holdout ROC-AUC/AP 0.939222/0.473676. Đây là mốc so sánh. [build_model và preprocessing](../../src/models/ml.py)

**Tự kiểm.** C nhỏ hơn tác động gì lên regularization? Vẽ vì sao hai cờ với hiệu ứng chỉ xuất hiện khi cùng bật cần tương tác. **Qua bài** khi giải thích được odds, sigmoid, mục đích baseline và một giới hạn bằng lời.

## M2 · Decision Tree, Bagging và Random Forest

**Mục tiêu · 55 phút · P1 · Tiên quyết D3, F3.** Theo dõi split và xác suất ở lá. Cây xét ngưỡng feature để giảm impurity, Gini=1−Σpₖ². Gain là impurity cha trừ trung bình có trọng số impurity con. Predict đi từ gốc xuống lá. Cây sâu dễ nhạy với nhiễu. Bagging fit nhiều cây trên bootstrap, forest ngẫu nhiên hóa feature ứng viên để giảm tương quan. Predict lấy trung bình xác suất lá.

**Ví dụ.** Nút có 2 fraud và 2 legit → Gini 0.5. Hai lá thuần gain 0.5, chia thành hai lá cùng tỷ lệ 50% gain 0. **Repo.** 100 cây, depth 12, min_samples_split 10, min_samples_leaf 5, balanced_subsample. AUC/AP 0.924625/0.357432, train AUC 0.965167. Gap 0.040543 theo độ làm tròn báo cáo. Đây là baseline phi tuyến, kết quả holdout thấp trong bộ run so sánh. [Pipeline cây](../../src/models/ml.py) · [Gap CSV](../../experiments/evaluation/model_analysis/ml_train_validation_gap.csv)

**Tự kiểm.** Trung bình ba lá cho p=0.2,0.8,0.1. Tại sao bootstrap đơn thuần chưa chắc tạo diversity đủ lớn? **Qua bài** khi vẽ được quá trình fit/predict và phân biệt bagging với boosting.

## M3 · Boosting và Gradient Boosting

**Mục tiêu · 45 phút · P1 · Tiên quyết M2, F1–F3.** Mô tả mô hình cộng tuần tự. Fₘ(x)=Fₘ₋₁(x)+ηhₘ(x). Cây mới xấp xỉ hướng giảm loss. Với binary log loss, negative gradient đối với logit là y−p. Predict cộng điểm từ các cây theo η rồi chuyển logit qua sigmoid nếu dùng binary logistic objective.

**Ví dụ.** Hai hàng cùng p=0.3, y lần lượt 1 và 0, pseudo-residual lần lượt +0.7 và −0.3. η nhỏ làm mỗi cây thay đổi score ít hơn. Số cây, độ sâu, subsampling và early stopping kiểm soát chi phí và khả năng khớp dữ liệu. Các thư viện ở M4–M5 khác nhau về cách chọn split, tăng trưởng cây và biểu diễn feature.

**Tự kiểm.** Chính xác thứ gì được “sửa” ở bước tiếp theo? Nếu tăng số cây và hạ η, kết quả có chắc tốt hơn? **Qua bài** khi tự tái hiện hai bước cập nhật và chỉ được chỗ truyền validation để early stopping. [Fit ML](../../src/models/ml.py)

## M4 · XGBoost và LightGBM

**Mục tiêu · 60 phút · P1 · Tiên quyết M3.** Tách trực giác chung và khác biệt triển khai.

- **XGBoost.** Với logistic objective, gradient g=p−y, Hessian h=p(1−p). Với tổng G,H trong một lá và phạt L2 λ, điểm lá trong minh họa là −G/(H+λ). Split tốt tăng gain sau phạt. Nếu G=−2,H=3,λ=1, lá cộng 0.5 trước learning rate. Hyperparameter chính gồm depth, η, số cây, sample hàng/cột, regularization và `scale_pos_weight`. Base YAML đặt depth 6, LR 0.03, 1.000 estimators, sample hàng/cột 0.8, early stopping 50. AUC/AP 0.942850/0.488621, feature mở rộng đạt 0.943388/0.492438, AUC cao nhất của model đơn trong bảng Phase 1.
- **LightGBM.** Histogram giảm số điểm cắt cần xét, chiến lược leaf-wise ưu tiên lá có gain cao. Minh họa hai lá gain 3 và 1, vòng tách tiếp chọn lá gain 3 khi được phép. `num_leaves`, `min_child_samples`, depth, bins và LR điều khiển độ phức tạp. Base YAML đặt 63 lá, LR 0.03, tối đa 1.000 estimators, early stopping 50. AUC/AP 0.942481/0.487108, mở rộng 0.943060/0.488550. Gap lớn giúp đặt câu hỏi overfitting. Một stream riêng vẫn có thể mang thông tin cho ensemble.

**Tự kiểm.** Phân biệt độ sâu, số lá và số cây. Tính điểm lá khi tăng λ gấp đôi. Vì sao metric validation dùng để dừng cần cùng split? **Qua bài** khi nối được một hyperparameter với mô hình, run cụ thể và trade-off. [Build và early stopping](../../src/models/ml.py) · [YAML](../../configs/ml.yaml)

## M5 · CatBoost và cách chọn mô hình Phase 1

**Mục tiêu · 45 phút · P1 · Tiên quyết M3–M4, D2.** Giải thích ordered target statistics như lý thuyết và đối chiếu pipeline. Ý tưởng permutation là thống kê category cho một hàng chỉ dùng các hàng đứng trước, giảm việc nhãn của nó đi vào feature. Ví dụ A có nhãn lần lượt 1,0,1, hàng thứ ba thấy lịch sử (1,0). CatBoost thường dùng cây đối xứng với cùng quy tắc split ở một độ sâu. Predict cộng đóng góp cây. Với input chuỗi đã được ordinal hóa và không khai báo categorical native trong pipeline Phase 1, không quy thành tích cho native categorical handling.

**Repo.** Base YAML depth 6, LR 0.03, tối đa 1.000 iterations, early stopping 50. Holdout 0.942661 AUC và 0.492784 AP. AUC thấp hơn XGBoost mở rộng nhưng AP nhỉnh hơn trên cùng holdout, nên phải nói rõ metric. Trong blend, một mô hình có thể hữu ích nếu lỗi khác nhau. Cơ sở chọn trọng số ở chương E2. [YAML](../../configs/ml.yaml) · [Pipeline](../../src/models/ml.py) · [Báo cáo Phase 1](../../reports/main.tex)

**Tự kiểm.** Tìm cột hay tham số cần có nếu dùng categorical native. Khi bỏ CatBoost, thiết kế so sánh nào cho phép quy mức chênh lệch cho việc loại stream? **Qua bài** khi mô tả được CatBoost ở cả mức lý thuyết và code thực tế, rồi xếp các kết quả theo AUC hoặc AP mà không trộn hai thước đo.
