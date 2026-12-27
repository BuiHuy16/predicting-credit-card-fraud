# Giai đoạn 1–2 · Dữ liệu, tiền xử lý và đánh giá

[Mục lục](00_STUDY_ROADMAP.md) · Tiên quyết F1–F3. Các phép tính minh họa dùng số giả lập.

## D1 · Bài toán Kaggle, schema và EDA

**Mục tiêu · 60 phút · P1.** Đọc được ý nghĩa một hàng, phân biệt quan sát thống kê và giả thuyết nghiệp vụ.

- Kaggle Playground S6E11 yêu cầu xếp hạng giao dịch bằng CSV `id,is_fraud`. Train có 699.960 hàng và 11.689 fraud (≈1,67%), test có 299.984 hàng và nhãn ẩn. ID chỉ dùng đối chiếu hàng.
- **Số tiền, thời điểm và hành vi.** `amount_usd` là số tiền, `account_balance_usd` là số dư, `hours_since_last_txn` là khoảng thời gian từ giao dịch trước, `txn_count_last_24h` là tần suất gần đây, `distance_from_home_km` là khoảng cách tới nhà, `card_age_months` và `customer_age` là tuổi thẻ theo tháng và tuổi khách hàng, `cvv_retry_count` đếm lần thử CVV, `velocity_score` là điểm nhịp giao dịch, `time_of_day_hour` và `day_of_week` biểu diễn giờ và thứ, `merchant_risk_score` là điểm rủi ro đơn vị bán, `prior_disputes` là tranh chấp trước đó. Công thức sinh các điểm tổng hợp không nằm trong pipeline.
- **Bối cảnh và cờ.** `merchant_category` là nhóm ngành, `card_type` là loại thẻ, `auth_method` là cách xác thực, `channel` là kênh, `device_type` là loại thiết bị. Sáu cờ báo giao dịch nước ngoài, merchant mới, dùng VPN, lệch quốc gia IP, lệch billing/shipping và dấu hiệu scam do AI tạo. Kiểm tra thời điểm có được hai biến `merchant_risk_score` và `is_ai_generated_scam_attempt` trước khi suy rộng sang thực tế.
- **EDA.** Audit đã ghi không có missing, vô cực, dòng trùng, ID trùng hoặc giao ID train/test. Notebook kiểm tra phân phối, tương quan Pearson (tuyến tính), Spearman (thứ hạng), outlier theo IQR và KS giữa hai tập. IQR=Q₃−Q₁, mốc trên thường là Q₃+1.5IQR. KS dùng khoảng cách lớn nhất giữa hai CDF thực nghiệm. Tương quan và tỷ lệ theo nhóm gợi ý feature, chưa xác lập nguyên nhân. Gift Cards có fraud rate 7,30%, IP mismatch 16,50%. Không có khóa thời gian/khách hàng đáng tin cậy để suy ra khả năng dự đoán theo thời gian hay nhóm.

**Ví dụ và tự kiểm.** Với Q₁=10 và Q₃=30, tính mốc 60. Giao dịch trên mốc có nhất thiết sai? Nếu nhóm có 2 fraud trên 10 hàng, tỷ lệ 20% có đủ để chặn giao dịch không? **Qua bài** khi tự vẽ 13 số / 5 chuỗi / 6 bool, nói rõ nguồn số liệu và hai giới hạn.

**Đọc code.** Tìm schema và validator, mở các cell audit/EDA đã lưu. [Loader](../../src/data/loading.py) · [Notebook](../../notebooks/01_eda.ipynb) · [Audit](../01_DATA_ANALYSIS.md)

## D2 · Holdout, cross-validation và leakage

**Mục tiêu · 60 phút · P1.** Từ D1 và F3, theo dấu tập hàng nào được thấy tại từng lần fit.

- Split 80/20 stratified giữ tỷ lệ nhãn, seed 42. Repo xếp ID bằng hash theo từng lớp và nạp danh sách ID đã lưu. Phần 559.968 train có 9.351 fraud, holdout 139.992 có 2.338. Seed giúp lặp lại cách chọn hàng. Artifact ID mới là căn cứ đối chiếu split.
- K-fold cho mỗi hàng một lượt làm validation. Stratified K-fold cố giữ tỷ lệ lớp ở mỗi fold. OOF prediction của hàng i lấy từ model fit trên các fold khác. Trước refit, outer fold chia phần 80%. Inner fold bên trong mỗi outer train dành cho encoding hàng train. Mapping cho outer validation/holdout/test học từ dữ liệu fit tương ứng.
- **Ví dụ.** Outer validation là D. Outer train A,B,C chia inner, dùng nhãn A,B để tạo feature phụ thuộc nhãn cho C. Để transform D, học mapping từ A,B,C. Việc xem label D khi chọn mô hình qua nhiều vòng vẫn có thể làm phép so sánh lạc quan, dù từng transformer tuân thủ split.

**Tự kiểm.** Vẽ thêm holdout H và Kaggle test K. Đánh dấu H được xem ở bước chọn phương án nào và khi nào đi vào tập fit ở V6/V7. **Qua bài** khi giải thích được OOF và tại sao cross-fit tầng meta chưa đủ để chứng minh độc lập toàn quy trình.

**Đọc code.** `create_validation_ids`, `load_split`, phần vòng 5 fold ở trainer CV. [Split](../../src/data/splitting.py) · [CV](../../src/training/final_cv_ensemble.py) · [Protocol](../02_VALIDATION_PROTOCOL.md)

## D3 · Encoding, scaling, imputation và class weight

**Mục tiêu · 65 phút · P1.** Từ D2 và F2, tính bằng tay một feature và giải thích ranh giới fit/transform.

- Điền median cho số, mode cho chuỗi/bool. StandardScaler dùng z=(x−μ_train)/σ_train. Với μ=10, σ=2, x=14 thành 2. Logistic/MLP nhạy với thang đầu vào. Split cây dựa trên thứ tự và ngưỡng nên giữ thang số gốc. One-hot tạo cột chỉ báo và xử lý category mới với `ignore`. Ordinal gán mã nguyên; trong cây, mã −1 đại diện category chưa gặp và ngưỡng chia trên thứ tự mã có thể gom các category theo thứ tự nhân tạo.
- Smoothed target encoding dùng (s+αp)/(n+α), s là số fraud của nhóm, n là số hàng, p là prior train. Ví dụ s=2, n=4, p=0.02, α=20 cho 0.10. Nhóm hiếm bị kéo mạnh về prior. OOF loại nhãn của chính hàng khỏi thống kê dùng tạo cho hàng đó. Fallback cho key chưa thấy dùng prior. Chuỗi của pipeline Phase 1 dùng α=20, digit trong Phase 2 dùng 30.
- Class weight tăng ảnh hưởng lớp dương trong hàm mục tiêu. Với BCE có `pos_weight`=w, chỉ hạng −y log(p) nhân w. Ví dụ cùng p=0.5, w=10 thì loss hàng dương ≈6.93, hàng âm ≈0.693. Giữ nguyên số hàng và tỷ lệ validation/test.

**Tự kiểm.** Tính encoding khi n=0 và khi n=100 với fraud rate nhóm 50%, rồi giải thích vì sao không fit scaler trên test. **Qua bài** khi tự mô tả feature cho category cũ/mới trên cả Logistic, cây và MLP.

**Đọc code.** Tìm `make_tree_preprocessor`, `make_linear_preprocessor`, `_smoothed_target_mapping`. Tài liệu triển khai cũ mô tả cây one-hot. Source hiện tại và LaTeX ghi ordinal. [Cây và Logistic](../../src/models/ml.py) · [Transformer](../../src/models/ml_features.py) · [MLP preprocessor](../../src/data/preprocessing.py) · [Mô tả cũ](../03_MODEL_IMPLEMENTATION.md) · [LaTeX](../../reports/main.tex)

## D4 · Metric, threshold và calibration

**Mục tiêu · 65 phút · P1.** Từ D1–D3, tính metric trên vài hàng và bảo vệ lựa chọn ROC-AUC.

- TP, FP, TN, FN đếm các cặp nhãn/dự đoán. Accuracy=(TP+TN)/n, precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2TP/(2TP+FP+FN). ROC vẽ TPR theo FPR=FP/(FP+TN). AUC là tỷ lệ cặp dương–âm xếp đúng, cặp hòa tính nửa. PR vẽ precision theo recall. AP cộng (Rᵢ−Rᵢ₋₁)Pᵢ ở các mức recall, khác cách lấy diện tích hình thang.
- **Ví dụ.** Score giảm dần 0.9,0.8,0.4,0.1 với nhãn 1,0,1,0. Ba trong bốn cặp xếp đúng → AUC 0.75. AP=(1+2/3)/2≈0.833. Ngưỡng 0.5 cho TP=1, FP=1, TN=1, FN=1. Nếu dịch tất cả score xuống để chúng dưới 0.5 mà giữ thứ tự, AUC/AP giữ nguyên và recall thành 0.
- Calibration hỏi trong nhóm dự báo 0.2 có khoảng 20% fraud hay không. Binning và reliability diagram có thể kiểm tra trên dữ liệu độc lập. Rank score dùng để sắp thứ tự, cần kiểm tra riêng trước khi dùng như xác suất. Threshold vận hành phụ thuộc chi phí/công suất xử lý cảnh báo.

**Tự kiểm.** Tính lại ví dụ ở ngưỡng 0.4 và nêu tác động của lớp hiếm lên precision. **Qua bài** khi tự tính được ROC-AUC/AP và phân biệt score Kaggle với chỉ số tại ngưỡng.

**Đọc code.** `compute_metrics`, xem `>=0.50` và `average_precision_score`. [Metrics](../../src/evaluation/metrics.py) · [Bảng đánh giá](../04_MODEL_EVALUATION.md)
