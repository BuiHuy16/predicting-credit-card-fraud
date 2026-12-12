# Triển khai mô hình

Tài liệu này mô tả giai đoạn xây dựng mô hình cơ sở. Quá trình cải tiến V1–V7 nằm ở [05_MODEL_OPTIMIZATION.md](05_MODEL_OPTIMIZATION.md).

## Tiền xử lý và hợp đồng dữ liệu

[`src/data/loading.py`](../src/data/loading.py), [`splitting.py`](../src/data/splitting.py) và [`preprocessing.py`](../src/data/preprocessing.py) đọc dữ liệu, dùng cùng danh sách validation ID và tạo biến đổi cho từng nhóm đặc trưng. Biến số được impute; Logistic Regression và MLP dùng scaling, còn nhánh cây không cần scaling số. Biến chuỗi được impute và one-hot với `handle_unknown="ignore"`; biến boolean được impute. Transformer chỉ fit trên train partition. [`src/models/ml_features.py`](../src/models/ml_features.py) chứa feature engineering cho pipeline ML.

## Machine Learning

[`src/models/ml.py`](../src/models/ml.py) xây dựng năm họ mô hình theo [`configs/ml.yaml`](../configs/ml.yaml):

| Mô hình | Cách dùng trong dự án | Cấu hình cơ sở |
|---|---|---|
| Logistic Regression | Baseline tuyến tính; log-odds là tổ hợp tuyến tính của các đặc trưng đã mã hóa | `C=1`, `solver=lbfgs`, `max_iter=1000`, `class_weight=balanced` |
| Random Forest | Trung bình xác suất từ nhiều cây để biểu diễn quan hệ phi tuyến | 100 cây, `max_depth=12`, `min_samples_leaf=5`, `class_weight=balanced_subsample` |
| XGBoost | Cộng dần cây boosting để tối ưu dự đoán | 1.000 estimators tối đa, `learning_rate=0.03`, `max_depth=6`, early stopping 50 vòng |
| LightGBM | Boosting cây cho dữ liệu bảng | 1.000 estimators tối đa, `learning_rate=0.03`, `num_leaves=63`, early stopping 50 vòng |
| CatBoost | Boosting cây, được thử như một ứng viên khác | 1.000 iterations tối đa, `learning_rate=0.03`, `depth=6`, early stopping 50 vòng |

Các giá trị trong bảng là cấu hình cơ sở, không đại diện cho mọi run tối ưu. `src/training/train_ml.py` tạo run, metric, prediction và manifest; `src/prediction/predict_ml.py` dùng artifact đã lưu để suy luận. Các manifest trong `experiments/ml/run_manifests/` ghi chính xác từng lần chạy.

`src/models/ml.py` lắp estimator với preprocessing và feature engineering theo config; `src/training/train_ml.py` fit, đo metric và lưu artifact. Logistic Regression dùng `z = β₀ + Σβⱼxⱼ`, rồi `p = 1/(1+e^(−z))`; log loss có regularization được điều chỉnh bởi `C=1`. Đây là baseline tuyến tính sau one-hot. Random Forest fit 100 cây trên mẫu bootstrap và lấy trung bình xác suất; `max_depth=12`, `min_samples_leaf=5` giới hạn cây, còn `balanced_subsample` đặt trọng số lớp theo bootstrap.

XGBoost, LightGBM và CatBoost xây mô hình cộng dần dạng `Fₘ(x) = Fₘ₋₁(x) + ηhₘ(x)`: cây mới sửa lỗi theo objective của từng thư viện. Ba estimator cụ thể được dựng trong `src/models/ml.py`; chúng khác cách xây cây và xử lý feature nên phải so trên cùng split. XGBoost và LightGBM cơ sở dùng early stopping 50 vòng trên validation; số cây hữu hiệu có thể thấp hơn mức 1.000 trong config. CatBoost cũng có thiết lập early stopping. Run manifest lưu tham số và kết quả thực tế của từng lượt fit.

Trong pipeline này, **XGBoost** dùng gradient và đạo hàm bậc hai của loss để chọn split, có regularization trên cây; `XGBClassifier` nhận `max_depth=6`, `subsample=0.8` và `colsample_bytree=0.8` từ `configs/ml.yaml`. **LightGBM** gom giá trị vào histogram và thường mở rộng lá có gain lớn nhất; giới hạn `num_leaves=63` kiểm soát độ phức tạp bên cạnh `learning_rate=0.03`. **CatBoost** dùng cơ chế boosting có thứ tự để giảm prediction shift và cây đối xứng; run cơ sở đặt `depth=6`, `iterations=1000`. Tuy nhiên, `MLPipeline` đưa feature qua `make_tree_preprocessor()` trước khi fit, gồm one-hot cho cột chuỗi; thí nghiệm này không dùng trực tiếp cơ chế mã hóa categorical native của CatBoost. Khác biệt thuật toán không tự bảo đảm mô hình nào thắng trên dữ liệu này.

## Deep Learning

[`src/models/mlp.py`](../src/models/mlp.py) định nghĩa mạng nhiều lớp perceptron trên vector đã tiền xử lý. Baseline v2 dùng hai hidden layer `[128, 64]` và dropout `0.20` theo [`configs/dl_v2.yaml`](../configs/dl_v2.yaml). [`src/training/train_dl.py`](../src/training/train_dl.py) dùng `BCEWithLogitsLoss`, Adam, batch size 4096, learning rate 0,001 và early stopping theo validation ROC-AUC. Với logit (z), xác suất đầu ra là (1/(1+e^{-z})); loss nhận logit để tránh tính sigmoid hai lần. Các run thay learning rate, dropout hoặc positive weight được lưu ở `experiments/dl/` cùng config và train log. `src/prediction/predict_dl.py` chỉ dùng checkpoint và preprocessor của cùng run khi tạo submission.

Trong `FraudMLP`, các lớp Linear, activation và dropout biến vector đã tiền xử lý thành một logit. Loss nhị phân cho mỗi hàng là `−y log σ(z) − (1−y) log(1−σ(z))`; `BCEWithLogitsLoss` tính từ logit ổn định hơn. `train_dl.py` lưu checkpoint tốt nhất theo validation ROC-AUC và dừng sớm nếu không cải thiện ít nhất `0.0001` trong 3 epoch. MLP v1 và v2 có cùng hai hidden layer, dropout, batch size và optimizer. Khác biệt quan trọng là [`configs/dl.yaml`](../configs/dl.yaml) tạm loại `merchant_risk_score` và `is_ai_generated_scam_attempt`, còn v2 đưa lại cả hai (`temporarily_excluded_features: []`). Vì vậy không quy chênh lệch v1/v2 cho thay đổi kiến trúc.

Ở mỗi batch, `train_dl.py` gọi `optimizer.zero_grad()`, tính logit và loss, rồi `loss.backward()` để backpropagation áp dụng quy tắc dây chuyền qua các lớp Linear/activation và tính gradient `gₜ = ∂L/∂θ`. `optimizer.step()` dùng Adam: `mₜ = β₁mₜ₋₁ + (1−β₁)gₜ`, `vₜ = β₂vₜ₋₁ + (1−β₂)gₜ²`, hiệu chỉnh bias rồi cập nhật `θₜ = θₜ₋₁ − η m̂ₜ/(√v̂ₜ + ε)`. Config v2 đặt `learning_rate=0.001`, `weight_decay=0.0`; các hệ số Adam còn lại dùng mặc định của PyTorch. Validation chạy không cập nhật gradient và dùng ROC-AUC để chọn checkpoint, khác với loss dùng cho bước cập nhật.

## Kết hợp dự đoán

[`src/prediction/ensemble.py`](../src/prediction/ensemble.py) ghép prediction theo ID và thử trung bình xác suất hoặc rank trước khi xuất CSV. [`src/training/final_cv_ensemble.py`](../src/training/final_cv_ensemble.py) tạo ứng viên cross validation riêng, gồm nhiều base model và logistic stack. Trọng số/ứng viên được chọn trên dữ liệu nội bộ; điểm Kaggle được báo cáo riêng tại [06_KAGGLE_RESULTS.md](06_KAGGLE_RESULTS.md).

Probability ensemble tính `p(x) = Σwₘpₘ(x)` với `wₘ ≥ 0` và `Σwₘ = 1`. Rank ensemble thay từng `pₘ` bằng rank chuẩn hóa `(rankₘ−1)/(n−1)` trước khi cộng; score kết quả dùng tốt cho xếp hạng nhưng không mặc nhiên là xác suất đã hiệu chuẩn. `ensemble.py` tìm trọng số trên validation sau khi kiểm tra ID/nhãn; `final_cv_ensemble.py` tạo OOF 5 outer fold và thử logistic meta-model trên base prediction. Các trọng số thực nghiệm được đối chiếu trong [04_MODEL_EVALUATION.md](04_MODEL_EVALUATION.md).
