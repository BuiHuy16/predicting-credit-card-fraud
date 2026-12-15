# Hướng dẫn học và vấn đáp: Dự đoán gian lận thẻ tín dụng

Tài liệu này đi từ một dòng giao dịch đến tệp nộp V6/V7. Mỗi mục tách phần **nguyên lý** khỏi **lần chạy của nhóm**. Các ví dụ số có ghi “giả sử” dùng để tập tính tay. Các bảng kết quả dùng số đã lưu và được làm tròn. [Báo cáo LaTeX](../paper/main.tex) là bản tổng hợp. Khi cần xác định một cấu hình thực sự chạy, hãy mở manifest của lần chạy và xem hàm khởi tạo mô hình. Một tệp YAML có thể mô tả cấu hình mặc định hoặc một vòng sàng lọc khác.

- [1. Dữ liệu và giao thức đánh giá](#1-dữ-liệu-và-giao-thức-đánh-giá)
- [2. Phase 1 — Mô hình cơ sở](#2-phase-1--mô-hình-cơ-sở)
- [3. Phase 2 — V1 đến V7](#3-phase-2--v1-đến-v7)
- [4. Từ mô hình đến submission V6/V7](#4-từ-mô-hình-đến-submission-v6v7)
- [5. Chuẩn bị vấn đáp](#5-chuẩn-bị-vấn-đáp)

## 1. Dữ liệu và giao thức đánh giá

### 1.1. Một dòng mô tả gì?

Tập có nhãn gồm 699.960 giao dịch, trong đó 11.689 là gian lận (khoảng 1,67%). Test Kaggle có 299.984 giao dịch với nhãn ẩn. `is_fraud` là nhãn 0/1. `id` dùng để chia và đối chiếu dự đoán. Mô hình nhận 24 đặc trưng gốc. Ý nghĩa dưới đây mô tả nội dung các cột. Các điểm tổng hợp như `velocity_score` có sẵn trong dữ liệu và pipeline không tái tạo công thức sinh chúng. Kiểu cột và kiểm tra đầu vào nằm trong [`loading.py`](../src/data/loading.py), ở `FEATURE_COLUMNS`, `validate_train()` và `validate_test()`.

| Cột | Ý nghĩa |
|---|---|
| `amount_usd` | Số tiền giao dịch, USD |
| `hours_since_last_txn` | Số giờ kể từ giao dịch trước |
| `txn_count_last_24h` | Số giao dịch trong 24 giờ gần nhất |
| `distance_from_home_km` | Khoảng cách từ nhà, km |
| `card_age_months` | Tuổi thẻ tính theo tháng |
| `customer_age` | Tuổi khách hàng |
| `account_balance_usd` | Số dư tài khoản, USD |
| `cvv_retry_count` | Số lần thử lại mã CVV |
| `velocity_score` | Điểm mô tả cường độ giao dịch |
| `time_of_day_hour` | Giờ trong ngày |
| `day_of_week` | Mã ngày trong tuần |
| `merchant_risk_score` | Điểm rủi ro của đơn vị chấp nhận thanh toán |
| `prior_disputes` | Số tranh chấp trước đó |
| `merchant_category` | Ngành hàng của đơn vị chấp nhận thanh toán |
| `card_type` | Loại thẻ được ghi trong dữ liệu, ví dụ Mastercard |
| `auth_method` | Phương thức xác thực, ví dụ OTP hoặc không xác thực |
| `channel` | Kênh giao dịch, ví dụ POS |
| `device_type` | Loại thiết bị, ví dụ iPhone |
| `is_foreign_transaction` | Cờ giao dịch nước ngoài |
| `is_new_merchant` | Cờ đơn vị chấp nhận thanh toán mới |
| `used_vpn` | Cờ sử dụng VPN |
| `ip_country_mismatch` | Cờ quốc gia theo IP không khớp |
| `billing_shipping_mismatch` | Cờ thông tin thanh toán và giao hàng không khớp |
| `is_ai_generated_scam_attempt` | Cờ về nỗ lực lừa đảo bằng nội dung do AI tạo theo dữ liệu |

EDA cho thấy nhóm có `ip_country_mismatch` có tỷ lệ gian lận 16,50% và nhóm không xác thực có 6,44%. Hai nhóm có thể chồng lấp. Những tỷ lệ này giúp đặt giả thuyết về đặc trưng. Để triển khai thực tế, cần xác minh các điểm rủi ro và cờ như `is_ai_generated_scam_attempt` có sẵn **trước lúc chấm giao dịch**. Cột giờ và ngày trong tuần không thay thế timestamp đầy đủ và `id` giao dịch không thay thế định danh khách hàng. Xem [phân tích dữ liệu](01_DATA_ANALYSIS.md) và phần Hạn chế trong [báo cáo](../paper/main.tex).

### 1.2. Holdout, outer fold và inner fold

[`splitting.py`](../src/data/splitting.py) có `create_validation_ids()` sắp các ID **trong từng lớp** theo SHA-256 của `seed|label|id`, chọn khoảng 20% mỗi lớp. Kết quả không phụ thuộc thứ tự dòng khi tạo danh sách. Các lần chạy đọc danh sách cố định bằng `load_split()`, từ [`validation_ids_seed42.csv`](../experiments/validation/validation_ids_seed42.csv). Hàm kiểm tra ID duy nhất, ID holdout thuộc train, nhãn hợp lệ và cả hai phần có đủ hai lớp. `DataSplit` tách `X`, `y` và ID. Split ID là `stratified-holdout-v1-seed42-val20-34abc885ee94`.

```text
699.960 giao dịch có nhãn, 11.689 gian lận
├─ 559.968 train, 9.351 gian lận
│  ├─ Phase 1 đơn: fit pipeline và mô hình trên phần này
│  └─ CV/V1–V5: chia 5 outer fold, lần lượt giữ một fold để dự đoán OOF
│     ├─ 4 outer fold để học mô hình và map dùng khi suy luận
│     │  └─ Chia 5 inner fold để mã hóa các hàng của outer train
│     └─ 1 outer fold để dự đoán, dùng map từ 4 outer fold còn lại
└─ 139.992 holdout, 2.338 gian lận
   └─ So sánh mô hình, chọn checkpoint/trọng số hoặc kiểm tra điều kiện chấp nhận

299.984 test Kaggle → dự đoán → chấm Public và Private trên hai phần test ẩn
```

Cross validation (CV) lặp qua các fold, mỗi lượt đổi phần giữ lại. Với 5 outer fold, một lượt V1–V5 có khoảng 447.974 hàng để fit. **Out-of-fold (OOF)** ghép các điểm vào đúng vị trí gốc, mỗi hàng nhận điểm từ mô hình của lượt giữ hàng đó lại. Holdout và test nằm ngoài vòng CV này, nên có thể lấy trung bình 5 xác suất cho mỗi hàng. Điểm OOF của toàn bộ vectơ ghép có thể khác trung bình của 5 AUC vì AUC trên vectơ ghép còn so các cặp thuộc hai fold khác nhau. Trong repo, 3-fold thường dùng để sàng lọc và 5-fold để xác nhận. So một điểm 3-fold với một điểm 5-fold không cô lập được hiệu ứng của mô hình.

**Hai tầng chia phục vụ hai việc.** Outer fold tạo dự đoán OOF của *mô hình*. Inner fold tạo giá trị target encoding của *đặc trưng train*. Ví dụ, khi outer F5 giữ lại, ta chỉ dùng F1–F4 để tạo map. Ngay trong F1–F4, nếu một hàng nằm ở inner I2, map của hàng đó chỉ dùng I1, I3, I4, I5. Hàng F5, holdout và test được tra map học từ toàn bộ outer train. Xem [`MLFeatureEngineer.fit_transform()`](../src/models/ml_features.py) và [`optimal_v2.encode()`](../src/training/optimal_v2.py).

### 1.3. Tiền xử lý và ranh giới rò rỉ

| Kiểu dữ liệu | Logistic Regression / MLP Phase 1 | Cây Phase 1 và XGBoost chữ số |
|---|---|---|
| Số | Điền median, `StandardScaler` | Điền median, giữ thang đo |
| Phân loại | Điền mode, one-hot. Mức chưa gặp cho vectơ 0 ở nhóm cột tương ứng | Điền mode, `OrdinalEncoder`, mức chưa gặp mang mã −1 |
| Nhị phân | Đổi sang 0/1, điền mode | Đổi sang 0/1, điền mode |

Median là trung vị và mode là giá trị phổ biến nhất. Với chuẩn hóa $z=(x-\mu)/\sigma$, $x$ là giá trị của một cột, $\mu$ và $\sigma$ là trung bình và độ lệch chuẩn học trên train. Giả sử train có $\mu=100,\sigma=20$ thì số tiền 140 thành $2$ ở cả holdout lẫn test. Cây tách theo ngưỡng nên có thể dùng giá trị 140 trực tiếp. `OrdinalEncoder` gán mã số và có thể tạo thứ tự nhân tạo cho danh mục. EBM V4/V7 nhận danh mục dạng `nominal` theo nhánh riêng, giải thích ở §3.4.

Đoạn trích trong [`src/models/ml.py`](../src/models/ml.py), `MLPipeline.fit()`:

```python
if self.feature_engineer is not None:
    X_train = self.feature_engineer.fit_transform(X_train, y_train)
    if X_val is not None:
        X_val = self.feature_engineer.transform(X_val)

self.preprocessor.fit(X_train)
X_train_trans = self.preprocessor.transform(X_train)
```

1. Feature engineering học thống kê từ train và tạo target encoding cho train bằng inner fold.
2. `transform(X_val)` chỉ dùng map đã học. Nó không nhận `y_val`.
3. Bộ điền thiếu, bộ chuẩn hóa và encoder cũng học từ train. Khi suy luận, `MLPipeline.predict_proba()` chạy lại chuỗi `transform` rồi chuyển ma trận sang estimator. MLP dùng [`make_preprocessor()`](../src/data/preprocessing.py) thông qua [`train_baseline()`](../src/training/train_dl.py), tách `fit_transform` và `transform` tương tự.

Ví dụ rò rỉ trực tiếp: một mã danh mục chỉ xuất hiện ở một giao dịch gian lận. Nếu tính tỷ lệ theo khóa trên toàn train rồi gán lại cho chính giao dịch, giá trị mã hóa đã nhìn thấy nhãn của nó. Inner fold loại hàng đó khỏi phép tính. Việc **căn chỉnh ID** là kiểm tra khác: ghép nhầm điểm của giao dịch A với nhãn B cũng làm phép đo sai. Xem `load_and_validate_val_predictions()` trong [`ensemble.py`](../src/prediction/ensemble.py) và kiểm tra ID/nhãn trong [`optimal_v5_meta.py`](../src/training/optimal_v5_meta.py).

Holdout vẫn được dùng để chọn mô hình và dừng sớm trong Phase 1, rồi dùng lại qua nhiều vòng. Điều đó tạo rủi ro thiên lệch lựa chọn dù phép tiền xử lý đúng. Stacking V5 còn có đường phụ thuộc nhãn gián tiếp (§3.5). Chia phân tầng theo giao dịch giữ tỷ lệ lớp, nhưng không kiểm tra được khả năng tổng quát hóa sang thời điểm hoặc khách hàng mới. V6/V7 dùng lại holdout cũ để huấn luyện một số thành phần, nên các điểm holdout V1–V5 không đại diện cho hai tệp nộp cuối.

### 1.4. Đọc ROC-AUC, AP và ngưỡng

- **ROC-AUC** đo tỷ lệ cặp gồm một giao dịch gian lận và một giao dịch hợp lệ được xếp đúng thứ tự, với hòa tính nửa điểm. Giả sử fraud có điểm `0,8; 0,4`, hợp lệ có `0,6; 0,4`. Có bốn cặp, hai thắng, một hòa và một thua, AUC $=(2+0,5)/4=0,625$. Một phép biến đổi tăng nghiêm ngặt giữ nguyên thứ tự và AUC của một vectơ.
- **Average Precision (AP)** trong repo là `average_precision_score`. Tại ngưỡng thứ $k$ theo điểm giảm dần, $P_k$ là precision, $R_k$ là recall. $AP=\sum_k(R_k-R_{k-1})P_k$. Với thứ tự nhãn `[1,0,1,0]` và điểm khác nhau, hai lần recall tăng đều là $1/2$, precision tương ứng $1$ và $2/3$, AP $=5/6$. Trường `pr_auc` trong artifact lưu AP theo tổng này. Tích phân hình thang là cách tính khác.
- **Ngưỡng 0,50** biến xác suất đầu ra thành quyết định. $\mathrm{Precision}=TP/(TP+FP)$, $\mathrm{Recall}=TP/(TP+FN)$, $\mathrm{FPR}=FP/(FP+TN)$ và $F_1=2PR/(P+R)$ với $P,R$ là precision, recall. TP là gian lận phát hiện đúng, FP là báo động nhầm, FN là gian lận bỏ sót, TN là hợp lệ dự đoán đúng. Luôn đo các chỉ số này tại một ngưỡng cụ thể. Với tỷ lệ gian lận 1,67%, dự đoán mọi hàng hợp lệ đã có accuracy 98,33% và recall bằng 0.

[`compute_metrics()`](../src/evaluation/metrics.py) tính AUC/AP trên điểm trước, sau đó lấy `(y_score_arr >= threshold)` để tính ma trận nhầm lẫn. Trên holdout, XGBoost mở rộng có AUC 0,943388 và tại ngưỡng 0,50 có 712 TP, 252 FP, 1.626 FN, 137.402 TN. Recall $=712/2338\approx0,3045$. Điểm xếp hạng cao vẫn đi kèm nhiều ca bỏ sót ở ngưỡng này. Xem [artifact đánh giá](../experiments/evaluation/model_analysis/ml_train_validation_gap.csv).

## 2. Phase 1 — Mô hình cơ sở

### 2.1. Đọc luồng huấn luyện ML một lần

[`train_single_model()`](../src/training/train_ml.py) đọc cấu hình, lấy `DataSplit`, gọi `build_model()` rồi `pipeline.fit()`. Sau fit, `predict_fraud_probability()` lấy cột của lớp 1 để tính metric và ghi dự đoán holdout/test. [`build_model()`](../src/models/ml.py) chọn estimator và bộ xử lý, rồi cập nhật mặc định bằng `user_params`. Do đó `n_estimators=500` trong mặc định của hàm không phải 500 cây cho run có YAML đặt 1.000. Với boosting, `MLPipeline.fit()` truyền holdout đã transform vào `eval_set` để dừng sớm theo AUC. Các lượt CV và Phase 2 có quy trình riêng.

Các run cơ sở ngày `20261130` là `183832` LR, `183917` RF, `183951` XGBoost, `184010` LightGBM và `184059` CatBoost. Hai run mở rộng là `191040` XGBoost, `191111` LightGBM. Xem cấu hình [`ml.yaml`](../configs/ml.yaml), [manifest các lượt ML](../experiments/ml/run_manifests), [bảng kết hợp dự đoán](../experiments/comparison/ensemble_model_comparison.csv) và [phân tích khoảng cách train–holdout](../experiments/evaluation/model_analysis/ml_train_validation_gap.csv). Các giá trị depth, tốc độ học và số cây dưới đây là cấu hình ghi nhận. Giải thích tác dụng của tham số không đồng nghĩa nhóm đã chứng minh giá trị đó tối ưu.

### 2.2. Logistic Regression

**Nguyên lý.** Từ vectơ đã xử lý $x=(x_1,\ldots,x_d)$ gồm $d$ cột, tính $z=\beta_0+\sum_{j=1}^d\beta_jx_j$, rồi $\hat p=\sigma(z)=1/(1+e^{-z})$. $\beta_0$ là hệ số chặn và $\beta_j$ là trọng số cột thứ $j$. $z$ là log-odds, tức $\log(\hat p/(1-\hat p))$. Biên ở ngưỡng 0,5 là $z=0$. Với nhãn $y\in\{0,1\}$, log loss $\ell=-y\log\hat p-(1-y)\log(1-\hat p)$ phạt mạnh dự đoán tự tin nhưng sai. Mô hình tối thiểu hóa log loss có trọng số lớp và phạt L2 tỉ lệ với $\sum_j\beta_j^2$. `C` là nghịch đảo độ mạnh điều chuẩn, $C$ nhỏ làm hạn chế trọng số nhiều hơn.

**Tính tay.** Giả sử $\beta_0=-2$, trọng số số tiền đã chuẩn hóa là $0,6$, trọng số cờ quốc gia IP không khớp là $1,1$. Nếu hai đầu vào là $2$ và $1$ thì $z=-2+0,6\cdot2+1,1=0,3$, $\hat p\approx0,574$. Nếu đúng là gian lận thì loss $=-\log(0,574)\approx0,555$. Hệ số $1,1$ là mức cộng vào log-odds trong ví dụ, chưa nói gì về nguyên nhân gian lận.

**Code và cấu hình.** `build_model()` gọi `make_linear_preprocessor(scale_numeric=True)`, truyền ma trận đã chuẩn hóa/one-hot vào `LogisticRegression(**default_params)`. Đoạn chọn trọng số lớp trong [`ml.py`](../src/models/ml.py):

```python
if handle_imbalance:
    default_params["class_weight"] = "balanced"
default_params.update(user_params)
estimator = LogisticRegression(**default_params)
```

`balanced` gán trọng số lớp $w_c=N/(2N_c)$, với $N$ là số hàng train, $N_c$ là số hàng lớp $c$. Lớp gian lận hiếm có trọng số lớn hơn. `lbfgs` cập nhật hệ số bằng phương pháp gần đúng thông tin độ cong để giảm loss. Run dùng `C=1`, `max_iter=1000` là trần số bước tối ưu, `random_state=42` có trong cấu hình. Không có bằng chứng ở run này về một lượt dò `C` riêng.

**Kết quả.** Holdout AUC/AP **0,939222/0,473676**, AUC train 0,943450. Mốc tuyến tính mạnh với chênh AUC khoảng 0,00423. Hạn chế là hiệu ứng cộng tuyến tính trên log-odds sau biến đổi, trừ khi đưa tương tác vào đặc trưng. Tại ngưỡng 0,50 có recall 0,8507 nhưng precision 0,1071. Trọng số lớp cũng có thể làm điểm lệch khỏi xác suất đã hiệu chuẩn.

### 2.3. Random Forest

**Nguyên lý.** Mỗi cây học trên một mẫu bootstrap (lấy hàng có hoàn lại); khi tìm phép chia tại một nút, xét một tập con đặc trưng ngẫu nhiên. Với Gini $I=1-\sum_c p_c^2$, $p_c$ là tỷ lệ lớp $c$ tại nút (có trọng số nếu huấn luyện có trọng số). Cây ưu tiên làm giảm độ hỗn tạp có xét kích thước hai nút con. Rừng trả $\hat p(x)=B^{-1}\sum_{b=1}^{B}T_b(x)$, $B$ là số cây và $T_b$ là xác suất lớp 1 của lá mà hàng đi tới. Bootstrap và chọn tập con đặc trưng làm các cây bớt giống nhau, giúp trung bình có thể giảm phương sai.

**Tính tay.** Giả sử nút có 10 hàng, 4 fraud, Gini $1-0,4^2-0,6^2=0,48$. Chia thành hai nhóm 5 hàng, một bên 4 fraud/1 hợp lệ, bên kia 5 hợp lệ. Gini có trọng số sau chia $0,5\cdot0,32+0,5\cdot0=0,16$, giảm 0,32. Khi dự đoán, nếu ba lá từ ba cây cho $0,1;0,3;0,5$, rừng cho $0,3$.

**Code và cấu hình.** `build_model()` dùng `make_tree_preprocessor()` rồi `RandomForestClassifier(**default_params)`. Đoạn `if handle_imbalance: default_params["class_weight"] = "balanced_subsample"` trong [`ml.py`](../src/models/ml.py) dùng tỷ lệ lớp của **từng mẫu bootstrap**. Run dùng 100 cây, depth tối đa 12, cần ít nhất 10 mẫu để thử tách nút và 5 mẫu mỗi lá, seed 42, `n_jobs=-1` cho song song. Ba giới hạn kích thước điều khiển độ chi tiết của cây, không có bằng chứng đây là cấu hình tốt nhất qua dò lưới.

**Kết quả.** Holdout AUC/AP **0,924625/0,357432**, train AUC 0,965167. Cây biểu diễn quan hệ phi tuyến và tương tác, nhưng run này chênh train–holdout khoảng 0,04054 và giảm so với LR. Nhóm dùng RF làm đối chứng, không đưa vào tổ hợp bốn mô hình.

### 2.4. XGBoost

**Nguyên lý.** Gradient boosting thêm cây tuần tự. Ở vòng $m$, $F_m(x)=F_{m-1}(x)+\eta h_m(x)$, trong đó $F_m$ là điểm thô sau $m$ cây, $h_m$ là giá trị lá do cây mới trả và $\eta$ là tốc độ học. Với logistic loss, $p_i=\sigma(F(x_i))$, gradient $g_i=p_i-y_i$ và đạo hàm bậc hai $h_i=p_i(1-p_i)$ của hàng $i$ theo điểm thô. Với trọng số hàng, cả hai được nhân trọng số tương ứng. Mỗi lá $j$ tổng hợp $G_j=\sum_{i\in j}g_i$, $H_j=\sum_{i\in j}h_i$. Với phạt L2 hệ số $\lambda$ và bỏ qua L1, giá trị lá tối ưu xấp xỉ $-G_j/(H_j+\lambda)$. Mô hình dùng mức giảm mục tiêu khi tách lá, có tính tới phạt độ phức tạp, để chọn split.

**Tính tay.** Giả sử một lá có hai hàng với $p=0,25$, nhãn 1 và 0. $G=-0,75+0,25=-0,50$, $H=2\cdot0,25\cdot0,75=0,375$. Nếu $\lambda=1$ thì lá trả $0,50/1,375\approx0,364$. Với $\eta=0,03$, điểm thô tăng khoảng 0,0109. Cây làm việc trên gradient của mô hình hiện tại, vì vậy cùng giao dịch có thể nhận hiệu chỉnh khác ở vòng sau.

**Code và cấu hình.** Sau ordinal encoding và điền thiếu, `build_model()` khởi tạo `XGBClassifier`. Trong [`MLPipeline.fit()`](../src/models/ml.py), nhánh XGBoost chạy:

```python
self.estimator.set_params(early_stopping_rounds=early_stopping_rounds)
self.estimator.fit(
    X_train_trans,
    y_train,
    eval_set=[(X_val_trans, y_val)],
    verbose=False,
)
```

Run cơ sở và mở rộng đều đặt tối đa 1.000 cây, depth 6, `learning_rate=0.03`, lấy 80% hàng (`subsample`) và 80% cột theo cây (`colsample_bytree`), seed 42, dừng sau 50 vòng không cải thiện AUC. AUC là **chỉ số chọn vòng**, còn gradient huấn luyện đến từ loss nhị phân. `handle_imbalance=false`, nên không bật giá trị `DEFAULT_SCALE_POS_WEIGHT` của wrapper. Giá trị 2,3 thuộc cấu hình cây nông Phase 2.

**Kết quả.** Cơ sở **0,942850/0,488621**, mở rộng **0,943388/0,492438** AUC/AP holdout. Đây là mô hình đơn có AUC holdout cao nhất trong bảng Phase 1. Khả năng học tương tác giúp vượt mốc tuyến tính, nhưng tăng AUC do cả bộ đặc trưng chỉ khoảng 0,000538 và còn bỏ sót nhiều ở ngưỡng 0,50.

### 2.5. LightGBM

**Nguyên lý.** Cũng cộng cây theo gradient, LightGBM gom giá trị số vào các bin. Tại mỗi nút, histogram tích lũy gradient và độ cong theo bin, rồi xét các ranh giới giữa bin. Tăng cây theo lá (leaf-wise) ưu tiên lá có phép tách mang lại mức giảm loss lớn nhất trong các lá đang có. $F_m=F_{m-1}+\eta h_m$ có cùng ý nghĩa như XGBoost ở trên.

**Tính tay.** Giả sử có ba bin, tổng gradient là $[-1,2;0,1;1,1]$ và tổng độ cong là $[1;1;1]$. Cắt sau bin 1 cho hai lá có $G=-1,2$ và $1,2$, $H=1$ và $2$. Trong minh họa bỏ phạt, điểm tách tỉ lệ với $1,2^2/1+1,2^2/2=2,16$. Cắt sau bin 2 cho $G=-1,1$ và $1,1$, $H=2$ và $1$, điểm $1,815$. Cắt sau bin 1 tốt hơn trong ví dụ. Nếu một lá ở nhánh khác có lợi ích lớn hơn, leaf-wise có thể tách lá kia trước dù hai lá khác độ sâu.

**Code và cấu hình.** `build_model()` tạo `LGBMClassifier`; [`MLPipeline.fit()`](../src/models/ml.py) tạo `lgb_early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)` rồi truyền `eval_metric="auc"` và `callbacks=callbacks`. Run dùng `num_leaves=63` giới hạn số lá, `max_depth=-1` không đặt trần độ sâu riêng, 1.000 cây tối đa, rate 0,03, 50 vòng kiên nhẫn, `colsample_bytree=0.8`, `subsample=0.8` trong cấu hình. Khi đọc `subsample`, cần kiểm tra cả tần suất bagging. YAML và wrapper cơ sở không đặt `subsample_freq`, nên chỉ từ dòng 0,8 không thể kết luận run đã lấy lại mẫu hàng mỗi vòng. Run này cũng không bật trọng số lớp.

**Kết quả.** Cơ sở **0,942481/0,487108**, mở rộng **0,943060/0,488550** AUC/AP holdout. Cách chọn lá giúp dồn độ phức tạp vào vùng cần học, nhưng cấu hình mở rộng có AUC train 0,986389, cách holdout khoảng 0,04333. Nhánh vẫn được dùng trong tổ hợp đã chọn theo holdout. Khoảng cách train–holdout không đo độ bất định của điểm.

### 2.6. CatBoost

**Nguyên lý.** Với cây đối xứng, mọi nút cùng độ sâu dùng một điều kiện. Hai điều kiện nhị phân tạo địa chỉ lá theo hai bit. Ordered Boosting là cách giảm thiên lệch gradient bằng thứ tự mẫu, ở đó dự đoán dùng để tính gradient của một hàng chỉ dựa trên tiền tố đứng trước. Ordered target statistics là cơ chế riêng để mã hóa hạng mục dựa trên nhãn trong tiền tố. Hai ý tưởng đều dùng thứ tự nhưng một cái tác động lên gradient, cái kia tác động lên đầu vào.

**Tính tay.** Giả sử tầng 1 kiểm tra `amount_usd > 100`, tầng 2 ở cả hai nhánh kiểm tra `cvv_retry_count > 0`. Giao dịch 120 USD, CVV chưa nhập lại đi tới lá `(1,0)`. Nếu lá trả $0,7$ thì với $\eta=0,03$ điểm thô tăng $0,021$. Để hiểu thống kê có thứ tự, giả sử trước một giao dịch đã có 3 hàng cùng nhóm, 1 fraud, prior 0,02 và hệ số làm mượt 2. Tỷ lệ cho hàng hiện tại là $(1+2\cdot0,02)/(3+2)=0,208$, không dùng nhãn của chính nó. Đây là minh họa nguyên lý, không phải phép tiền xử lý của run cơ sở.

**Code và cấu hình.** [`build_model()`](../src/models/ml.py) gọi `make_tree_preprocessor()` và `CatBoostClassifier(**default_params)`. `MLPipeline.fit()` chuyển `eval_set=(X_val_trans, y_val)`, `early_stopping_rounds=50`. Cấu hình `iterations=1000`, `depth=6`, rate 0,03, metric AUC, seed 42. `handle_imbalance=false`. Đầu vào danh mục được ordinal encode chung với các cây, không truyền `cat_features` và không đặt `boosting_type` trong run. Khi thuyết trình, có thể giải thích Ordered Boosting như nguyên lý của thư viện, nhưng không gán điểm run cho native categorical encoding hay một chế độ boosting chưa xác nhận.

**Kết quả.** Holdout AUC/AP **0,942661/0,492784**. AP cao hơn hai booster cơ sở còn lại, AUC thấp hơn XGBoost cơ sở. Cây đối xứng giới hạn mẫu chia có thể học. Run có chênh AUC khoảng 0,00786 và được giữ trong ensemble theo kết quả chung của tổ hợp.

### 2.7. MLP (mạng nơ ron nhiều lớp)

**Nguyên lý.** Mỗi lớp ẩn tính $a_\ell=\mathrm{Dropout}(\max(0,W_\ell a_{\ell-1}+b_\ell))$, với $a_0=x$ là đầu vào, $a_\ell$ là vectơ kích hoạt tầng $\ell$, $W_\ell$ là ma trận trọng số, $b_\ell$ là bias. ReLU giữ phần dương và đưa phần âm về 0. Dropout trong lúc học đặt ngẫu nhiên một phần kích hoạt về 0 và scale phần giữ lại theo nghịch đảo xác suất giữ. Khi `eval()` thì dropout tắt. Lớp cuối cho một logit $z$ và suy luận dùng $\sigma(z)$.

**Tính tay.** Giả sử một neuron nhận $(2,-1)$, có trọng số lần lượt là $0,5$ và $0,7$, bias $0,1$. Tín hiệu trước ReLU là $1-0,7+0,1=0,4$, nên ReLU trả $0,4$. Khi suy luận, nếu neuron đầu ra chỉ dùng kích hoạt này với trọng số 2 và bias −1, $z=-0,2$, $\hat p\approx0,450$. Với $y=1$, loss khoảng $0,798$ và đạo hàm theo logit $\hat p-y\approx-0,550$. Dấu âm cho thấy tối ưu có xu hướng nâng logit nếu chỉ xét hàng này. Backprop truyền gradient ngược qua các lớp bằng quy tắc dây chuyền.

Adam giữ trung bình động của gradient và bình phương gradient. Tại bước $t$, với gradient $g_t$, ta có $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ và $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$. $\beta_1,\beta_2$ điều khiển mức nhớ, phép bình phương và chia theo từng tham số. Sau hiệu chỉnh độ lệch ban đầu $\hat m_t=m_t/(1-\beta_1^t)$ và $\hat v_t=v_t/(1-\beta_2^t)$, cập nhật $\theta_t=\theta_{t-1}-\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon)$. $\theta$ là các trọng số và bias, $\eta$ là tốc độ học, $\epsilon$ tránh chia cho 0. Đây là cách cập nhật của optimizer, còn AUC holdout chỉ dùng để chọn checkpoint.

**Code.** [`FraudMLP`](../src/models/mlp.py) xếp `Linear → ReLU → Dropout` cho mỗi lớp ẩn, thêm `Linear(..., 1)` và kiểm tra output có shape `(batch, 1)`. [`train_baseline()`](../src/training/train_dl.py) dùng `make_split_preprocessor()` để xử lý cột bị loại tạm, tạo ma trận dense `float32`, chuẩn bị DataLoader và lặp batch. Đoạn sau trích từ vòng lặp, bỏ phần kiểm tra loss để tập trung vào thao tác cập nhật:

```python
optimizer.zero_grad(set_to_none=True)
logits = model(features)
loss = criterion(logits, target)
loss.backward()
optimizer.step()
```

Các bước lần lượt xóa gradient cũ, chạy forward, tính `BCEWithLogitsLoss` ổn định số trên logit, tính gradient và cập nhật Adam. Không áp sigmoid trước loss này vì loss đã kết hợp sigmoid bên trong. `evaluate()` dùng `torch.sigmoid(logits)` khi thu xác suất. [`predict_dl.py`](../src/prediction/predict_dl.py) đọc lại checkpoint và preprocessor, đưa test qua cùng thứ tự cột và tạo CSV.

**Cấu hình và quyết định.** Hai tầng ẩn 128/64, dropout mặc định 0,20, batch 4.096, tối đa 12 epoch, Adam, `weight_decay=0`, seed 42. Một epoch đi qua train một lượt. `patience=3`, `min_delta=0.0001` áp dụng cho **mốc dừng**, còn checkpoint được lưu khi AUC cao hơn mức tốt nhất trước đó, dù tăng ít hơn 0,0001. Hai mốc là hai biến trong `train_baseline()`. V1 dùng 52 chiều, loại tạm `merchant_risk_score` và `is_ai_generated_scam_attempt`. V2 đưa lại hai cột nên có 54 chiều với cùng kích thước tầng ẩn. MLP cơ sở dùng bộ tiền xử lý riêng, không đi qua `MLFeatureEngineer` của ML. Xem [`dl.yaml`](../configs/dl.yaml), [`dl_v2.yaml`](../configs/dl_v2.yaml) và cấu hình [dropout](../configs/dl_v2_dropout030.yaml), [tốc độ học](../configs/dl_v2_lr0005.yaml), [trọng số lớp](../configs/dl_v2_posweight.yaml).

| Lượt MLP | Thay đổi chính | Holdout AUC | Holdout AP |
|---|---|---:|---:|
| `baseline_v1` | Bỏ tạm 2 đặc trưng | 0,922535 | 0,425522 |
| `baseline_v2` | Trả lại 2 đặc trưng, rate 0,001 | 0,940256 | 0,478447 |
| `tune_dropout030_v2` | Dropout 0,30 | 0,940269 | 0,478175 |
| `tune_lr0005_v2` | Rate 0,0005 | **0,940281** | **0,479217** |
| `tune_posweight_v2` | Tăng trọng số lớp dương | 0,939942 | 0,476999 |

`make_criterion()` đặt `pos_weight=N_-/N_+` khi bật, với $N_-$ và $N_+$ là số hàng hợp lệ và fraud của train. Tỷ lệ $550617/9351\approx58,88$ nhân phần loss của nhãn dương. Nhánh này đạt recall 0,8550 ở 0,50 nhưng precision 0,1043 và 17.173 FP. Run rate 0,0005 được chọn vì AUC/AP nhỉnh nhất trong các cấu hình thử, checkpoint tốt nhất ở epoch 11. Gain AUC so với v2 khoảng 0,000026. Kiến trúc vẫn học được quan hệ phi tuyến và cung cấp một nguồn dự đoán để kết hợp, nhưng MLP đơn trong các run này xếp hạng kém hơn boosting. Số liệu và đường học ở [các lần chạy DL](../experiments/dl) và [bảng chỉ số theo ngưỡng](../experiments/evaluation/model_analysis/dl_validation_threshold_metrics.csv).

### 2.8. Feature Engineering trước Phase 2

[`MLFeatureEngineer`](../src/models/ml_features.py) thêm 28 cột. `fit()` học thống kê số tiền theo ngành hàng, tần suất đơn/cặp và map trung bình nhãn theo năm cột phân loại. `transform()` giữ cột gốc và tạo cột mới. `get_numeric_features()` chọn các cột số gốc và cột mới có mặt. Đây là mở rộng dùng trong hai run cây mở rộng và các cây của CV; các nhánh chữ số Phase 2 có cách tạo đặc trưng riêng.

| Nhóm cột | Đọc công thức và ví dụ |
|---|---|
| Cờ và tỷ số | `risk_flags_count` cộng 6 cờ. `amount_to_balance_ratio` lấy amount chia `max(balance,0)+1`; giả sử 200 USD và số dư 999 USD thì tỷ số 0,2. |
| So với nhóm | `amount_by_category_zscore` so amount với mean và độ lệch chuẩn của ngành hàng trên train, có thống kê toàn cục dự phòng. `channel_device_freq` tra tỷ lệ cặp kênh–thiết bị và khóa mới nhận 0. |
| Mức hoạt động | `velocity_burst_rate` lấy `velocity_score × txn_count_last_24h` chia `max(hours_since_last_txn,0)+0.1`. `impossible_travel_speed` dùng khoảng cách từ nhà chia cùng mẫu số, nên chỉ là đặc trưng đại diện, không đo tốc độ đi giữa hai giao dịch. |
| Chu kỳ, log và tương tác | `time_sin/time_cos` là sin/cos của $2\pi h/24$ với $h$ là giờ, giúp 23 giờ và 0 giờ gần nhau trong biểu diễn. Có sáu cột `log1p(max(x,0))` và ba tích `amount_x_merchant_risk`, `velocity_x_foreign_transaction`, `distance_x_ip_country_mismatch`. Code chia tích đầu tiên cho 100. |
| Tần suất và trung bình nhãn | Với danh mục $k$, tần suất là số hàng mang $k$ chia số hàng train. `target_enc_*` dùng $(s_k+20p)/(n_k+20)$ với $n_k$ là số hàng khóa $k$, $s_k$ số ca fraud và $p$ tỷ lệ fraud của phần học map. Nếu có 2 fraud/10 hàng và $p=0,02$, kết quả $(2+0,4)/30=0,08$, thay vì tỷ lệ thô 0,2. |

`_smoothed_target_mapping()` dùng `groupby(...).agg(["sum", "count"])`. `fit_transform()` ghi đè cột target encoding của train bằng giá trị tính từ inner fold. `transform()` cho validation/test tra map của toàn bộ phần train. Với khóa tần suất chưa gặp, giá trị là 0; khóa target encoding chưa gặp nhận prior. `transform()` chuyển NaN/Inf của cột mới về 0. Việc XGBoost và LightGBM tăng AUC khi chuyển sang cả bộ đặc trưng chưa cho biết cột nào có ích riêng.

### 2.9. Probability Ensemble, Rank Ensemble và CV Ensemble

Đặt $p_{im}$ là xác suất lớp 1 của mô hình $m$ cho hàng $i$, $w_m$ là trọng số không âm, tổng bằng 1. Probability Ensemble tính $s_i=\sum_m w_mp_{im}$. Rank Ensemble đổi mỗi cột xác suất thành thứ hạng trước khi tính tổng có trọng số. Thứ hạng tăng dần theo điểm. Với hai hàng đồng hạng ở vị trí 2 và 3, mỗi hàng nhận 2,5. [`to_percentile_rank()`](../src/prediction/ensemble.py) dùng $(r-1)/(n-1)$, $r$ là vị trí và $n$ là số giao dịch, kiểm tra vectơ có ít nhất hai phần tử và mọi điểm đều hữu hạn. CV và V3–V7 dùng dạng $r/n$. Trên cùng tập và với tổng trọng số bằng 1, hai cách chuẩn hóa cho thứ tự tương đương nếu được dùng nhất quán cho mọi cột. Xác suất và thứ hạng khác nhau vì xếp hạng bỏ qua khoảng cách giữa hai điểm.

**Tính tay.** Hai mô hình với trọng số $0,6/0,4$ cho ba giao dịch A, B, C các điểm `(0,9; 0,8; 0,1)` và `(0,1; 0,7; 0,8)`. Trung bình xác suất cho A, B, C lần lượt 0,58; 0,76; 0,38. Hai cột rank chuẩn hóa là `(1; 0,5; 0)` và `(0; 0,5; 1)`, nên điểm rank blend là 0,6; 0,5; 0,4. Cột mô hình thứ hai đảo thứ tự A và B đủ để xác suất blend chọn B, còn khi chỉ giữ thứ hạng và trọng số thì A đứng đầu.

| Tổ hợp Phase 1 | Thành phần và cách chọn | Holdout AUC/AP |
|---|---|---:|
| Probability | XGBoost cơ sở, CatBoost cơ sở, LightGBM cơ sở và MLP rate 0,0005. Trọng số 0,40/0,30/0,25/0,05. Giữ ứng viên có AUC cao nhất trong lưới dương bước 0,05. | 0,943525/0,494312 |
| Rank tối ưu | XGBoost và LightGBM **mở rộng**, CatBoost và MLP như trên. Trọng số 0,30/0,30/0,35/0,05. | 0,944010/0,496160 |
| CV Probability | Bốn cột xác suất từ CV, dùng trọng số 0,30/0,30/0,35/0,05 | 0,943705/0,496107 |
| CV Rank | Xếp hạng từng cột CV rồi trộn cùng trọng số | 0,943855/0,496070 |
| CV Logistic Stack | LR `C=1` học từ 4 cột OOF, có chia fold tầng hai | 0,943498/0,495522 |

Trên lưới dương, chia 1 thành 20 đơn vị rồi phân vào 4 trọng số, mỗi trọng số ít nhất 1 đơn vị. Có $\binom{19}{3}=969$ cách đặt ba vạch chia. Chênh lệch giữa hai dòng Probability và Rank tối ưu gồm cả việc đổi phiên bản hai mô hình cây. Manifest cho phép so riêng các ứng viên dùng cùng bộ mô hình mở rộng. Probability tốt nhất đạt 0,943809, Rank tốt nhất đạt 0,944010 trên cùng holdout, với trọng số được chọn riêng cho từng cách trộn. Đọc lịch sử trong [`ensemble_selection.json`](../experiments/comparison/ensemble_selection.json) và [`optimized_submission_manifest.json`](../experiments/comparison/optimized_submission_manifest.json). [`generate_simplex_grid()`](../src/prediction/ensemble.py), `optimize_rank_weights()` và `run_ensemble()` là đường triển khai rank dùng chung; khi mô tả lần chạy đã báo cáo, lấy lưới và thành phần từ manifest tương ứng.

**CV Ensemble tạo dữ liệu cho Phase 2.** Trong [`final_cv_ensemble.py`](../src/training/final_cv_ensemble.py), `fit_tree()` dùng feature engineering mỗi fold, đặt 508 vòng XGB, 432 vòng LightGBM và 999 vòng CatBoost theo lịch sử holdout; `fit_mlp()` huấn luyện 11 epoch, rate 0,0005, dropout 0,2. Outer validation không đi vào early stopping của các lượt này. `main()` gán dự đoán OOF vào chỉ số fold được giữ, cộng rồi lấy trung bình cho holdout và test, lưu ma trận bốn cột `oof`, `holdout`, `test` trong `aggregate_predictions.npz`. Rank CV được chọn theo holdout giữa các ứng viên CV đã xét. AUC/AP OOF của nó là 0,946629/0,508026, nhưng holdout AUC thấp hơn Rank tối ưu 0,000155. V1 dùng **các cột xác suất chưa rank** của artifact, không lấy vectơ rank tổng đã xuất đi nộp. Xem [manifest CV](../experiments/comparison/final_cv_ensemble_seed42/manifest.json).

## 3. Phase 2 — V1 đến V7

Các mức tăng nội bộ bên dưới thuộc ba bối cảnh: sàng lọc 3-fold, xác nhận 5-fold và holdout cố định. Bảng cuối mục này tổng hợp các phương án đã xuất. V6/V7 đổi dữ liệu huấn luyện nên được so trực tiếp trên các điểm submission đã ghi nhận, không gắn điểm validation cũ vào bản mới.

### 3.1. V1 — Cây nông và Digit Target Encoding

**Câu hỏi.** XGBoost mở rộng chỉ hơn XGBoost cơ sở 0,000538 trên holdout và một số cây có khoảng cách train–holdout lớn. Nhóm thử cây nông để giảm độ phức tạp và biến mẫu chữ số thành đặc trưng để cây tách được những nhóm nằm rải rác trên trục giá trị. Ví dụ dữ liệu train ghi tỷ lệ fraud của số tiền đuôi `.00` là 2,032%, đuôi `.99` là 1,464%. Đây là quan sát giúp đặt giả thuyết. Cấu hình XGBoost depth 3, rate gần 0,044, khoảng 1.300 cây và trọng số lớp 2,3 đến từ tham khảo cấu hình công khai được ghi trong nhật ký, sau đó được thử lại trên dữ liệu của nhóm. Xem [nhật ký V1](../experiments/deep_optimization/optimal_v1/research_and_log.md).

**Mã hóa và tính tay.** Với số $x$ lấy `rint(abs(x)*100)`, rồi lấy hai chữ số đầu và hai chữ số cuối từ số nguyên nhận được. Ví dụ $123,45\rightarrow12345$, `leading2="12"`, `cent="45"`, `last2="45"`. Hai khóa cuối trùng nhau trong V1. Tiền tố lấy từ chuỗi số nguyên và không đệm 0. Sau khi gom nhóm, xác định $TE(k)=(s_k+\alpha p)/(n_k+\alpha)$, với $k$ là khóa, $s_k$ số fraud, $n_k$ số hàng mang khóa, $p$ tỷ lệ fraud ở phần train học map và $\alpha=30$ là trọng số làm mượt. Công thức tương đương lấy trung bình có trọng số giữa tỷ lệ nhóm và prior. Giả sử khóa `45` có 2 fraud/10 hàng và $p=0,0167$, tỉ lệ thô 0,20 thành $(2+30\cdot0,0167)/(10+30)=0,062525$. Khóa mới nhận 0,0167. Nhóm ít mẫu chịu ảnh hưởng prior lớn hơn nhóm phổ biến.

**Code.** [`optimal_v1.py`](../src/training/optimal_v1.py) có `digit_keys()`, `digit_target_features()` và `final_round6()`. Phần dưới trích trong vòng lặp inner fold của `digit_target_features()`:

```python
frame=pd.DataFrame({"key":key.iloc[tr].to_numpy(),"y":y_train[tr]})
stat=frame.groupby("key").y.agg(["sum","count"])
fold_prior=float(np.mean(y_train[tr]))
mapping=(stat["sum"]+30*fold_prior)/(stat["count"]+30)
encoded[va]=key.iloc[va].map(mapping).fillna(fold_prior).to_numpy()
```

`tr` và `va` là chỉ số học map và chỉ số áp map của inner fold. `groupby` đếm số hàng và cộng nhãn. `map()` điền giá trị đúng cho mỗi khóa và ghi kết quả về vị trí `va`. Sau vòng inner, hàm tạo map lần nữa trên toàn outer train cho outer validation/holdout/test. Các cột `digit_te_*` được ghép với đặc trưng gốc và đi qua `make_tree_preprocessor()`.

**Các bước thử và giữ nhánh.** Vòng 1–2 thử LightGBM nông, biến cent/tỷ số và CatBoost native trong sàng lọc. Tổ hợp LightGBM với prior đạt holdout 0,944001, thấp hơn Rank Phase 1. Vòng 3 dùng XGBoost nông và đạt holdout 0,944460 khi trộn với prior và LightGBM. Vòng 4 thử depth 2 và depth 3 không trọng số lớp nhưng best blend sàng lọc 0,947497 thấp hơn mốc vòng 3 trên giao thức sàng lọc (0,947585). Vòng 5 mã hóa ba cột `amount_usd`, `velocity_score`, `merchant_risk_score`, đạt holdout 0,945064 ở tổ hợp. Vòng 6 thêm `hours_since_last_txn`, `distance_from_home_km`, `account_balance_usd` cho nhánh sáu biến. Ba/sáu là số biến gốc **được dùng để tạo khóa**, không phải tổng số cột mô hình nhận.

`final_round6()` chọn theo AUC OOF rồi yêu cầu holdout vượt lựa chọn vòng 5. Cây chữ số dùng depth 3, `tree_method="hist"`, 1.300 cây cố định, rate 0,044, lấy mẫu hàng/cột 0,85, `scale_pos_weight=2.3`, seed 42. Trọng số lớp cho loss gian lận cao hơn, nhưng không dùng tỷ lệ nghịch lớp 58,88. Không có early stopping bằng outer validation ở nhánh này. Tổ hợp được chọn là $R_6=0,50D_6+0,30D_3+0,20P$. $D_6,D_3$ là điểm của nhánh sáu/ba biến, $P$ là trung bình xác suất CV cố định được khai triển ở §4. Giả sử $D_6=0,4,D_3=0,3,P=0,2$, $R_6=0,20+0,09+0,04=0,33$. $R_6$ mang tên vòng 6 của **V1**. Holdout **0,945997**, tăng **0,001987** so với Rank Phase 1. Kết quả thuộc về cả tổ hợp và chưa tách ảnh hưởng từng khóa hoặc hệ số làm mượt. Xem [manifest vòng 6](../experiments/deep_optimization/optimal_v1/round6_final_manifest.json).

### 3.2. V2 — Đặc trưng số mở rộng và khóa tương tác

**Câu hỏi.** V1 chưa mã hóa một số biến có tín hiệu khi xem riêng. Audit vòng 7 ghi AUC đơn biến của điểm merchant 0,749903, velocity 0,712591 và số lần thử CVV 0,710328. Kết quả gợi ý thử đặc trưng, chưa đo giá trị bổ sung sau khi đã có V1. `numeric_extended` dùng sáu biến V1 cộng `txn_count_last_24h`, `cvv_retry_count`, `customer_age`, `prior_disputes`, chỉ giữ `cent` và `leading2`. `combined` thêm ba khóa ghép: tiền tố merchant risk × CVV, tiền tố velocity × cờ merchant mới, tiền tố số tiền × ngành hàng.

**Khóa ghép và tính tay.** Dấu × chỉ việc ghép hai giá trị thành chuỗi, như `29|2` khi `merchant_risk_score=29,2` và hai lần thử CVV. Giả sử khóa ghép có 3 fraud trên 40 hàng, $p=0,02$, thì $TE=(3+0,6)/(40+30)\approx0,0514$. Hai giao dịch cùng tiền tố `29` nhưng số lượt thử CVV khác nhau có thể nhận giá trị khác. Số nhóm tăng làm mỗi nhóm có ít hàng hơn, nên tiếp tục làm mượt và mã hóa riêng theo fold. Nhánh `combined` còn dùng depth 2 để giới hạn số tầng tách của mỗi cây.

**Code.** [`key_features()`](../src/training/optimal_v2.py) có `keys["risk_digit_x_cvv"]=risk+"|"+cvv`. `encode()` học map như V1, kiểm tra ma trận `digit_te_*` hữu hạn; `fit_predict()` thêm danh sách cột này vào bộ tiền xử lý cây rồi fit XGB hoặc LGBM. `params(depth,"xgb")` giữ 1.300 cây, rate 0,044, 0,85 hàng/cột, `scale_pos_weight=2.3` và `tree_method="hist"`. `baseline_vectors()` lấy $R_6$ đã lưu và đối chiếu định danh. `final()` gắn OOF theo fold và lấy trung bình holdout/test cho từng nhánh.

**Lựa chọn.** Trong 3-fold, `numeric_extended` depth 3 đạt 0,949092, `combined` depth 2 đạt 0,948968, phối hợp 50/50 đạt 0,949429. `combined` depth 3/4 và LightGBM `combined` yếu hơn trong sàng lọc, hướng chỉ dùng tương tác cũng thấp hơn (0,947722). CatBoost không được fit lại ở vòng xác nhận. Nhật ký ghi nhánh native trước đó yếu và chưa có tín hiệu để bỏ thêm chi phí. Trên 5-fold, chọn bằng OOF rồi yêu cầu holdout cao hơn V1. Công thức $V_2=0,40N_3+0,40C_2+0,20R_6$ dùng dự đoán nhánh số $N_3$ và nhánh kết hợp $C_2$. Ví dụ với 0,50, 0,40 và $R_6=0,33$, điểm bằng $0,20+0,16+0,066=0,426$. Ứng viên cuối đạt OOF **0,949599** (+0,000656) và holdout **0,946724** (+0,000727). Xem [nhật ký](../experiments/deep_optimization/optimal_v2/research_and_log.md) và [manifest](../experiments/deep_optimization/optimal_v2/final_manifest.json).

### 3.3. V3 — Phân tích ca xếp thấp và Precision Encoding

**Câu hỏi.** Trong OOF V2, 2.568/9.351 ca fraud của train có điểm dưới phân vị 95% tính trên tất cả các giao dịch train. Đây là số ca ngoài nhóm 5% có điểm cao nhất, khác số FN tại ngưỡng xác suất 0,50. Nhóm không xác thực có AUC riêng 0,9350. `residual()` trong [`optimal_v3.py`](../src/training/optimal_v3.py) phân tích điểm đã lưu để tìm vị trí còn yếu. Kết quả dẫn tới thử thêm chữ số và ngữ cảnh xác thực. Mô hình vẫn fit trên phần train đầy đủ của từng fold.

**Nguyên lý và tính tay.** `precision_keys()` bắt đầu với `key_features(x,"numeric_extended")`. Với điểm rủi ro hoặc velocity $x=12,34$, `rint(abs(x)*10)` cho 123. Hàng phần mười là $123\bmod10=3$, hàng đơn vị là $(123//10)\bmod10=2$, ba chữ số đầu là chuỗi `"123"`. Với `amount_usd=123,45`, `rint(abs(x)*100)=12345`, chữ số hàng đơn vị của phần đô la là $(12345//100)\bmod10=3$. `//` chia lấy phần nguyên và `mod` lấy phần dư. Ghép thêm `risk_digit_x_auth` và `velocity_digit_x_auth` bằng **tiền tố hai chữ số** nối `auth_method`. Các khóa mới được target encode giống V2 với $\alpha=30$ và 5 inner fold. Tên Precision Encoding nói về vị trí chữ số, còn precision đánh giá tỷ lệ cảnh báo đúng.

**Triển khai và chọn.** `model_config("xgb_precision")` chọn XGB depth 3, seed 42 từ cấu hình V2. `fit()` tạo map từ train fold rồi fit tiền xử lý và estimator. Sàng lọc có CatBoost, LightGBM, XGB đổi seed 17/73 và XGB precision. CatBoost/LightGBM không vào xác nhận cuối, các tổ hợp đổi seed không được chọn. `final()` thử trung bình xác suất và rank blend, yêu cầu AUC OOF tăng ít nhất 0,0001, ít nhất 4/5 fold tăng, rồi kiểm tra holdout tăng. Giữ $S_3=0,80r(V_2)+0,20r(X_{precision})$, với $X_{precision}$ là điểm nhánh XGB mới, $r$ là rank chuẩn hóa. Giả sử $r(V_2)=0,60,r(X_{precision})=0,90$, $S_3=0,48+0,18=0,66$. Cả 5 fold tăng, OOF **0,949737** và holdout **0,946788**. Gain holdout chỉ **0,000064**. Public giảm từ 0,94970 xuống 0,94957, Private tăng từ 0,94702 lên 0,94710. Xem [nhật ký](../experiments/deep_optimization/optimal_v3/research_and_log.md) và [manifest](../experiments/deep_optimization/optimal_v3/final_manifest.json).

### 3.4. V4 — Explainable Boosting Machine (EBM)

**Câu hỏi.** V1–V3 dựa chủ yếu vào XGBoost, nên nhóm thử một cấu trúc khác có thể học tín hiệu bổ sung. EBM là mô hình cộng có tương tác chọn lọc. Dạng phân loại nhị phân là $z=\beta_0+\sum_j f_j(x_j)+\sum_{(j,k)\in I}f_{jk}(x_j,x_k)$, $p=\sigma(z)$. Ở đây $I$ là tập cặp được chọn, $f_j$ là hàm đóng góp một biến, $f_{jk}$ là hàm đóng góp chung của cặp, còn $\beta_0$ là điểm nền. EBM gom giá trị vào bin và dùng boosting để học giá trị đóng góp trên các bin. Học từng hàm đơn biến và một số hàm cặp cho phép đọc đóng góp vào log-odds của từng giao dịch. Đóng góp là giải thích theo mô hình, chưa phải quan hệ nhân quả.

**Tính tay.** Giả sử $\beta_0=-4$, cờ IP đóng góp $0,7$, nhóm CVV đóng góp $1,1$ và tương tác của cặp đóng góp $0,4$. Tổng $z=-1,8$, $p=1/(1+e^{1,8})\approx0,142$. Nếu bỏ riêng đóng góp tương tác, $z=-2,2$, $p\approx0,100$. Chênh lệch xác suất chỉ minh họa tính chất của sigmoid, còn phần cộng trực tiếp của tương tác trên thang log-odds là 0,4.

**Code và cấu hình.** [`optimal_v4._prepared_features()`](../src/training/optimal_v4.py) gọi Precision Encoding của V3 rồi ghép `digit_te_*` vào cột số. `_fit_candidate()` dùng `ExplainableBoostingClassifier` với cột số/TE dạng continuous và cột danh mục/nhị phân dạng nominal; thiếu ở cột nominal được thay bằng `"__MISSING__"` rồi chuyển chuỗi. `max_bins=128` và `max_interaction_bins=32` giới hạn độ phân giải riêng cho đặc trưng đơn và cặp. `interactions=8`, `min_samples_leaf=50` giới hạn mức chi tiết. `outer_bags=2` là số bag nội bộ EBM V4, `inner_bags=0`, tách riêng khái niệm outer/inner fold của project. `validation_size=0.15` phục vụ đánh giá nội bộ thư viện, rate 0,03, tối đa 3.000 vòng, dừng sớm 75 vòng, `n_jobs=4`, seed `42+fold`. Phần 15% này thuộc outer train, không phải holdout 20% của dự án. LR và MLP cũng được thử trên Precision Encoding. LR V4 dùng `C=0.2`, `max_iter=250` và bộ tiền xử lý tuyến tính. MLP V4 dùng `_mlp_predict()` với hai tầng 128/64, dropout 0,20, BCE, Adam rate 0,001, batch 4.096, 12 epoch cố định. Lượt này huấn luyện trên đầu vào đã thêm Precision Encoding. Xem [cấu hình V4](../experiments/deep_optimization/optimal_v4/config.yaml).

**Quyết định.** Trong bảng độc lập, LR có OOF/holdout AUC **0,946477/0,942321**, MLP **0,947169/0,943955**, EBM **0,950001/0,946944**. `run()` so các tổ hợp thêm vào V2, xét ngưỡng OOF AUC +0,0001 và ít nhất 4/5 fold tăng, rồi yêu cầu holdout AUC +0,00005 và AP không giảm quá 0,00005 so với V2. Giữ $S_4=0,80r(V_2)+0,20r(E_4)$ với $E_4$ là dự đoán EBM V4. Nếu rank của V2 và EBM lần lượt là 0,80 và 0,50 thì $S_4=0,74$. V4 đạt OOF **0,949976**, holdout **0,946940**, tăng so với V2 ở cả 5 fold. EBM đơn nhỉnh hơn cả hai AUC, nên lý do giữ V4 phải diễn đạt theo **giao thức chọn blend so với V2**. V5 tái dùng cả dự đoán LR/MLP dù chúng không nằm trong blend V4. Xem [kết quả ứng viên](../experiments/deep_optimization/optimal_v4/metrics.json) và [manifest](../experiments/deep_optimization/optimal_v4/final_manifest.json).

### 3.5. V5 — Stacking, bootstrap và các nhánh bị loại

**Câu hỏi.** V4 đã gần mức của EBM riêng, còn thay đổi nhỏ có thể do dao động của phép đo. Thay cho trọng số viết tay, thử cho mô hình tầng hai học cách kết hợp V2, EBM V4, LR V4 và MLP V4. Đồng thời kiểm tra nhánh mới bằng giao thức xác nhận và định lượng độ bất định của gain.

**Logit stacking.** Với điểm $p_{im}$ của hàng $i$ từ nguồn $m$, đặt $\tilde p_{im}=\mathrm{clip}(p_{im},10^{-6},1-10^{-6})$ để tránh logit vô hạn. Tạo $u_{im}=\log(\tilde p_{im}/(1-\tilde p_{im}))$, rồi $z_{im}=(u_{im}-\mu_m)/\sigma_m$ theo thống kê của tập fit tầng hai. Mô hình tầng hai trả $\sigma(a+\sum_m b_m z_{im})$. $a$ là hệ số chặn và $b_m$ là hệ số được học. Khác blend lồi, hệ số có thể âm và không bắt buộc cộng thành 1. **Tính tay:** chỉ để đơn giản hóa, giả sử có hai nguồn cho 0,8 và 0,2. Logit lần lượt $1,386$ và $-1,386$. Nếu hai scaler có $\mu=0,\sigma=2$ thì $z=(0,693;-0,693)$. Với $a=-1$, $b_1=0,8$ và $b_2=0,2$, logit cuối $-1+0,5544-0,1386=-0,5842$, cho $p\approx0,358$. Hệ số ví dụ không phải hệ số của run.

**Code.** [`optimal_v5_meta.main()`](../src/training/optimal_v5_meta.py) đọc ba file V4 và V2 từ `collect_old()`, kiểm ID, nhãn và split ID trước khi ghép `np.column_stack`. Dưới đây là phần fit tầng hai bên trong mỗi lượt CV:

```python
scaler = StandardScaler().fit(features["oof"][tr])
model = LogisticRegression(C=0.1, max_iter=500)
model.fit(scaler.transform(features["oof"][tr]), y[tr])
oof[va] = model.predict_proba(scaler.transform(features["oof"][va]))[:, 1]
```

Ma trận `features["oof"]` gồm logit của bốn nguồn. Tầng hai chia 5 fold phân tầng seed 42. Scaler và LR fit trên `tr`, dự đoán `va`. Sau đó code fit một scaler và một LR trên toàn bộ OOF tầng cơ sở để dự đoán holdout và test. Lưu ý khi fold F1 là validation của tầng hai, dự đoán OOF của hàng ở F2 có thể do mô hình tầng một đã học trên F1 tạo ra. Vì vậy nhãn validation tầng hai có thể đi gián tiếp vào các đặc trưng dùng để fit tầng hai. Muốn nested CV đánh giá sạch hơn, phải dựng lại OOF tầng một và fit tầng hai **bên trong phần train của mỗi fold đánh giá ngoài**, sau đó mới dự đoán fold ngoài. Đổi seed meta năm fold với cùng OOF cơ sở cho AUC 0,950338, chưa loại được phụ thuộc này.

**Bootstrap ghép cặp phân tầng.** [`optimal_v5_significance.boot()`](../src/training/optimal_v5_significance.py) lấy lại có hoàn lại trong từng lớp để giữ số lượng hai lớp. Mỗi lần sinh một tập chỉ số `ix` rồi tính `roc_auc_score(y[ix], b[ix]) - roc_auc_score(y[ix], a[ix])`, trong đó `a` là V4 và `b` là V5. Hai mô hình dùng cùng chỉ số `ix`, tránh đưa khác biệt do hai mẫu bootstrap khác nhau vào phép trừ. Ví dụ một lần lấy lại được hai fraud và hai hợp lệ. V4 thắng 3/4 cặp và V5 thắng 4/4 cặp, $\Delta=1-0,75=0,25$. Lần khác có thể cho $\Delta<0$. Sau 120 lần, lấy phân vị 2,5% và 97,5% của các $\Delta$. Trên holdout thật, gain **+0,000079** có khoảng 95% **[−0,000134; +0,000369]**. Khoảng chứa 0 nên chưa phân biệt được gain dương với dao động lấy mẫu. Phép lấy mẫu này giữ nguyên các mô hình đã fit, không đo biến thiên nếu huấn luyện lại hay sửa được việc dùng lại holdout.

| Phương án | Bằng chứng và quyết định |
|---|---|
| RealMLP cho dữ liệu bảng, vòng 18 | Một fold sàng lọc đạt AUC 0,942090 so với V4 0,949202 trên cùng hàng. Thêm 10% rank RealMLP còn giảm AUC. Không giữ. Xem [`optimal_v5.py`](../src/training/optimal_v5.py) và [metric vòng 18](../experiments/deep_optimization/optimal_v5/round18_screen_metrics.json). |
| xRFM, vòng 22 | Thử mô hình học biểu diễn bằng phép cập nhật đặc trưng lặp. Run kết thúc trong giới hạn tài nguyên mà chưa có dự đoán hợp lệ. Chưa đánh giá được chất lượng. Xem [`optimal_v5_xrfm.py`](../src/training/optimal_v5_xrfm.py). |
| LightGBM `linear_tree` | Lá dự đoán hàm tuyến tính theo đầu vào thay cho hằng số. Ví dụ một lá trả $0,1+0,2x$, hai hàng $x=1,2$ nhận 0,3 và 0,5 trước biến đổi đầu ra. Nhánh gốc đạt 0,942670 trên fold sàng lọc; thêm Precision Encoding và trộn 10% cho AUC OOF 3-fold 0,950077, nhưng đối sánh V4 lấy từ OOF đã lưu khác cách chia. Xác nhận 5-fold chung, blend đạt OOF 0,950033, holdout 0,946900, thấp hơn V4 0,946940. Blend với stack cũng không cải thiện stack, nên loại. Xem [`optimal_v5_round25_confirm.py`](../src/training/optimal_v5_round25_confirm.py) và [metric vòng 25](../experiments/deep_optimization/optimal_v5/round25_confirmation_metrics.json). |
| Logit stack, vòng 19 | OOF tăng 0,000319, cả 5 fold gốc tăng, nhưng gain holdout dưới 0,0002 và cận dưới bootstrap âm. V5 không đạt điều kiện chọn làm phương án thay V4. Sau đó `export_optimal_v5.py` xuất CSV từ điểm vòng 19 đã lưu theo yêu cầu, không fit lại. |

V5 đạt OOF/holdout AUC **0,950294/0,947018**, AP **0,528467/0,513555**. Public/Private **0,94976/0,94723** so với V4 **0,94978/0,94718**. Phân biệt vòng nghiên cứu không đạt gate với việc có một tệp V5 được xuất sau đó. Tham khảo [`optimal_v5_finalize.py`](../src/training/optimal_v5_finalize.py), [`export_optimal_v5.py`](../src/training/export_optimal_v5.py), [nhật ký V5](../experiments/deep_optimization/optimal_v5/research_and_log.md), [metric stack](../experiments/deep_optimization/optimal_v5/round19_stack_metrics.json) và [bootstrap](../experiments/deep_optimization/optimal_v5/round19_significance.json).

### 3.6. V6 — Huấn luyện lại một phần trên full data

**Câu hỏi.** V5 chưa cho bằng chứng ổn định để thay cấu trúc V4. Sau khi chốt nhánh và trọng số từ cấu trúc V4, nhóm thử dùng thêm giao dịch có nhãn để huấn luyện các nhánh XGBoost trước khi chấm test. Với dữ liệu đồ chơi 10 hàng và 5 fold, mỗi mô hình học $10\cdot4/5=8$ hàng. Tương tự, mỗi fold full-data trong V6 học $699.960\cdot4/5=559.968$ hàng, thay vì khoảng 447.974 ở giao thức cũ. Mỗi hàng test nhận 5 dự đoán. Giả sử các fold cho `0,20; 0,22; 0,18; 0,19; 0,21`, điểm trung bình là $1,00/5=0,20$. Toàn bộ dữ liệu được dùng *qua* các fold, cùng một mô hình chỉ thấy bốn fold.

**Triển khai.** [`optimal_v6.fit_one()`](../src/training/optimal_v6.py) chia 5 fold phân tầng seed 42 từ toàn bộ nhãn, giữ `tr` để fit rồi chấm test. Nhánh `numeric_extended` và `combined` dùng `optimal_v2.encode()`. Nhánh `digit6` và `digit3` dùng `optimal_v1.digit_target_features()`. Cả hai cách mã hóa giữ 5 inner fold. Các nhánh XGB dùng `make_tree_preprocessor()` để fit imputer và OrdinalEncoder trên chính phần train, không chuẩn hóa biến số. Bốn nhánh XGB lần lượt depth 3, 2, 3, 3. Tham số cây như V2, với `n_jobs=2` cho run này. Hàm `finalize()` lấy trung bình các vector test và áp công thức §4. Có 20 dự đoán test XGBoost từ 4 nhánh × 5 fold.

**Giữ và bỏ.** Dự kiến huấn luyện lại cả EBM, nhưng `check_ram()` và `watchdog()` đặt giới hạn bộ nhớ hệ thống 85% hoặc RSS tiến trình 6 GiB. EBM dừng ở fold đầu do ngưỡng RAM hệ thống. V6 giữ test prediction EBM V4 và prior ML/DL. So với V4, Public tăng từ 0,94978 lên **0,95017**, Private từ 0,94718 lên **0,94746**. Đây là quan sát trên tệp nộp. V6 không có holdout độc lập sau refit. Xem [cấu hình V6](../experiments/deep_optimization/optimal_v6/config.yaml), [nhật ký](../experiments/deep_optimization/optimal_v6/research_and_log.md) và [manifest](../experiments/deep_optimization/optimal_v6/final_manifest.json).

### 3.7. V7 — Loại LOO ở bước sàng lọc, hoàn tất refit EBM

**Câu hỏi.** EBM của V6 vẫn là điểm lưu từ V4. Trước khi refit EBM, nhóm kiểm tra hai hướng trên giao thức cũ: thay cách mã hóa số bằng Leave-One-Out Target Encoding (LOO), và đổi dung lượng EBM. Sau đó chạy lại EBM với cấu hình V4 và cách quản lý bộ nhớ mới.

**LOO và tính tay.** Với khóa $k$ của hàng train $i$ có nhãn $y_i$, trừ nhãn của hàng khỏi tổng $s_k$ và trừ một lần đếm khỏi $n_k$. Khi còn ít nhất 20 mẫu hỗ trợ, $TE_{-i}(k)=(s_k-y_i+30p)/(n_k-1+30)$. $p$ là prior toàn outer train trong code, nên nhãn của hàng vẫn ảnh hưởng rất nhỏ qua prior dù đã bị loại khỏi thống kê khóa. Giả sử cùng khóa có 4 fraud/50 hàng, $p=0,02$. Hàng fraud nhận $(4-1+0,6)/(49+30)=3,6/79\approx0,0456$, hàng hợp lệ nhận $4,6/79\approx0,0582$. Hàng validation cùng khóa tra map cả 50 hàng, được $4,6/80=0,0575$. Nếu chỉ còn 19 hàng hỗ trợ thì hàng train nhận prior 0,02. Hàng validation dưới 20 hàng hỗ trợ cũng nhận prior, nhưng kiểm tra theo $n_k$ vì nhãn của hàng đó vốn nằm ngoài outer train. Ví dụ cho thấy giá trị của hai hàng cùng khóa có thể khác theo nhãn của chính hàng train, và ngưỡng hỗ trợ có thể tạo chênh lệch train–validation. Đây là các cơ chế có thể khảo sát, chưa phải lời giải đã được kiểm chứng cho mức giảm thật.

**Thử nghiệm.** [`optimal_v7_loo.encode()`](../src/training/optimal_v7_loo.py) tạo `support = counts - 1`, `loo = (sums - y + 30 * prior) / (support + 30)` rồi thay giá trị khi `support < 20`. `fit_fold()` dùng 5 fold cũ, cùng nhánh numeric XGBoost depth 3 để so sánh. LOO đạt OOF/holdout AUC **0,789398/0,780965** và AP **0,070637/0,068068**. Cách digit encoding cũ của **cùng nhánh** đạt AUC **0,949210/0,946455**, AP **0,522211/0,508920**. Do giảm lớn và nhất quán giữa các fold, nhóm loại LOO. `optimal_v7_ebm_screen.py` thử `max_bins=64`, 4 tương tác, hoặc learning rate 0,05 trên fold 0 cũ. AUC lần lượt 0,948645, 0,948465, 0,948691, dưới mốc EBM V4 0,948780. Nhóm giữ cấu hình V4 theo metric chính và phạm vi thử hẹp. Xem [kết quả V7](../experiments/deep_optimization/optimal_v7/metrics.json) và [nhật ký](../experiments/deep_optimization/optimal_v7/research_and_log.md).

**Refit thật.** [`optimal_v7.fit_fold()`](../src/training/optimal_v7.py) dùng `encode_precision(...,"precision")` với outer train và chỉ ma trận test. Giải phóng bảng trung gian, gọi `gc.collect()`, đặt `n_jobs=1`, giữ 128 bin/32 bin tương tác, 8 tương tác, rate 0,03, 3.000 vòng tối đa và dừng sớm 75. Cả 5 fold hoàn tất. Lấy trung bình thành $E_7$ và thay chỗ $E_4$ trong công thức cuối. Giữ 20 điểm XGB theo fold của V6 và xác suất CV của prior. V7 Public **0,95024** (+0,00007 so với V6), Private **0,94738** (−0,00008). Sàng lọc LOO và EBM có điểm trên giao thức cũ, còn submission V7 không có OOF/holdout độc lập sau refit. Xem [manifest V7](../experiments/deep_optimization/optimal_v7/final_manifest.json).

### 3.8. Các mốc cần nhớ

| Phương án | OOF AUC/AP | Holdout AUC/AP | Public/Private AUC |
|---|---:|---:|---:|
| Rank Phase 1 | — | 0,944010 / 0,496160 | 0,94658 / 0,94245 |
| CV Rank | 0,946629 / 0,508026 | 0,943855 / 0,496070 | 0,94638 / 0,94242 |
| V1 vòng 6 | 0,948943 / 0,522384 | 0,945997 / 0,508393 | 0,94951 / 0,94619 |
| V2 | 0,949599 / 0,525124 | 0,946724 / 0,509922 | 0,94970 / 0,94702 |
| V3 | 0,949737 / 0,525692 | 0,946788 / 0,510320 | 0,94957 / 0,94710 |
| V4 | 0,949976 / 0,526992 | 0,946940 / 0,511701 | 0,94978 / 0,94718 |
| V5 | 0,950294 / 0,528467 | 0,947018 / 0,513555 | 0,94976 / 0,94723 |
| V6 | — | — | 0,95017 / **0,94746** |
| V7 | — | — | **0,95024** / 0,94738 |

Cột Kaggle lấy từ [bảng thực nghiệm](../experiments/evaluation/model_analysis/kaggle_submissions.csv), đối chiếu [điểm và ảnh 12 lần nộp](06_KAGGLE_RESULTS.md). V6 cao nhất Private và V7 cao nhất Public **trong 12 phương án nhóm ghi lại**. Dấu `—` là không có phép đo tương ứng cho phương án được trình bày. Public đã được quan sát trong quá trình nghiên cứu, còn cả hai phần test đều không có nhãn để nhóm kiểm định chênh lệch hay tìm nguyên nhân đảo thứ tự V6/V7.

## 4. Từ mô hình đến submission V6/V7

### 4.1. Nguồn của từng vectơ điểm

```text
Toàn bộ train có nhãn → 5 fold full-data → X1, X2, X3, X4 (huấn luyện ở V6)
Dự đoán CV test Phase 1 → giữ bốn cột xác suất → P
X3, X4, P → R6 → kết hợp X1, X2 → V2*

V6: E4 = điểm EBM V4 đã lưu (giao thức 80/20 cũ)
V7: E7 = trung bình 5 dự đoán test EBM huấn luyện trên các fold full-data

V2* → xếp hạng ─┐
E4 hoặc E7 → xếp hạng ─┴─→ trộn 80/20 → sắp theo ID mẫu → CSV id,is_fraud
```

| Ký hiệu | Dữ liệu khi fit và mã nguồn |
|---|---|
| $X_1$ | `numeric_extended_xgb_d3`, 10 biến tạo khóa đơn. 5 model V6 dùng `optimal_v2.encode()`, depth 3. |
| $X_2$ | `combined_xgb_d2`, khóa đơn và 3 khóa tương tác V2. 5 model V6 dùng `optimal_v2.encode()`, depth 2. |
| $X_3$, $X_4$ | `digit6_xgb_d3`, `digit3_xgb_d3`. Mỗi nhánh 5 model V6, dùng `optimal_v1.digit_target_features()`, depth 3. |
| $P$ | Tổ hợp từ 4 cột xác suất test trong `experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz`. Nguồn cây đã dùng feature engineering Phase 1 và nguồn MLP đã fit 11 epoch trong CV trên phần train cũ. Giữ ở cả V6 và V7. |
| $E_4$ | `experiments/deep_optimization/optimal_v4/ebm_predictions.npz`, điểm test trung bình từ EBM V4 dùng Precision Encoding và giao thức cũ. V6 dùng trực tiếp. |
| $E_7$ | Trung bình các `ebm_fold0.npz` đến `ebm_fold4.npz` trong `experiments/deep_optimization/optimal_v7/`. V7 chỉ thay vectơ EBM này. |

Danh sách tên nhánh và hash file nằm trong [manifest V6](../experiments/deep_optimization/optimal_v6/final_manifest.json) và [manifest V7](../experiments/deep_optimization/optimal_v7/final_manifest.json). Các vectơ $X_j$ và $E_k$ ở đây là vectơ dự đoán theo **cùng một thứ tự ID test**, không phải các cột trong `test.csv`.

### 4.2. Tính điểm cuối theo thứ tự thao tác

Với mỗi ID, trước hết trung bình 5 dự đoán trong mỗi nhánh mới. Sau đó thực hiện hai tầng lấy trung bình xác suất và một tầng trộn thứ hạng. Gọi $p_{\mathrm{XGB}},p_{\mathrm{Cat}},p_{\mathrm{LGBM}},p_{\mathrm{MLP}}$ là bốn cột CV Phase 1. Phép toán áp theo từng hàng, ngoại trừ $r$ cần cả vectơ của tập test.

$$
\begin{aligned}
P &= 0.30p_{\mathrm{XGB}}+0.30p_{\mathrm{Cat}}+0.35p_{\mathrm{LGBM}}+0.05p_{\mathrm{MLP}}\\
R_6 &= 0.50X_3+0.30X_4+0.20P\\
V_2^* &= 0.40X_1+0.40X_2+0.20R_6\\
S_6 &= 0.80r(V_2^*)+0.20r(E_4)\\
S_7 &= 0.80r(V_2^*)+0.20r(E_7)
\end{aligned}
$$

$V_2^*$ giữ cấu trúc trọng số V2 trên các nhánh XGBoost đã refit, dùng chung cho V6/V7. Với vectơ $q$ của $n$ giao dịch test, $r(q)_i$ là thứ hạng tăng dần của $q_i$ chia $n$. Nếu có hòa thì lấy trung bình các vị trí bị chiếm. Khai triển cho thấy $P$ chiếm $0,20\cdot0,20=0,04$ trong $V_2^*$, MLP prior chiếm $0,04\cdot0,05=0,002$ ở tầng này. Phép rank phi tuyến nên không suy ra MLP chiếm 0,16% của điểm cuối bằng cách nhân thêm 0,80. Tương tự, trung bình dự đoán theo fold **trước** rank là thứ tự tính cụ thể của repo. Rank từng fold rồi mới trung bình có thể đổi kết quả.

**Tính tay một hàng.** Giả sử bốn nguồn CV cho `0,30; 0,20; 0,40; 0,10`. Khi đó $P=0,09+0,06+0,14+0,005=0,295$. Cho $X_1=0,42$, $X_2=0,38$, $X_3=0,40$, $X_4=0,30$. Ta có $R_6=0,20+0,09+0,059=0,349$, $V_2^*=0,168+0,152+0,0698=0,3898$. Giả sử test đồ chơi có 5 hàng và điểm này đứng thứ 4 trong $V_2^*$, còn EBM V4 xếp hàng này thứ 2 và EBM V7 xếp thứ 3. V6 cho $0,80(4/5)+0,20(2/5)=0,72$, V7 cho $0,80(4/5)+0,20(3/5)=0,76$. Cùng đầu vào giao dịch, điểm rank còn phụ thuộc các hàng khác trong tập chấm. Để dùng ở hệ thống chấm từng giao dịch, cần định nghĩa cách cho điểm ổn định trước khi hiệu chuẩn hoặc chọn ngưỡng.

### 4.3. Ghi và tái dựng CSV

[`optimal_v6.finalize()`](../src/training/optimal_v6.py) và [`optimal_v7_finalize.main()`](../src/training/optimal_v7_finalize.py) đọc `sample_submission.csv`, kiểm ID theo đúng thứ tự; gom các NPZ của fold, lấy trung bình; tạo `P`, `R₆`, `V2*`, rank blend và ghi DataFrame hai cột. Một cách đọc ngắn gọn từ [`scripts/rebuild_final_submissions.py`](../scripts/rebuild_final_submissions.py), `rebuild()`:

```python
prior = prior_matrix @ np.array([.30, .30, .35, .05])
r6 = .5 * component["digit6_xgb_d3"] + .3 * component["digit3_xgb_d3"] + .2 * prior
v2 = .4 * component["numeric_extended_xgb_d3"] + .4 * component["combined_xgb_d2"] + .2 * r6
rank = lambda p: rankdata(p, method="average") / len(p)
final = .8 * rank(v2) + .2 * rank(ebm)
```

Finalizer xuất `outputs/submissions/final_submission_optimal_v6.csv` và `outputs/submissions/final_submission_optimal_v7.csv`. Mỗi CSV có 299.984 dòng, `id` đúng thứ tự mẫu, `is_fraud` hữu hạn trong [0,1]. Cột `is_fraud` ở đây chứa điểm xếp hạng liên tục để Kaggle tính AUC. Script tái dựng kiểm SHA-256 của artifact, kiểm ID trong `checked_npz()`, rồi so SHA-256 của dữ liệu CSV với manifest trước khi ghi sang thư mục riêng. [Tài liệu tái lập](07_REPRODUCIBILITY.md) ghi kết quả dựng lại từ saved predictions. Phép kiểm chứng đó cho biết công thức và artifact đủ để dựng hai tệp nộp, chưa đánh giá khả năng train lại toàn bộ lịch sử ra cùng tham số. Giải thích rõ khi được hỏi “reproduce model” đang nói về phần nào.

## 5. Chuẩn bị vấn đáp

Dùng các câu sau để tập trả lời trong 30–60 giây. Mở đầu bằng dữ liệu hoặc kết quả đã đo, sau đó giải thích nguyên lý và chỉ ra đoạn code liên quan nếu được hỏi sâu.

### Dữ liệu và giao thức

**1. Project dự báo nhãn hay xếp hạng?** Nhãn học là `is_fraud` nhị phân, nhưng mục tiêu cuộc thi là xếp fraud lên trước giao dịch hợp lệ theo ROC-AUC. Mô hình đơn thường xuất xác suất ước lượng; tệp V6/V7 xuất rank blend. Chọn ngưỡng để phát cảnh báo cần đánh giá riêng, có chi phí của FP và FN.

**2. Vì sao không báo accuracy làm chỉ số chính? AUC cao có nghĩa vận hành tốt không?** Với 1,67% fraud, đoán tất cả hợp lệ có gần 98,33% accuracy. AUC đo thứ tự qua mọi ngưỡng. Tại 0,50, XGBoost mở rộng AUC 0,943388 nhưng bỏ sót 1.626/2.338 fraud. AP giúp nhìn thêm chất lượng xếp hạng lớp hiếm, và cần xem precision/recall ở ngưỡng định dùng.

**3. Holdout và OOF khác nhau thế nào?** Holdout là 139.992 giao dịch ngoài train cũ. OOF ghép điểm của 559.968 hàng train, mỗi hàng được chấm khi nó ở outer validation. Holdout có 5 dự đoán trên mỗi hàng trong các vòng CV, OOF có một dự đoán ngoài fold. Khác tập và cách tạo điểm nên chênh hai số không phải phép đo quá khớp trực tiếp.

**4. Vì sao cần inner fold nếu đã có outer fold?** Outer fold ngăn hàng cần đánh giá đi vào fit estimator. Inner fold ngăn chính nhãn của một hàng train đi vào giá trị target encoding đưa vào estimator. Code tạo map inner từ bốn fold cho fold trong còn lại và một map outer riêng cho validation/test. Dùng outer split mà target encode train bằng chính nhãn của mọi hàng vẫn có thể gây vấn đề.

**5. Nhóm đã kiểm soát leakage đến đâu?** Trong pipeline, imputer, scaler, tần suất và map nhãn học từ tập fit, ID dùng đối chiếu. Holdout đã được xem nhiều lần nên thiên lệch lựa chọn vẫn có thể xảy ra. Cần kiểm tra thời điểm các cờ rủi ro thực sự có sẵn và chia theo thời gian/khách hàng nếu dữ liệu cho phép. Với V5 còn đường phụ thuộc gián tiếp từ tầng một sang fold validation tầng hai.

### Phase 1

**6. Logistic Regression học gì và `C` có tác dụng gì?** Nó học tổng tuyến tính của các đặc trưng trên log-odds. Giảm `C` tăng điều chuẩn, hạn chế hệ số lớn. `class_weight="balanced"` tăng mức phạt sai ở lớp hiếm theo tần suất train. Kết quả 0,939222 AUC với khoảng cách train–holdout nhỏ là mốc để kiểm tra cây có đem lại lợi ích không.

**7. RF và boosting đều có nhiều cây, sao khác nhau?** RF fit cây trên bootstrap và trung bình xác suất, mỗi cây không nhận gradient từ cây trước. Boosting thêm cây để giảm loss hiện tại, với mỗi bước đóng góp nhỏ qua learning rate. RF của nhóm có AUC train 0,965167 và holdout 0,924625, nên không giữ trong ensemble.

**8. Phân biệt XGBoost, LightGBM và CatBoost của nhóm.** XGBoost dùng gradient/độ cong và regularization khi chọn split. LightGBM làm histogram và ưu tiên tách lá có gain cao nhất. CatBoost dùng cây đối xứng; danh mục trong run cơ sở đi qua OrdinalEncoder chung, chưa đủ căn cứ nói thành tích nhờ cơ chế categorical nguyên bản. Cả ba run dùng holdout AUC để dừng sớm, không tối ưu trực tiếp AUC bằng gradient.

**9. Tại sao MLP dùng một logit, khi nào mới gọi sigmoid?** Một logit đủ cho hai lớp. `BCEWithLogitsLoss` kết hợp sigmoid và BCE ổn định số trong training. `evaluate()` và suy luận gọi sigmoid để thu xác suất. Nhập sigmoid sẵn vào loss này sẽ tính sai dạng mục tiêu. Gradient cập nhật bằng Adam, checkpoint được chọn bằng holdout AUC.

**10. Vì sao chọn MLP rate 0,0005 và không chọn lớp có trọng số?** Rate 0,0005 có AUC/AP cao nhất trong các cấu hình MLP được thử trên cùng holdout, mức chênh với v2 rất nhỏ. `pos_weight` nâng recall ở ngưỡng 0,50 nhưng precision thấp và nhiều FP, AUC giảm. Nếu mục tiêu vận hành cần recall cao, phải so ở cùng giới hạn FP hoặc chi phí, không kết luận từ một ngưỡng.

**11. Vì sao mô hình cây không cần StandardScaler?** Ngưỡng trên cột gốc có ngưỡng tương ứng sau một phép chuẩn hóa tăng đều, nên thứ tự hàng theo cột không đổi. LR và MLP dùng độ lớn đầu vào trong phép nhân trọng số và tối ưu, nên việc đưa biến số về thang tương tự có ích. One-hot biểu diễn danh mục mà không gán khoảng cách giữa các mức.

**12. Probability, Rank và CV Ensemble khác nhau ra sao?** Hai cách đầu xác định *cách trộn điểm*, một cách trên xác suất, một cách trên thứ hạng. CV xác định *cách tạo điểm base* bằng nhiều fold rồi vẫn có thể trộn theo xác suất hoặc rank. Trong Phase 1, Rank tối ưu đạt holdout 0,944010, CV Rank 0,943855. CV cung cấp OOF để tiếp tục nghiên cứu.

### Phase 2 và submission

**13. Digit Target Encoding có phải chỉ đưa hai chữ số cuối vào cây?** Hai chữ số cuối và tiền tố là **khóa** để tra tỉ lệ gian lận làm mượt, không phải đưa trực tiếp 45 thành một cột liên tục. Với 2 fraud/10 hàng, prior 1,67% và smoothing 30, key 45 thành khoảng 0,0625. Inner fold rất quan trọng vì phép tra giá trị dùng nhãn train.

**14. Tại sao ghép tiền tố chữ số với CVV hoặc phương thức xác thực?** Khóa ghép cho phép tỷ lệ fraud của cùng tiền tố thay đổi theo ngữ cảnh. V2 thử ghép CVV, merchant mới và ngành hàng; V3 thêm khóa theo phương thức xác thực sau khi xem các ca V2 xếp thấp. V1/V2 hơn baseline theo đo lường của cả tổ hợp, chưa có ablation để gán phần tăng cho một khóa cụ thể.

**15. Vì sao V3 vẫn giữ dù Public giảm?** V3 được chọn theo OOF tăng ít nhất 0,0001, đủ fold tăng và holdout nhỉnh hơn V2. Thực tế 5/5 fold tăng, gain holdout 0,000064. Public thấp hơn V2 còn Private cao hơn nhẹ, do đó gọi đây là một cải tiến nhỏ theo giao thức nội bộ.

**16. Vì sao dùng V4 blend nếu EBM đơn có AUC cao hơn?** Nhóm dùng V2 đã lưu làm mốc để thử tín hiệu bổ sung, đồng thời giữ cách tạo khóa Precision Encoding đã phát triển ở V3. Tiêu chí đặt ra cho các blend là tăng OOF, ổn định giữa các fold và đạt điều kiện trên holdout so với V2. Blend 80/20 qua gate. EBM đơn nhỉnh hơn về cả hai AUC và AP holdout, nên dữ liệu hiện có chưa chứng minh blend hơn EBM riêng.

**17. Tầng hai học từ OOF rồi còn rò rỉ gì?** Fold validation của tầng hai bị loại khỏi fit LR tầng hai. Nhưng dự đoán base của các hàng train tầng hai có thể do mô hình từng học nhãn của fold validation đó tạo ra. Nested CV đầy đủ sẽ dựng lại đầu vào tầng hai bên trong từng outer train và chỉ dự đoán outer validation một lần ở cuối.

**18. Khoảng bootstrap chứa 0 cho phép kết luận gì?** Chênh holdout +0,000079 với khoảng [−0,000134; +0,000369] chưa đủ để khẳng định V5 tăng thật. Hai mô hình được so trên cùng mẫu lấy lại và số ca mỗi lớp giữ nguyên. Phép đo là độ bất định khi resample holdout với hai vectơ cố định, khác độ bất định của toàn quá trình train/chọn mô hình.

**19. Vì sao từ V5 lại quay về cấu trúc V4?** V5 stacking vượt OOF nhưng không đạt gate về mức tăng holdout và bootstrap. Nhánh `linear_tree` mất điểm holdout ở bước xác nhận. V5 vẫn có một CSV từ điểm đã lưu để so Kaggle, còn V6 dùng cấu trúc V4 cho refit.

**20. V6 và V7 fit lại chính xác phần nào?** V6 có 20 mô hình XGB mới từ 4 nhánh × 5 fold full-data. EBM refit dừng vì bộ nhớ nên dùng EBM V4. V7 giữ các dự đoán XGB V6, thêm 5 mô hình EBM full-data và thay vectơ EBM. `P` ở cả hai là trung bình có trọng số từ ma trận xác suất test của CV trong `aggregate_predictions.npz`.

**21. Vì sao LOO có thể kém dù bỏ nhãn hàng hiện tại?** Phép trừ nhãn và số đếm làm giá trị train phụ thuộc cấu trúc hỗ trợ của nhóm, còn validation tra bảng đầy đủ. Prior trong code vẫn tính trên toàn outer train. Kịch bản train–validation lệch là giả thuyết, còn lý do loại đã đo được: holdout của nhánh LOO 0,780965 so với 0,946455 của digit encoding cũ.

**22. Mô hình cuối tốt nhất là V6 hay V7?** Trong 12 phương án ghi nhận, V6 giữ điểm cao nhất Private 0,94746, V7 cao nhất Public 0,95024. Thay EBM làm hai điểm đổi theo hai chiều với độ chênh nhỏ. Sau refit không còn holdout độc lập. Chưa đủ căn cứ chọn phiên bản tốt hơn cho mọi tập hoặc cho dữ liệu thực tế.

**23. Nếu có thêm thời gian, kiểm chứng gì trước?** Tách tập kiểm tra cuối từ trước hoặc dùng nested CV để đánh giá thay đổi nhỏ và stacking. Khi có thời gian giao dịch và nhóm khách hàng đáng tin cậy, đo trên phần thời gian mới hoặc nhóm chưa thấy. Kiểm tra đặc trưng nào có sẵn lúc ra quyết định, rồi đánh giá thêm hiệu chuẩn, chi phí và ngưỡng. Nếu câu hỏi là “đặc trưng nào hữu ích?”, làm ablation trên cùng split, cùng cấu hình và so chênh theo cặp.

**24. Nếu giảng viên yêu cầu chỉ code tạo submission?** Mở `rebuild()` hoặc `finalize()`, chỉ thứ tự lấy năm điểm trung bình, `prior_matrix @ weights`, hai tầng trộn xác suất, rank blend và ghép ID. Giải thích checksum xác nhận dựng lại CSV từ các vectơ đã lưu, còn training từ đầu cần dữ liệu, môi trường và các nhánh huấn luyện tương ứng.
