# Predicting Credit Card Fraud

## 1. Giới thiệu bài toán

Gian lận thẻ tín dụng là bài toán phát hiện một số ít giao dịch bất thường giữa nhiều giao dịch hợp lệ. Trong bài tập lớn môn Học máy này, nhóm xây dựng mô hình xếp hạng rủi ro gian lận từ dữ liệu dạng bảng. Quyết định chặn giao dịch theo chi phí vận hành nằm ngoài phạm vi nghiên cứu.

Dữ liệu đến từ cuộc thi chính thức [Kaggle Playground Series — Season 6, Episode 11: Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11). Với giao dịch thứ $i$, bài toán là dự đoán nhãn gian lận:

$$
y_{i}\in\{0,1\},\qquad
\hat p_{i}=\Pr(y_{i}=1\mid \boldsymbol{x}_{i}).
$$

Ở đây $\boldsymbol{x}_{i}$ là vector đặc trưng, nhãn 1 là gian lận và $\hat p_{i}$ là xác suất ước lượng từ mô hình đơn. Train có nhãn để học và đánh giá; test không có nhãn, yêu cầu nộp hai cột id và is_fraud. Rank ensemble xuất score xếp hạng trong [0,1], không mặc nhiên là xác suất hiệu chuẩn. Kaggle chấm ROC-AUC.

Nghiên cứu gồm hai giai đoạn do nhóm tổ chức. Phase 1 xây dựng mốc Logistic Regression, Random Forest, gradient boosting, MLP và ensemble ML/DL. Phase 2 khảo sát chữ số của biến số, tương tác, residual, EBM, stacking và refit V1–V7. Các phiên bản chỉ dùng dữ liệu cuộc thi; tài liệu bên ngoài chỉ gợi ý giả thuyết.

## 2. Phân tích dữ liệu và phương pháp đánh giá

### 2.1. Dữ liệu, EDA và tiền xử lý

Train có 699.960 giao dịch, gồm 11.689 fraud (khoảng 1,67%); test có 299.984 giao dịch. Có 24 đặc trưng: 13 biến số về tiền, tần suất, thời gian, khoảng cách, tuổi và rủi ro; 5 biến categorical (`merchant_category`, `card_type`, `auth_method`, `channel`, `device_type`); 6 boolean về tín hiệu rủi ro. `id` chỉ dùng ghép hàng, không làm feature. EDA không phát hiện missing, `inf` ở biến số, hàng/ID trùng hay ID giao giữa train và test.

EDA cho thấy tỷ lệ fraud của `Gift Cards` là 690/9.456 (7,30%), `Crypto Exchange` 345/5.285 (6,53%) và `No Authentication` 4.322/67.060 (6,44%). Với `ip_country_mismatch=True`, tỷ lệ là 1.866/11.312 (16,50%). Đây là thống kê đơn biến, không chứng minh đóng góp độc lập hay quan hệ nhân quả. Khảo sát phân phối, IQR, tương quan và KS không dẫn đến việc tự động xóa outlier: giao dịch hiếm có thể mang tín hiệu gian lận.

Không có timestamp giao dịch hoặc định danh khách hàng đủ tin cậy để lập time split hay group split. `id` tuần tự cũng không được coi là thời gian. Hai biến `merchant_risk_score` và `is_ai_generated_scam_attempt` cần được xác minh có sẵn tại thời điểm chấm điểm nếu triển khai thực tế; dữ liệu cuộc thi hiện tại chưa chứng minh chúng gây rò rỉ nhãn. Nhóm vì thế giữ 24 đặc trưng cho baseline và đánh dấu rủi ro này trong diễn giải.

Tiền xử lý được fit sau khi chia dữ liệu. Biến số điền trung vị; Logistic Regression và MLP dùng `StandardScaler`, còn cây không scale. Categorical điền mode rồi one-hot ở nhánh tuyến tính/MLP (`handle_unknown="ignore"`); nhánh cây dùng `OrdinalEncoder` với mã −1 cho category chưa thấy. CatBoost vì vậy không dùng categorical native. Boolean chuyển thành 0/1 và điền mode. Phase 1 còn tạo biến log, ratio, tần suất, cờ tổng hợp và target mean của category; mọi thống kê và mapping theo nhãn đều học trong phần train của fold, với inner 5-fold cho hàng train.

![Hình 1. Phân phối nhãn train; lớp fraud chiếm khoảng 1,67%.](outputs/figures/figure_01_label_distribution.jpg)

*Hình 1. Phân phối nhãn train; lớp fraud chiếm khoảng 1,67%.*

### 2.2. Holdout, Cross Validation, OOF và kiểm soát leakage

Giao thức đánh giá cố định stratified holdout 80/20 với seed 42 và danh sách ID lưu sẵn. Tập dùng để huấn luyện có 559.968 hàng (9.351 fraud); holdout có 139.992 hàng (2.338 fraud). Việc dùng cùng ID giúp so sánh ML, DL và ensemble trên đúng các giao dịch. Các run baseline được chọn theo ROC-AUC holdout; với mô hình boosting, holdout còn tham gia early stopping, nên đó không phải một tập kiểm định hoàn toàn độc lập sau mọi quyết định huấn luyện.

Phase 2 sàng lọc một số ứng viên bằng 3 stratified fold rồi xác nhận trên 5 fold (seed 42) của phần 559.968 hàng. Mỗi hàng nhận prediction từ model fit trên các outer fold còn lại; ghép thành out-of-fold (OOF). Với target encoding, năm inner fold nằm bên trong từng outer train: nhãn của hàng được mã hóa không tham gia mapping cho chính nó; outer validation và holdout chỉ dùng mapping học từ outer train. Screen 3-fold khác assignment với xác nhận 5-fold, nên không được diễn giải như hai phép đo cùng giao thức. ID, nhãn và thứ tự hàng được đối chiếu trước khi ensemble.

Fit transformer theo fold ngăn rò rỉ trực tiếp từ validation vào feature. Tuy nhiên cùng OOF và holdout đã được xem qua nhiều vòng, nên lựa chọn mô hình có thể làm điểm nội bộ lạc quan. Stacking V5 còn có phụ thuộc nhãn gián tiếp giữa base OOF và meta-validation, phân tích ở mục 4.5. V6/V7 refit trên 699.960 hàng nhãn, trong đó có holdout cũ; hai submission này không có OOF/holdout độc lập mới. Public và Private là điểm trên hai phần test ẩn khác nhau của Kaggle.

### 2.3. Chỉ số đánh giá

Gọi $TP$, $FP$, $FN$, $TN$ lần lượt là số dương tính đúng, dương tính sai, âm tính sai và âm tính đúng tại ngưỡng $t$. Các đại lượng của đường ROC và đường precision–recall là:

$$
\begin{aligned}
\operatorname{TPR}(t)&=\operatorname{Recall}(t)=\frac{TP}{TP+FN},\\
\operatorname{FPR}(t)&=\frac{FP}{FP+TN},\\
\operatorname{Precision}(t)&=\frac{TP}{TP+FP}.
\end{aligned}
$$

ROC-AUC là diện tích dưới đường TPR theo FPR khi quét ngưỡng; tương đương khả năng xếp một fraud cao hơn một non-fraud ngẫu nhiên, tính nửa trọng số cho cặp bằng điểm. Đây là metric chính của cuộc thi và không cần chọn trước ngưỡng.

Vì fraud chỉ khoảng 1,67%, ROC-AUC cao vẫn có thể đi cùng nhiều cảnh báo sai tại một ngưỡng. Chỉ số bổ sung là Average Precision (AP), được dự án gọi là PR-AUC:

$$
\operatorname{AP}=\sum_{k=1}^{K}(R_{k}-R_{k-1})P_{k}.
$$

Ở điểm cắt thứ $k$ của danh sách score giảm dần, $R_{k}$ là recall và $P_{k}$ là precision. AP dùng tổng không nội suy của average_precision_score, không phải diện tích hình thang. Precision, recall, F1 và confusion matrix ở ngưỡng 0,50 chỉ mô tả dự đoán xác suất tại mốc báo cáo; chúng không dùng để chấm rank score.

## 3. Phase 1 — Xây dựng mô hình cơ sở

### 3.1. Logistic Regression

Logistic Regression là mốc tuyến tính sau one-hot và chuẩn hóa biến số. Mô hình tính logit và xác suất:

$$
\begin{aligned}
z(\boldsymbol{x})&=\beta_{0}+\sum_{j=1}^{d}\beta_{j}x_{j},\\
\hat p(\boldsymbol{x})&=\sigma\!\left(z(\boldsymbol{x})\right)
=\frac{1}{1+\mathrm{e}^{-z(\boldsymbol{x})}}.
\end{aligned}
$$

Trong đó $\beta_{0}$ là intercept, $\beta_{j}$ là hệ số đặc trưng thứ $j$, còn $\sigma$ là sigmoid. Hệ số được học bằng binary log loss có regularization L2; C=1 điều khiển nghịch đảo cường độ phạt, solver lbfgs và tối đa 1.000 vòng. Trọng số lớp balanced tăng ảnh hưởng fraud trong loss, không bảo đảm hiệu chuẩn xác suất. One-hot tránh áp đặt thứ tự giả cho category.

Holdout ROC-AUC của Logistic Regression là 0,939222, AP 0,473676. Train ROC-AUC 0,943450 tạo gap 0,004228, nhỏ trong các run ML được phân tích. Đây là mốc tuyến tính có tín hiệu rõ, nhưng không đạt điểm validation cao nhất; hệ số one-hot không chứng minh tác động nhân quả.

### 3.2. Random Forest

Random Forest huấn luyện cây trên các mẫu bootstrap và tập con đặc trưng ngẫu nhiên, rồi lấy trung bình dự đoán:

$$
\hat p(\boldsymbol{x})=\frac{1}{B}\sum_{b=1}^{B}T_{b}(\boldsymbol{x}).
$$

Với 100 cây, $T_{b}$ là dự đoán lớp dương của cây thứ $b$. Bagging giảm phương sai so với cây đơn; các phép chia ngưỡng mô tả quan hệ phi tuyến. Cấu hình giới hạn depth 12, tối thiểu 10 mẫu để chia và 5 mẫu mỗi lá; balanced_subsample tính trọng số lớp trên từng bootstrap ([Breiman, 2001](https://www.cs.utexas.edu/~shivaram/readings/b2hd-Breiman2001.html)).

Random Forest đạt holdout ROC-AUC 0,924625, AP 0,357432, thấp hơn Logistic và các boosting model. Train ROC-AUC 0,965167 tạo gap 0,040543; AP train/validation là 0,539619/0,357432. Cấu hình đã giới hạn độ sâu và kích thước lá nhưng vẫn khớp train mạnh, nên chỉ giữ làm đối chứng phi tuyến.

### 3.3. XGBoost, LightGBM và CatBoost

Ba thuật toán boosting cộng cây tuần tự để sửa sai của mô hình trước, với binary log loss làm mục tiêu cơ sở:

$$
\begin{aligned}
F_{m}(\boldsymbol{x})&=F_{m-1}(\boldsymbol{x})+\eta h_{m}(\boldsymbol{x}),\\
\ell(y,p)&=-y\log p-(1-y)\log(1-p).
\end{aligned}
$$

Ở vòng $m$, $h_{m}$ là cây mới và $\eta$ là learning rate; xác suất được suy từ score/logit $F_{m}$. Các thư viện khác nhau về dựng cây và regularization, tạo cơ sở để thử ensemble.

XGBoost dùng gradient và đạo hàm bậc hai của loss để đánh giá split và phạt độ phức tạp cây; [Chen và Guestrin (2016)](https://arxiv.org/abs/1603.02754) trình bày hệ thống này. Run cơ sở đặt tối đa `n_estimators=1000`, `learning_rate=0.03`, `max_depth=6`, `subsample=0.8`, `colsample_bytree=0.8` và early stopping 50 vòng trên validation. `subsample` và `colsample_bytree` giảm phụ thuộc của từng cây vào cùng hàng/cột; early stopping chọn số cây hữu hiệu trước khi hết giới hạn 1.000 nếu validation không còn cải thiện. Cấu hình này không dùng `scale_pos_weight`; về sau Phase 2 thử giá trị 2,3 trong một kiến trúc cây nông riêng, không được nhầm với baseline. XGBoost cơ sở đạt ROC-AUC 0,942850, AP 0,488621 trên holdout.

LightGBM gom giá trị đặc trưng vào histogram và phát triển lá có lợi ích chia lớn; [Ke và cộng sự (2017)](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) mô tả các kỹ thuật hiệu quả của thư viện. Run cơ sở có `num_leaves=63`, `learning_rate=0.03`, tối đa 1.000 cây, early stopping 50 vòng; ROC-AUC 0,942481, AP 0,487108. Train ROC-AUC 0,983049 và validation 0,942481 (gap 0,040569) nhắc rằng khả năng fit train rất cao không bảo đảm tổng quát hóa. Nhánh LightGBM feature mở rộng sau đó có holdout ROC-AUC 0,943060, nhưng gap tăng lên 0,043329; vì vậy quyết định dùng nó trong blend phải dựa vào đóng góp ngoài mẫu, không chỉ điểm train.

CatBoost dùng cây đối xứng; ordered boosting là cơ chế của thư viện để hạn chế lệch dự đoán ([Prokhorenkova và cộng sự, 2018](https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html)). Run không đặt riêng `boosting_type` và categorical đã qua `OrdinalEncoder`, nên không thể quy kết quả cho chế độ ordered hay categorical native. Với 1.000 iterations, depth 6, learning rate 0,03 và early stopping 50 vòng, holdout ROC-AUC/AP là 0,942661/0,492784. AP cao nhất trong ba boosting baseline, nhưng ROC-AUC thấp hơn XGBoost.

Phase 1 tạo `risk_flags_count` từ sáu cờ, `amount_to_balance_ratio`, `time_sin/time_cos`, tần suất category và target mean có làm mượt theo fold. XGBoost feature mở rộng đạt holdout ROC-AUC/AP 0,943388/0,492438; LightGBM mở rộng 0,943060/0,488550. Gain nhỏ và gap của LightGBM tăng, nên không thể gán lợi ích cho mọi feature mới. Train–validation gap chỉ là dấu hiệu chẩn đoán, không phải khoảng tin cậy.

![Hình 2. Chênh lệch ROC-AUC train–validation của các run ML; gap lớn là dấu hiệu cần kiểm tra tổng quát hóa.](outputs/figures/figure_02_train_validation_gap.jpg)

*Hình 2. Chênh lệch ROC-AUC train–validation của các run ML; gap lớn là dấu hiệu cần kiểm tra tổng quát hóa.*

### 3.4. Mạng neural MLP

MLP nhận biến số đã scale, categorical one-hot và boolean 0/1 dưới dạng float32. Hai hidden layer có 128 và 64 nút, mỗi tầng gồm Linear, ReLU và dropout 0,20; tầng cuối xuất một logit:

$$
\begin{aligned}
\boldsymbol{a}_{0}&=\boldsymbol{x},\\
\boldsymbol{a}_{\ell}&=\operatorname{Dropout}\!\left[
\operatorname{ReLU}\!\left(W_{\ell}\boldsymbol{a}_{\ell-1}
+\boldsymbol{b}_{\ell}\right)\right],\\
\hat p&=\sigma(z).
\end{aligned}
$$

$W_{\ell}$ và $\boldsymbol{b}_{\ell}$ là trọng số và bias tầng $\ell$, $z$ là logit đầu ra. ReLU học tương tác phi tuyến; dropout giảm phụ thuộc vào các nút riêng lẻ nhưng không tự xử lý mất cân bằng nhãn.

Huấn luyện dùng BCEWithLogitsLoss trên logit để ổn định số. Với một hàng, hàm mất mát và bước cập nhật Adam có dạng:

$$
\begin{aligned}
L(y,z)&=-y\log\sigma(z)-(1-y)\log\!\left(1-\sigma(z)\right),\\
g_{t}&=\nabla_{\theta}L_{t},\\
\theta_{t}&=\theta_{t-1}
-\eta\frac{\hat m_{t}}{\sqrt{\hat v_{t}}+\epsilon}.
\end{aligned}
$$

$\theta$ gồm tham số mạng, $g_{t}$ là gradient, $\hat m_{t}$ và $\hat v_{t}$ là trung bình động bậc một/hai đã hiệu chỉnh độ lệch ([Kingma và Ba](https://arxiv.org/abs/1412.6980)). Baseline v2 có learning rate 0,001, batch 4.096, tối đa 12 epoch; checkpoint chọn theo validation ROC-AUC, dừng sau 3 epoch không tăng ít nhất 0,0001. Loss cập nhật tham số khác metric chọn checkpoint.

MLP v1 đạt holdout ROC-AUC/AP 0,922535/0,425522; v2 đạt 0,940256/0,478447. Kiến trúc gần như giữ nguyên; v1 tạm loại merchant_risk_score và is_ai_generated_scam_attempt, v2 đưa lại, nên không quy gain cho kiến trúc. Dropout 0,30 cho ROC-AUC 0,940269; learning rate 0,0005 cho 0,940281 và AP 0,479217, được chọn vào ensemble. Run có trọng số lớp dương tính bằng:

$$
w_{+}=\frac{N_{-}}{N_{+}}.
$$

$N_{-}$ và $N_{+}$ là số hàng không fraud và fraud của tập fit. Run này có ROC-AUC 0,939942; tại ngưỡng 0,50, recall 0,8550 nhưng có 17.173 FP và precision 0,1043. Thay loss đổi tradeoff ở ngưỡng, không cải thiện thứ hạng rõ rệt.

![Hình 3. Learning curves của các run MLP; điểm chọn checkpoint dựa trên validation ROC-AUC.](outputs/figures/figure_03_mlp_learning_curves.jpg)

*Hình 3. Learning curves của các run MLP; điểm chọn checkpoint dựa trên validation ROC-AUC.*

### 3.5. So sánh và đánh giá các mô hình

*Bảng 1. Kết quả các mô hình đơn lẻ trên holdout cố định (ROC-AUC và AP).*

| Mô hình/run Phase 1 | Holdout ROC-AUC | Holdout AP | Nhận xét chính |
|---|---:|---:|---|
| Logistic Regression | 0,939222 | 0,473676 | Mốc tuyến tính, gap nhỏ |
| Random Forest | 0,924625 | 0,357432 | Gap train–validation lớn |
| XGBoost cơ sở | 0,942850 | 0,488621 | ROC-AUC cao nhất trong ba boosting cơ sở |
| LightGBM cơ sở | 0,942481 | 0,487108 | Fit train mạnh, gap lớn |
| CatBoost cơ sở | 0,942661 | 0,492784 | AP cao nhất trong ba boosting cơ sở |
| XGBoost feature mở rộng | 0,943388 | 0,492438 | Mốc ML đơn lẻ tốt hơn run XGBoost cơ sở |
| LightGBM feature mở rộng | 0,943060 | 0,488550 | Cải thiện ROC-AUC nhỏ, gap tăng |
| MLP v2, learning rate 0,0005 | 0,940281 | 0,479217 | Mô hình DL được chọn cho ensemble |

Các giá trị đều trên cùng holdout cố định, không phải điểm Kaggle. Ở ngưỡng 0,50, XGBoost feature mở rộng có 712 TP, 252 FP, 1.626 FN, 137.402 TN, tương ứng precision 0,7386, recall 0,3045. Mô hình xếp hạng tốt nhưng vẫn bỏ sót 1.626/2.338 fraud nếu giữ ngưỡng này. Việc chọn ngưỡng vận hành cần một bài toán chi phí và kiểm định riêng; không thể suy từ ROC-AUC đơn thuần.

### 3.6. Kết hợp ML/DL bằng Ensemble Learning

Ensemble kiểm tra khả năng bổ sung sai số giữa XGBoost, CatBoost, LightGBM và MLP. Probability ensemble cộng xác suất:

$$
p_{\mathrm{mix}}(\boldsymbol{x})
=\sum_{m=1}^{M}w_{m} p_{m}(\boldsymbol{x}),
\qquad w_{m}\geq 0,\quad \sum_{m=1}^{M}w_{m}=1.
$$

$p_{m}$ là xác suất của model $m$, $w_{m}$ là trọng số. Lưới bước 0,05 có 969 tổ hợp với mọi trọng số dương. Bộ trọng số XGBoost/CatBoost/LightGBM/MLP là 0,40/0,30/0,25/0,05, cho holdout ROC-AUC 0,943525 và AP 0,494312. MLP yếu hơn cây khi đứng riêng nhưng có đóng góp nhỏ trên holdout đã dùng chọn trọng số; điều này chưa chứng minh lợi ích ở quần thể khác.

Rank ensemble đổi mỗi vector dự đoán thành thứ hạng rồi cộng có trọng số:

$$
r_{m}(i)=\frac{\operatorname{rank}_{m}(i)-1}{n-1},
\qquad
s_{i}=\sum_{m=1}^{M}w_{m} r_{m}(i).
$$

Với $n$ hàng trong tập đang xếp, rank trung bình xử lý điểm bằng nhau; $s_{i}$ là score, không phải xác suất hiệu chuẩn. Optimized Rank Ensemble dùng trọng số 0,30/0,30/0,35/0,05 theo thứ tự bốn model trên, đạt holdout ROC-AUC/AP 0,944010/0,496160, cao hơn probability ensemble cùng holdout.

CV ensemble fit bốn base model qua 5 outer fold, tạo OOF rồi thử probability average, rank average và logistic stack. Rank average có OOF ROC-AUC/AP 0,946629/0,508026 và holdout 0,943855/0,496070; logistic stack có holdout ROC-AUC 0,943498. Rank average thấp hơn Optimized Rank Ensemble trước đó 0,000155 trên cùng holdout. CV ensemble được giữ làm prior và phép kiểm tra độ ổn định, không xem là cải thiện của mốc rank trước đó.

### 3.7. Hạn chế của mô hình cơ sở và định hướng cải tiến

Cây boosting và ensemble cải thiện mốc tuyến tính, nhưng cây sâu có gap lớn, còn MLP chưa vượt XGBoost. Trọng số ensemble chọn trên holdout cũng có nguy cơ lạc quan. Phase 2 vì thế thử cây nông với chữ số và target encoding đúng fold, sau đó bổ sung các nhánh có sai số khác XGBoost. Phiên bản chỉ được giữ khi OOF, holdout và độ ổn định đủ hỗ trợ.

## 4. Phase 2 — Nghiên cứu và cải tiến mô hình

### 4.1. Optimal V1 — Digit Target Encoding

V1 thử cây nông và giả thuyết mẫu chữ số của `amount_usd`, `velocity_score`, `merchant_risk_score` mang tín hiệu mà cây trên giá trị liên tục khó bắt. Trên train, số tiền kết thúc `.00` có fraud rate 2,032% còn `.99` là 1,464%; một quy tắc chung cho cả hai đuôi không được dữ liệu ủng hộ. Feature cent/ratio thông thường cũng không cải thiện một số screen LightGBM nông.

Nguyên lý và triển khai. Phép tạo khóa nhân trị tuyệt đối của biến số với 100, làm tròn thành số nguyên, rồi tạo khóa như hai chữ số đầu và hai chữ số cuối. Với khóa $k$, target encoding làm mượt là

$$
\operatorname{TE}(k)=\frac{s_{k}+\alpha p}{n_{k}+\alpha},\qquad \alpha=30.
$$

trong đó $n_{k}$ là số hàng có khóa $k$, $s_{k}$ là số fraud của nhóm đó và $p$ là fraud rate của phần train đang fit mapping. Nhóm nhỏ bị kéo về $p$; khóa chưa thấy cũng nhận $p$. Trong từng outer train, `StratifiedKFold(5, shuffle=True, random_state=42)` mã hóa hàng train bằng mapping từ bốn inner fold còn lại; outer validation/test nhận mapping fit trên toàn outer train. V1 thử ba biến số rồi mở rộng lên sáu biến (`hours_since_last_txn`, `distance_from_home_km`, `account_balance_usd` được thêm). Trong phiên bản đầu, tên khóa `cent` và `last2` cùng lấy `scaled % 100`, nên có sự trùng thông tin; V2 bỏ bản trùng này. Đây là hạn chế triển khai đáng lưu ý khi diễn giải số lượng khóa, không phải hai nguồn tín hiệu độc lập.

XGBoost digit dùng cây depth 3, tối đa 1.300 estimators, learning rate 0,044, subsample và colsample 0,85, scale_pos_weight 2,3. V1 sàng lọc 3 fold, xác nhận 5 fold. Phương án cuối ghép hai nhánh digit và prior ML/DL:

$$
\begin{aligned}
P&=0{,}30XGB+0{,}30CatBoost+0{,}35LightGBM+0{,}05MLP,\\
R_{6}&=0{,}50D_{6}+0{,}30D_{3}+0{,}20P.
\end{aligned}
$$

$D_{6},D_{3}$ là nhánh digit sáu/ba biến; $P$ là probability blend ML/DL từ CV trước đó. Trọng số MLP hiệu dụng trong $R_{6}$ là 1%. Kết quả xác nhận V1: OOF ROC-AUC/AP 0,948943/0,522384; holdout 0,945997/0,508393, tăng 0,001987 ROC-AUC so optimized rank cơ sở. Public/Private đạt 0,94951/0,94619. Gain không thể quy riêng cho một khóa chữ số.

### 4.2. Optimal V2 — Mở rộng đặc trưng và Feature Interaction

V1 chưa đưa một số biến có tín hiệu đơn biến mạnh vào khóa: AUC trên train là 0,749903 với `merchant_risk_score`, 0,712591 với `velocity_score`, 0,710328 với `cvv_retry_count`. V2 thử thêm CVV retries, số giao dịch 24 giờ, tuổi khách hàng, tranh chấp trước đó và tương tác chữ số với ngữ cảnh. AUC đơn biến chỉ là lý do thử, chưa chứng minh đóng góp kết hợp.

Thiết kế. V2 tạo `cent` và `leading2` trên sáu biến V1 cùng bốn biến bổ sung, rồi bản `combined` thêm ba khóa ghép: `merchant_risk_score` prefix × `cvv_retry_count`, `velocity_score` prefix × `is_new_merchant`, `amount_usd` prefix × `merchant_category`. Mỗi khóa ghép được target encode bằng đúng công thức target encoding và inner 5 fold ở mục 4.1. Về mặt thống kê, nó xấp xỉ tỷ lệ fraud có điều kiện theo cặp khóa, với shrinkage về prior; số nhóm tăng nhanh nên smoothing và fold-local fit là thiết yếu. Biến thể `numeric_extended` dùng XGBoost depth 3; `combined` dùng depth 2 để giới hạn độ phức tạp khi đã thêm tương tác. Hai nhánh giữ learning rate 0,044 và `scale_pos_weight=2.3` của V1. LightGBM combined được thử ở screen nhưng không đóng góp đủ; CatBoost không được refit ở vòng xác nhận này.

Screen 3-fold cho numeric_extended ROC-AUC 0,949092, combined depth 2 đạt 0,948968; blend 50/50 đạt 0,949429. Đây chỉ là tín hiệu sàng lọc. Sau xác nhận trên cùng 5 fold, V2 chọn:

$$
V_{2}=0{,}40N_{3}+0{,}40C_{2}+0{,}20R_{6}.
$$

$N_{3}$ là XGBoost numeric depth 3, $C_{2}$ là combined depth 2 và $R_{6}$ là tổ hợp V1. OOF ROC-AUC/AP đạt 0,949599/0,525124; holdout 0,946724/0,509922. So V1, ROC-AUC tăng 0,000656 OOF và 0,000727 holdout. Holdout là điều kiện giữ lại sau chọn OOF nhưng đã được xem trước đó. Public/Private đạt 0,94970/0,94702; chưa thể quy gain cho từng interaction.

### 4.3. Optimal V3 — Residual Analysis và Precision Encoding

Động cơ. V2 cải thiện điểm chung nhưng phân tích OOF residual cho thấy trong 9.351 fraud của phần train có 2.568 giao dịch nằm dưới phân vị 95% toàn cục của score; trong nhóm `No Authentication`, ROC-AUC nội nhóm 0,9350. Nhóm dùng hiện tượng này để thử khóa rủi ro/velocity gắn với phương thức xác thực. Các thống kê này định hướng feature, không phải một bài toán huấn luyện riêng chỉ trên các hàng lỗi, vì làm vậy có thể chọn theo nhiễu.

Precision Encoding là tên biến thể đặc trưng V3, không phải chỉ số precision. Nó thêm chữ số hàng phần mười, hàng đơn vị và ba chữ số đầu (độ phân giải 0,1) của merchant_risk_score/velocity_score, chữ số hàng đơn vị phần đô la của amount_usd, cùng hai khóa prefix × auth_method. Giả thuyết là độ phân giải và ngữ cảnh xác thực giúp phân biệt những fraud V2 xếp thấp. Mọi khóa dùng công thức TE ở mục 4.1 với inner 5 fold; XGBoost precision depth 3. Smoothing giảm biến động nhóm hiếm nhưng không bảo đảm hết quá khớp.

Screen 3-fold thử precision XGBoost, hai seed XGBoost, CatBoost và LightGBM; assignment khác vector V2 đã lưu nên chỉ dùng để chọn hướng. Xác nhận 5-fold yêu cầu OOF tăng ít nhất 0,0001, tối thiểu 4/5 fold tốt hơn và holdout vượt V2. Blend V3 được tính theo thứ hạng:

$$
S_{3}=0{,}80\,r(V_{2})+0{,}20\,r(X_{\mathrm{precision}}).
$$

Ở đây $r$ là phép đổi dự đoán thành thứ hạng trên tập đang đánh giá, $V_{2}$ là score của V2 và $X_{\mathrm{precision}}$ là dự đoán từ nhánh XGBoost dùng Precision Encoding. Blend đạt OOF ROC-AUC/AP 0,949737/0,525692 và holdout 0,946788/0,510320. Delta holdout so V2 chỉ 0,000064 dù 5/5 fold dương. Public V3 0,94957 thấp hơn V2 0,94970; Private 0,94710 cao hơn 0,94702. OOF cải thiện không bảo đảm Public tăng.

### 4.4. Optimal V4 — EBM và Rank Ensemble

Động cơ. Các biến thể V1–V3 vẫn dựa chủ yếu vào XGBoost; thêm seed hay đổi depth có thể tạo dự đoán tương quan mạnh với V2. V4 thử một mô hình có cấu trúc khác: Explainable Boosting Machine (EBM), cùng Logistic Regression và MLP trên bộ precision digit encoding đã được kiểm soát theo fold. EBM thuộc họ mô hình cộng có tương tác cặp giới hạn ([InterpretML](https://interpret.ml/docs/ebm.html)); với phân loại nhị phân có thể viết

$$
\operatorname{logit}(\hat p)=\beta_{0}+\sum_{j=1}^{d} f_{j}(x_{j})+\sum_{(j,k)\in I}f_{jk}(x_{j},x_{k}).
$$

trong đó $f_{j}$ là hàm học từ một feature, $f_{jk}$ là hiệu ứng cặp và $I$ là tập tương tác được chọn. Cấu trúc cộng cho phép phi tuyến từng biến mà không cần cây sâu; số tương tác giới hạn làm mô hình khác hướng với boosting cây nhiều nhánh.

Ở V4, mô hình dùng `ExplainableBoostingClassifier` với biến số/digit TE kiểu continuous, categorical/boolean kiểu nominal; `max_bins=128`, `max_interaction_bins=32`, `interactions=8`, `outer_bags=2`, `learning_rate=0,03`, tối đa 3.000 vòng, early stopping 75 vòng, `validation_size=0,15`, `min_samples_leaf=50`. Mỗi outer fold tự chuẩn bị precision encoding; EBM tự fit trên outer train và dự đoán outer validation/holdout/test. EBM đơn lẻ đạt OOF ROC-AUC 0,950001, AP 0,526761; holdout ROC-AUC 0,946944, AP 0,513976. Logistic với digit encoding (OOF 0,946477, holdout 0,942321) và MLP tương ứng (OOF 0,947169, holdout 0,943955) yếu hơn, nên không được chọn độc lập.

V4 chọn rank blend từ các ứng viên cố định:

$$
S_{4}=0{,}80\,r(V_{2})+0{,}20\,r(EBM).
$$

$r$ biến xác suất thành thứ hạng trên tập đang đánh giá. OOF ROC-AUC/AP là 0,949976/0,526992; holdout 0,946940/0,511701. So V2, ROC-AUC tăng 0,000377 OOF và 0,000216 holdout, với 5/5 fold dương. Tuy nhiên OOF ROC-AUC của blend thấp hơn EBM đơn lẻ khoảng 0,000025; lựa chọn dựa trên tiêu chí OOF/fold và điều kiện holdout so V2, không phải thắng mọi metric. Public/Private đạt 0,94978/0,94718.

### 4.5. Optimal V5 — Stacking và đánh giá độ ổn định

Câu hỏi nghiên cứu. Sau V4, việc thêm một mô hình nữa cần chứng minh lợi ích ngoài mẫu lớn hơn dao động do chọn nhiều lần trên cùng holdout. V5 thử RealMLP, logit stacking, kiểm tra độ nhạy meta fold, residual audit, xRFM và LightGBM `linear_tree`. Mục tiêu là tìm tín hiệu bổ sung cho V4 hoặc xác định rằng gain quá nhỏ để tin cậy, chứ không mặc định phiên bản mới phải thắng.

RealMLP đạt ROC-AUC 0,942090 trên một fold screen, thấp hơn V4 cùng hàng 0,949202; thêm 10% rank còn giảm V4. xRFM không tạo prediction hợp lệ trong giới hạn tài nguyên, nên không kết luận chất lượng. LightGBM `linear_tree` trên feature gốc đạt 0,942670 ở fold screen. Sau khi thêm precision digit encoding, blend 90% V4 + 10% linear tree đạt OOF 3-fold 0,950077 so V4 0,949976. Nhưng xác nhận 5-fold chỉ đạt OOF 0,950033 và holdout 0,946900, thấp hơn V4 0,946940. Nhánh này bị loại.

V5 dùng cross-fitted logit stacking trên bốn base stream: V2, EBM V4, Logistic V4 và MLP V4. Với OOF prediction $p_{i,m}$ của hàng $i$ từ model $m$, đầu vào meta và xác suất meta là:

$$
\begin{aligned}
\tilde p_{i,m}&=\operatorname{clip}(p_{i,m},10^{-6},1-10^{-6}),\\
z_{i,m}&=\log\!\left(\frac{\tilde p_{i,m}}{1-\tilde p_{i,m}}\right),\\
\hat p_{i}&=\sigma\!\left(a+\sum_{m=1}^{4}b_{m}
\operatorname{std}(z_{i,m})\right).
\end{aligned}
$$

Hàm clip tránh logit vô hạn; std dùng scaler fit trong meta-train fold, $a,b_{m}$ là hệ số Logistic Regression với C=0,1. Mỗi meta fold fit trên bốn fold còn lại; sau OOF meta, mô hình fit trên toàn bộ base OOF để dự đoán holdout/test.

Stack đạt OOF ROC-AUC/AP 0,950294/0,528467 và holdout 0,947018/0,513555. Delta holdout ROC-AUC so V4 chỉ +0,000079; khoảng 95% từ 120 lần paired stratified bootstrap là [−0,000134; 0,000369], chứa 0. Đổi seed meta fold cho OOF 0,950338 nhưng vẫn dùng cùng base OOF. Hơn nữa, khi meta-validation là fold (k), base OOF của các hàng meta-train ở fold khác có thể đến từ base model đã fit trên cả nhãn ở fold (k). Vì vậy meta-training phụ thuộc gián tiếp vào nhãn meta-validation, dù hàng đó không trực tiếp vào lần fit meta-model. Cross-fitting này không tạo đánh giá nested độc lập, và việc chọn base/feature/blend qua nhiều vòng còn gây selection bias. V5 được xuất từ prediction stack đã lưu, không refit; Public/Private 0,94976/0,94723 so với V4 0,94978/0,94718. Chênh lệch nhỏ không xác lập V5 tốt hơn.

### 4.6. Optimal V6 — Full-data Refit các nhánh XGBoost

Động cơ. Các phương án V1–V5 được xây trên 80% dữ liệu nhãn, dành 20% làm holdout. Sau khi chốt cấu trúc V4, nhóm thử tăng lượng dữ liệu học cho nhánh XGBoost bằng cách refit trên toàn bộ 699.960 giao dịch. Đây là bước tạo prediction test theo cấu hình đã chọn, không phải một vòng chọn tham số mới. Full-data 5-fold nghĩa là mỗi model fold fit trên 559.968 hàng và dự đoán test; năm vector test được lấy trung bình. Nó không phải một model đơn fit trên cả 699.960 hàng một lần. Target encoding tiếp tục dùng inner 5 fold bên trong phần train của từng fold refit.

V6 refit bốn nhánh XGBoost: `numeric_extended` depth 3, `combined` depth 2, `digit6` depth 3 và `digit3` depth 3, mỗi nhánh 5 fold. Các tham số trọng yếu vẫn là tối đa 1.300 cây, learning rate 0,044, `subsample=colsample_bytree=0,85`, `scale_pos_weight=2,3`. Nguồn prior ML/DL của V1/V2 được giữ nguyên. Dự định refit EBM của V4 dừng ở fold đầu vì ngưỡng bảo vệ RAM hệ thống vượt 85%; không có EBM fold mới được nhận. V6 vì vậy dùng prediction test EBM V4 đã lưu, vốn được fit theo giao thức 80% train cũ. V6 là partial refit, dù bốn nhánh XGBoost đã dùng full data theo fold.

Trong V6, $X_{1},X_{2},X_{3},X_{4}$ lần lượt là trung bình prediction test của XGBoost numeric, combined, digit6 và digit3 qua năm fold. $E_{4}$ là dự đoán EBM V4 dùng lại. Prior ML/DL $P$ và công thức cuối là:

$$
\begin{aligned}
P&=0{,}30XGB_{\mathrm{prior}}+0{,}30Cat_{\mathrm{prior}}\\
 &\quad+0{,}35LGBM_{\mathrm{prior}}+0{,}05MLP_{\mathrm{prior}},\\
R_{6}&=0{,}50X_{3}+0{,}30X_{4}+0{,}20P,\\
V_{2}^{*}&=0{,}40X_{1}+0{,}40X_{2}+0{,}20R_{6},\\
S_{6}&=0{,}80\,r(V_{2}^{*})+0{,}20\,r(E_{4}).
\end{aligned}
$$

Các nhánh $X_{j}$ được refit trên dữ liệu nhãn đầy đủ theo fold; $P$ và $E_{4}$ vẫn là prediction cũ. Đây là partial refit, không phải huấn luyện lại toàn hệ thống.

Ở bước cuối, với vector score $\boldsymbol{q}$ gồm 299.984 hàng test, hàm rank được định nghĩa:

$$
r(q_{i})=\frac{\left[\operatorname{rankdata}(\boldsymbol{q};\,\mathrm{average})\right]_{i}}{n}.
$$

Khác ensemble cơ sở, phép rank này chia cho $n$; $S_{6}$ là score xếp hạng, không phải xác suất hiệu chuẩn. Prior ML/DL chiếm 4% trong tổ hợp xác suất $V_{2}^{*}$ (tích hai trọng số 0,20), không phải “4% xác suất đầu ra” sau rank; EBM V4 chiếm 20% ở tầng rank. Holdout cũ đã tham gia refit XGBoost nên CSV V6 không có OOF/holdout độc lập. Public/Private đạt 0,95017/0,94746.

![Hình 4. Kiến trúc ensemble cuối của V6 và V7.](outputs/figures/figure_04_final_ensemble.png)

*Hình 4. Kiến trúc ensemble cuối: bốn nhánh XGBoost được refit ở V6; EBM V4 được dùng lại ở V6 và refit ở V7. Prior ML/DL vẫn dùng lại ở cả hai.*

### 4.7. Optimal V7 — Full-data Refit EBM

V6 còn dùng EBM cũ, nên V7 thử refit EBM trên nhiều nhãn hơn. Một thử nghiệm Leave-One-Out target encoding (smoothing 30, support tối thiểu 20) trên năm fold cũ chỉ đạt OOF/holdout ROC-AUC 0,789398/0,780965, so với digit encoding cũ 0,949210/0,946455 trong cùng kiểm tra. Có thể việc loại nhãn của chính hàng train tạo chênh lệch phân phối encoding giữa train và validation ở các nhóm ít mẫu; dữ liệu hiện có chưa kiểm định nguyên nhân đó. Leave-One-Out bị loại theo kết quả. Ba biến thể EBM khác chỉ được screen trên một fold và không vượt cấu hình V4 về ROC-AUC, nên cấu hình V4 được giữ.

Để hoàn tất EBM mà không vượt giới hạn RAM, V7 chỉ giữ ma trận test cần thiết và dùng một worker. Năm fold EBM trên toàn bộ nhãn hoàn tất; mỗi fold fit 559.968 hàng, precision digit encoding theo inner 5 fold, max_bins 128, max_interaction_bins 32, tám tương tác, learning rate 0,03, tối đa 3.000 vòng và early stopping 75. Bộ đặc trưng và trọng số ensemble giữ như V4. Bước tổng hợp dùng 20 prediction fold XGBoost của V6, trung bình năm prediction EBM V7 thành $E_{7}$, và giữ prior ML/DL. Công thức thay đúng nhánh EBM:

$$
S_{7}=0{,}80\,r(V_{2}^{*})+0{,}20\,r(E_{7}).
$$

$E_{7}$ là dự đoán EBM refit; $V_{2}^{*}$ và $r$ giống V6. V7 vẫn là partial refit của toàn hệ thống vì prior ML/DL chưa refit.

Thử Leave-One-Out và capacity screen chỉ đánh giá thành phần trên giao thức cũ, không đo chất lượng tổ hợp $S_{7}$ sau refit. Holdout cũ đã xuất hiện trong training fold XGBoost và EBM; không có OOF/holdout độc lập mới cho CSV V7. Điểm Kaggle là Public 0,95024, Private 0,94738. Việc Public cao hơn V6 0,00007 nhưng Private thấp hơn 0,00008 cho thấy không có cơ sở nói V7 nhìn chung tốt hơn V6; thay EBM làm đổi thứ tự một số giao dịch và hai phần test ẩn phản hồi khác nhau với thay đổi nhỏ này.

### 4.8. Tổng hợp hiệu quả cải tiến

V1–V2 cải thiện mốc cơ sở nhờ cây nông và digit target encoding đúng fold. V3 có gain nhỏ; V4 thêm EBM nhưng blend không thắng EBM đơn lẻ ở mọi metric. V5 tăng OOF mà bootstrap holdout vẫn chứa 0. V6/V7 chỉ có thể so CSV cuối qua Public/Private vì holdout cũ đã tham gia refit.

## 5. Tổng hợp kết quả và thảo luận

### 5.1. Kết quả nội bộ trên OOF và holdout

*Bảng 2. Kết quả nội bộ: OOF trên phần train và holdout 20% được báo cáo riêng.*

| Phương án | OOF ROC-AUC | OOF AP | Holdout ROC-AUC | Holdout AP | Phạm vi |
|---|---:|---:|---:|---:|---|
| XGBoost feature mở rộng, Phase 1 | — | — | 0,943388 | 0,492438 | Một run baseline |
| ML/DL probability ensemble | — | — | 0,943525 | 0,494312 | Trọng số chọn trên holdout |
| Optimized Rank Ensemble | — | — | 0,944010 | 0,496160 | Trọng số chọn trên holdout |
| CV Ensemble rank average | 0,946629 | 0,508026 | 0,943855 | 0,496070 | OOF trên 559.968 hàng |
| Optimal V1 | 0,948943 | 0,522384 | 0,945997 | 0,508393 | 5 fold Phase 2 |
| Optimal V2 | 0,949599 | 0,525124 | 0,946724 | 0,509922 | 5 fold Phase 2 |
| Optimal V3 | 0,949737 | 0,525692 | 0,946788 | 0,510320 | 5 fold Phase 2 |
| Optimal V4 | 0,949976 | 0,526992 | 0,946940 | 0,511701 | 5 fold Phase 2 |
| Optimal V5 stack | 0,950294 | 0,528467 | 0,947018 | 0,513555 | Cross-fit meta, gain holdout chưa chắc chắn |
| Optimal V6/V7 CSV cuối | — | — | — | — | Holdout cũ đã tham gia refit |

Các giá trị OOF của CV ensemble và V1–V5 được tính trên phần train của holdout cố định; chúng không phải điểm trên cùng những hàng như holdout. AP trong mọi hàng là `average_precision_score`. Không có kiểm định thống kê đủ để gắn các delta rất nhỏ ở V3/V5 với cải thiện thật trên quần thể mới.

### 5.2. Đầy đủ 12 submission Kaggle

*Bảng 3. Đầy đủ 12 submission; Public và Private là hai phần test ẩn của Kaggle.*

| Submission | Public ROC-AUC | Private ROC-AUC |
|---|---:|---:|
| MLP | 0,94320 | 0,93858 |
| XGBoost | 0,94603 | 0,94246 |
| ML/DL Ensemble | 0,94678 | 0,94290 |
| Optimized Rank Ensemble | 0,94658 | 0,94245 |
| CV Ensemble | 0,94638 | 0,94242 |
| Optimal V1 | 0,94951 | 0,94619 |
| Optimal V2 | 0,94970 | 0,94702 |
| Optimal V3 | 0,94957 | 0,94710 |
| Optimal V4 | 0,94978 | 0,94718 |
| Optimal V5 | 0,94976 | 0,94723 |
| Optimal V6 | 0,95017 | 0,94746 |
| Optimal V7 | 0,95024 | 0,94738 |

Hai cột là hai phần test ẩn khác nhau của Kaggle; không được cộng vào bảng holdout như một metric cùng sample. So với ML/DL Ensemble, V6 tăng Private 0,00456 và V7 tăng Public 0,00346. Tuy nhiên bảng cũng có phản ví dụ: Optimized Rank Ensemble và CV Ensemble có holdout tương đối tốt nhưng Public/Private thấp hơn ML/DL Ensemble; V3 thấp hơn V2 ở Public; V5 thấp hơn V4 ở Public. Điểm nội bộ và leaderboard có thể đổi thứ tự do khác tập đánh giá, sai số lấy mẫu và quá trình chọn nhiều ứng viên.

![Hình 5. Kết quả 12 submission Kaggle.](outputs/figures/figure_05_kaggle_results.png)

*Hình 5. ROC-AUC Public và Private của 12 submission Kaggle; các điểm trùng Bảng 3.*

V6 dùng EBM V4, V7 dùng EBM refit; thay thành phần này có thể đổi xếp hạng test. Public V7 cao hơn V6 0,00007, Private thấp hơn 0,00008. Hai phần test ẩn chứa các cặp giao dịch khác nhau, nhưng không có nhãn để xác định nguyên nhân đảo chiều hay độ chắc chắn thống kê. V6 cao nhất Private và V7 cao nhất Public trong 12 kết quả. Public đã được quan sát trong quá trình nghiên cứu nên có nguy cơ thích nghi với leaderboard.

## 6. Hạn chế, hướng phát triển và kết luận

Holdout ngẫu nhiên theo giao dịch không đo được khả năng tổng quát hóa qua thời gian/khách hàng vì thiếu timestamp và ID nhóm đáng tin cậy. Cần xác minh `merchant_risk_score` và `is_ai_generated_scam_attempt` có sẵn tại thời điểm dự đoán. Target encoding theo fold tránh rò rỉ trực tiếp, song nhiều vòng chọn trên cùng OOF/holdout vẫn có thể lạc quan; V5 còn phụ thuộc nhãn gián tiếp, V6/V7 không có local metric độc lập mới. Rank score không phải xác suất hiệu chuẩn, nên chưa đủ để đặt ngưỡng vận hành. Khả năng dựng lại CSV V6/V7 từ prediction lưu sẵn không chứng minh tái lập toàn bộ training.

Hướng tiếp theo là thu thập timestamp và định danh nhóm đáng tin cậy để đánh giá theo thời gian/khách hàng; dành tập cuối chưa dùng khi chọn mô hình hoặc thực hiện Nested CV toàn quy trình. Cần kiểm tra hiệu chuẩn xác suất, chọn ngưỡng theo chi phí cảnh báo sai và bỏ sót, và ablation các nhóm digit/EBM. Trên dữ liệu cuộc thi, cây nông với digit target encoding, tương tác và EBM cải thiện mốc cơ sở, nhưng các gain rất nhỏ ở V5–V7 chưa đủ để suy ra hiệu quả vận hành thực tế.

## Tài liệu tham khảo

1. Kaggle, [*Playground Series — Season 6, Episode 11: Predicting Credit Card Fraud*](https://www.kaggle.com/competitions/playground-series-s6e11), trang cuộc thi và metric chính.
2. L. Breiman (2001), [“Random Forests”](https://www.cs.utexas.edu/~shivaram/readings/b2hd-Breiman2001.html), *Machine Learning*, 45, 5–32.
3. T. Chen và C. Guestrin (2016), [“XGBoost: A Scalable Tree Boosting System”](https://arxiv.org/abs/1603.02754), *KDD 2016*.
4. G. Ke và cộng sự (2017), [“LightGBM: A Highly Efficient Gradient Boosting Decision Tree”](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html), *NeurIPS 2017*.
5. L. Prokhorenkova và cộng sự (2018), [“CatBoost: unbiased boosting with categorical features”](https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html), *NeurIPS 2018*.
6. D. P. Kingma và J. Ba (2015), [“Adam: A Method for Stochastic Optimization”](https://arxiv.org/abs/1412.6980), *ICLR 2015*.
7. InterpretML, [*Explainable Boosting Machine*](https://interpret.ml/docs/ebm.html) và [API `ExplainableBoostingClassifier`](https://interpret.ml/docs/python/api/ExplainableBoostingClassifier.html).
8. scikit-learn, tài liệu [`roc_auc_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html), [`average_precision_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) và [`StratifiedKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html).
