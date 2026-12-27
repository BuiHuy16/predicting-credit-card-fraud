# Bàn giao dự án Predicting Credit Card Fraud

## Trạng thái dự án

**Bài tập lớn đã hoàn thành về mặt kỹ thuật. Nhóm hiện chuẩn bị vấn đáp/bảo vệ.** Nhóm đã xác nhận giai đoạn hiện tại khi bàn giao. Các kết quả dưới đây được đối chiếu với repository ngày 27/12/2026, trên nhánh `docs/defense`, commit `85469f3`.

| Phần đã hoàn thành | Bằng chứng |
|---|---|
| Khảo sát dữ liệu, EDA, chia tập và tiền xử lý | Notebook có output, danh sách ID holdout cố định và mã xử lý theo fold. [Notebook EDA](notebooks/01_eda.ipynb) · [Giao thức đánh giá](docs/02_VALIDATION_PROTOCOL.md) |
| Triển khai, huấn luyện và so sánh mô hình | Có kết quả của 5 họ mô hình ML, 5 run MLP, các ensemble và phân tích sai số trên cùng holdout. [Đánh giá mô hình cơ sở](docs/04_MODEL_EVALUATION.md) |
| Nghiên cứu tối ưu và đánh giá cuối | Đã ghi nhận quyết định của 27 vòng V1–V7, kể cả thử nghiệm dừng sớm. Trong 12 submission Kaggle, **V6 đạt Private ROC-AUC cao nhất (0.94746)** và **V7 đạt Public ROC-AUC cao nhất (0.95024)**. Holdout cũ đã tham gia refit nên hai CSV cuối không có điểm holdout độc lập. [Lịch sử thực nghiệm](experiments/comparison/final_results.csv) · [Minh chứng Kaggle](docs/06_KAGGLE_RESULTS.md) |
| Báo cáo và tái tạo kết quả | Đã có báo cáo PDF, nguồn LaTeX và bộ artifact dựng lại hai CSV cuối từ prediction đã lưu, với checksum khớp manifest. [Báo cáo](reports/main.pdf) · [Kiểm chứng tái tạo](docs/07_REPRODUCIBILITY.md) |

**Cách dùng tài liệu khi vấn đáp.** Mục 4–7 giải thích nhóm đã làm gì, vì sao chọn từng phương án và bằng chứng cho từng kết luận. Mục 10 dành cho LLM hỗ trợ ôn tập, đặt câu hỏi phản biện và kiểm tra phát biểu trong báo cáo. Mục 8 là tài liệu tra cứu khi có nhu cầu tái tạo. Thông tin hành chính của học phần được ghi riêng ở cuối mục 9.

## Mục lục

1. [Đề tài và phạm vi](#de-tai)
2. [Yêu cầu và các mốc](#yeu-cau)
3. [Kiến trúc và cấu trúc repository](#kien-truc)
4. [Dữ liệu và giao thức chia tập](#du-lieu)
5. [EDA và tiền xử lý](#tien-xu-ly)
6. [Lịch sử lựa chọn mô hình](#mo-hinh)
7. [Thực nghiệm và kết quả](#ket-qua)
8. [Tham chiếu cài đặt và tái tạo](#cach-chay)
9. [Kết quả bàn giao, phân công và thông tin học phần](#tien-do)
10. [Chuẩn bị vấn đáp và vai trò của LLM](#tiep-theo)
11. [Tra cứu nguồn và quy ước](#tra-cuu)

<a id="de-tai"></a>
## 1. Đề tài và phạm vi

**Dự đoán gian lận giao dịch thẻ tín dụng bằng học máy và học sâu** là bài tập lớn môn Học máy, lớp INT3405E 4, Trường Đại học Công nghệ, ĐHQGHN. Trong một lượng lớn giao dịch hợp lệ, nhóm muốn xếp giao dịch gian lận đủ cao để ưu tiên kiểm tra. Dữ liệu bảng của Kaggle cho phép so sánh một baseline tuyến tính, các mô hình cây và mạng nơ-ron bằng cùng một phép đánh giá dù lớp dương chỉ chiếm khoảng 1,67%. [Báo cáo PDF của nhóm](reports/main.pdf) · [Nguồn LaTeX](reports/main.tex)

Mỗi hàng đầu vào là một giao dịch với 24 đặc trưng. Nhãn huấn luyện `is_fraud` bằng 1 khi có gian lận. Đầu ra cho mỗi ID test là một số trong [0, 1] dùng để xếp hạng. Các mô hình đơn xuất xác suất ước lượng, còn rank ensemble xuất điểm theo thứ hạng. Mục tiêu cuộc thi là ROC-AUC trên test ẩn. Phạm vi thực hiện gồm EDA, so sánh ML/DL, tối ưu ensemble, xuất CSV và đối chiếu điểm. Quyết định chặn giao dịch, ngưỡng theo chi phí, dịch vụ thời gian thực và hiệu quả trên giao dịch ngân hàng thực tế nằm ngoài phạm vi đã đánh giá. Nghiên cứu V1–V7 dùng dữ liệu cuộc thi. [Báo cáo Markdown](reports/demo/REPORT.md) · [Tổng quan](README.md)

<a id="yeu-cau"></a>
## 2. Yêu cầu và các mốc

| Nguồn | Điều có bằng chứng | Cách hiểu khi bàn giao |
|---|---|---|
| Cuộc thi, theo README và báo cáo | Nộp CSV gồm đúng `id,is_fraud`, đủ ID theo thứ tự mẫu, để Kaggle chấm ROC-AUC. | Đây là hợp đồng đầu ra. Ngưỡng 0,50 không áp dụng khi nộp. |
| Báo cáo môn học | Chú thích đầu `reports/main.tex` ghi giữ lớp, cỡ chữ, khổ giấy và lề của template giảng viên cung cấp. Source dùng `IEEEtran`, tùy chọn 9pt, conference, A4, compsocconf. PDF hiện có 11 trang. | Có bằng chứng về mẫu đã dùng. Chưa tìm thấy đề bài gốc, rubric, trọng số chấm, giới hạn trang hoặc yêu cầu chính thức về slide, demo và thời lượng trình bày. |
| Roadmap của nhóm trong Git | Kế hoạch 19–30/11/2026, ghi mốc hoàn thành và nộp 30/11. Mục tiêu gồm EDA, split chung, baseline + ít nhất một ML mạnh hơn, MLP PyTorch, so sánh bằng ROC-AUC, test, CSV, minh chứng Kaggle, báo cáo, slide và hướng dẫn chạy. Phạm vi nhóm tự đặt là ML + DL, không dùng LLM làm mô hình dự đoán. | Roadmap gọi đây là mục tiêu nội bộ. Chưa xác minh 30/11 là hạn chính thức của giảng viên hay ngày nộp thực tế. Tối ưu 27 vòng và V1–V7 là lựa chọn nghiên cứu của nhóm. |

Đọc kế hoạch lịch sử bằng `git show 03d38f0:roadmap.md`. Tệp này đã được bỏ khi tổ chức lại tài liệu. Protocol được chốt ngày 22/11, có run ML ngày 30/11, cập nhật kiểm chứng sau cuộc thi trong tháng 12, và commit ngày 20/12 sửa đường dẫn báo cáo. Các mốc commit cho biết thời điểm thay đổi repository. [Giao thức](docs/02_VALIDATION_PROTOCOL.md) · [Kết quả từng run ML](experiments/ml/results.csv)

<a id="kien-truc"></a>
## 3. Kiến trúc và cấu trúc repository

```text
datasets/       raw/ cho CSV Kaggle, processed/ dành cho dữ liệu sinh ra
notebooks/      01_eda.ipynb, có cả phân tích và output đã lưu
configs/        ml.yaml và 5 YAML cho MLP
src/
  data/         kiểm tra schema, nạp ID holdout, tạo transformer
  models/       MLPipeline, MLFeatureEngineer, FraudMLP
  training/     train_ml, train_dl, final_cv_ensemble, các vòng optimal và script xác nhận
  prediction/   suy luận ML/DL, đối chiếu ID, ghép score và xuất submission
  evaluation/   metric dùng chung
experiments/    validation/, ml/, dl/, comparison/, deep_optimization/,
                evaluation/model_analysis/ và reproducibility/
outputs/        models/, predictions/, logs/, submissions/, figures/, reproducibility/
scripts/        kiểm tra notebook, xuất đánh giá, đóng bundle và dựng lại V6/V7
tests/          schema, split, preprocessing, ML pipeline và hợp đồng prediction
docs/           7 tài liệu kỹ thuật và ảnh minh chứng Kaggle
reports/        main.tex, main.pdf, IEEEtran.cls, figures/ và demo/REPORT.md
reproduced/     bản CSV V6/V7 đã dựng lại tại workspace này, Git bỏ qua
```

**Luồng dữ liệu.** CSV → kiểm tra schema → chia theo ID → fit feature engineering và preprocessing trên phần train → fit ML/MLP → lưu prediction kèm ID, metric, config và model → so sánh cùng split → blend/CV → thử V1–V5 → refit từng thành phần ở V6/V7 → ghép test score theo đúng thứ tự mẫu → CSV Kaggle. Notebook mô tả dữ liệu, các trainer đọc trực tiếp CSV. Chạy notebook trước không phải điều kiện kỹ thuật của trainer. Một lối vào riêng dựng lại V6/V7 từ prediction đã lưu, bỏ qua fit. [Loader](src/data/loading.py) · [Trainer ML](src/training/train_ml.py) · [Trainer DL](src/training/train_dl.py) · [Script dựng CSV](scripts/rebuild_final_submissions.py)

Python dùng pandas/NumPy/SciPy cho dữ liệu, scikit-learn và ba thư viện boosting cho ML, PyTorch cho MLP, InterpretML cho EBM. YAML lưu cấu hình, joblib và checkpoint PyTorch lưu model, CSV/JSON/NPZ lưu kết quả và ma trận dự đoán. JupyterLab, Matplotlib và seaborn phục vụ EDA/biểu đồ, pytest phục vụ kiểm thử, LaTeX tạo báo cáo. Phần lớn checkpoint, prediction và CSV nặng chỉ có ở máy cục bộ. Git giữ metric, manifest, một số CSV phân tích, hình và báo cáo. [Dependency](requirements.txt) · [Quy tắc Git](.gitignore)

<a id="du-lieu"></a>
## 4. Dữ liệu và giao thức chia tập

Nguồn là [Kaggle Playground Series S6E11 – Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11). Bộ đầu vào dự kiến nằm trong `datasets/raw/`. Các con số sau lấy từ audit và output đã lưu trong notebook. [Hướng dẫn lấy dữ liệu](datasets/README.md) · [Audit và EDA](docs/01_DATA_ANALYSIS.md) · [Notebook](notebooks/01_eda.ipynb)

| Tập | Giao dịch | Fraud | Vai trò |
|---|---:|---:|---|
| `train.csv` | 699.960 | 11.689 (1,669953%) | 26 cột gồm ID, 24 feature, nhãn nhị phân |
| Phần train 80% | 559.968 | 9.351 | Fit baseline, tạo các fold nghiên cứu trước refit |
| Holdout 20% | 139.992 | 2.338 | So sánh nội bộ trên cùng giao dịch |
| `test.csv` | 299.984 | Ẩn | 25 cột gồm ID và 24 feature |
| `sample_submission.csv` | 299.984 | Ẩn | Mẫu hai cột, giá trị hằng trong cột score chỉ là placeholder |

| Nhóm | Các cột trong hợp đồng dữ liệu |
|---|---|
| 13 biến số | `amount_usd`, `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`, `card_age_months`, `customer_age`, `account_balance_usd`, `cvv_retry_count`, `velocity_score`, `time_of_day_hour`, `day_of_week`, `merchant_risk_score`, `prior_disputes` |
| 5 biến chuỗi | `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type` |
| 6 biến boolean | `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt` |

Số tiền/số dư mô tả quy mô giao dịch, tần suất và vận tốc mô tả hành vi gần đây, số lần nhập lại CVV và các cờ bất nhất cung cấp tín hiệu rủi ro. `id` là khóa ghép hàng, nằm ngoài ma trận feature. Thiếu timestamp và ID khách hàng đủ tin cậy để chia theo thời gian/nhóm. Audit ghi nhận không có ô thiếu trong ba CSV, giá trị số vô cực, dòng trùng hoàn toàn, ID trùng hoặc ID giao giữa train/test. Hai tập có cùng tập category quan sát được. Các kết luận này chưa được đo lại trên raw tại lần bàn giao.

**Split dùng chung** là `stratified-holdout-v1-seed42-val20-34abc885ee94`. Trong từng lớp, hàm tạo split xếp ID theo hash của seed, nhãn và ID, lấy 20% rồi lưu danh sách ID tăng dần. Trainer nạp danh sách đã lưu. Đã đối chiếu trực tiếp 139.992 ID phân biệt và tiền tố hash `34abc885ee94`. Với CV trước refit, outer folds chỉ chia 559.968 hàng train. Mỗi hàng OOF nhận dự đoán từ model chưa fit trên hàng ấy. Inner folds học encoding từ các hàng train khác. Holdout, OOF và hai phần test ẩn tương ứng với các tập đánh giá riêng. [Danh sách ID](experiments/validation/validation_ids_seed42.csv) · [Mã chia tập](src/data/splitting.py) · [Protocol](docs/02_VALIDATION_PROTOCOL.md)

<a id="tien-xu-ly"></a>
## 5. EDA và tiền xử lý

1. **Kiểm tra trước khi fit.** Loader kiểm tra tên/thứ tự cột, kiểu dữ liệu, ID duy nhất, nhãn hợp lệ và giá trị số hữu hạn. Notebook dùng histogram, boxplot, IQR, Pearson/Spearman, tỷ lệ fraud theo nhóm và KS giữa train/test. Đồ thị phân phối có thể lấy mẫu tối đa 50.000 hàng. Các bảng thống kê dùng toàn bộ dữ liệu. Nhóm giữ outlier vì giao dịch hiếm có thể chứa tín hiệu gian lận.
2. **Tín hiệu quan sát được.** So với mức chung 1,67%, fraud rate là 7,30% ở Gift Cards, 6,44% ở No Authentication, 16,50% khi `ip_country_mismatch=True` và 12,99% khi địa chỉ thanh toán/giao hàng bất nhất. Đây là các tỷ lệ đơn biến trên train. Phân phối train/test khá gần theo EDA. Cần xác minh thời điểm sinh `merchant_risk_score` và `is_ai_generated_scam_attempt` nếu dùng thực tế.
3. **Biến đổi sau khi chia.** Điền median cho biến số, mode cho categorical và boolean, đưa boolean về 0/1. Logistic Regression và MLP chuẩn hóa số bằng `StandardScaler`, one-hot chuỗi và bỏ qua category mới. MLP dùng ma trận dense `float32`. Nhánh cây giữ thang đo gốc, dùng `OrdinalEncoder` và gán −1 cho category mới. **Có mâu thuẫn nguồn:** tài liệu triển khai mô tả cây/CatBoost dùng one-hot, trong khi `make_tree_preprocessor()` và báo cáo LaTeX ghi ordinal. Khi giải thích một run, đối chiếu transformer và config đã lưu của run đó. [Mã ML](src/models/ml.py) · [Preprocessor chung](src/data/preprocessing.py) · [Tài liệu triển khai](docs/03_MODEL_IMPLEMENTATION.md) · [Báo cáo](reports/main.tex)
4. **Feature engineering ML.** Config hiện tại bật `MLFeatureEngineer`. Ví dụ có tổng số cờ rủi ro, tỷ lệ số tiền/số dư, z-score số tiền theo nhóm merchant, tốc độ di chuyển suy ra, sin/cos giờ, log1p, tương tác CVV × rủi ro, tần suất category và cặp channel/device. Mã hóa nhãn cho 5 cột chuỗi dùng trung bình làm mượt về prior (hệ số 20), OOF 5 fold cho hàng train và mapping học từ train khi transform. Các vòng Optimal bổ sung khóa chữ số riêng với hệ số 30. Feature list và trạng thái weighting theo từng run nằm ở manifest. [Transformer](src/models/ml_features.py) · [Manifest ML](experiments/ml/run_manifests/)
5. **Bất cân bằng.** Các run dùng class weight, `scale_pos_weight` hoặc so sánh loss có/không có `pos_weight` tùy mô hình. Không thấy bước SMOTE hay lấy mẫu lại trong pipeline cơ sở. Protocol giữ nguyên phân bố validation/test. Imputer, scaler, các thống kê và target encoding đều phải học trong phần train tương ứng.

<a id="mo-hinh"></a>
## 6. Lịch sử lựa chọn mô hình

### Phase 1 · Mốc cơ sở và ensemble

| Mô hình | Vai trò và cấu hình tham chiếu |
|---|---|
| Logistic Regression | Mốc tuyến tính sau encoding, `C=1`, `lbfgs`, tối đa 1.000 vòng, `class_weight=balanced`. |
| Random Forest | Mốc phi tuyến bằng bagging, 100 cây, depth 12, lá tối thiểu 5 mẫu, `balanced_subsample`. |
| XGBoost, LightGBM, CatBoost | So ba cách boosting trên bảng. YAML cơ sở đặt tối đa 1.000 cây/vòng, learning rate 0,03 và early stopping 50. XGBoost depth 6, lấy mẫu hàng/cột 0,8. LightGBM 63 lá. CatBoost depth 6, đầu vào đã được encode. Có run với weighting và feature set khác nhau. |
| FraudMLP | Dense → 128 → 64 → 1 logit, ReLU và dropout 0,20. Adam, BCEWithLogitsLoss, batch 4.096, LR 0,001, tối đa 12 epoch, patience 3 theo validation ROC-AUC. Sigmoid khi suy luận. V1 tạm bỏ hai cột rủi ro nêu ở §5 (52 chiều sau biến đổi), v2 dùng đủ 24 cột (54 chiều). Thử lần lượt LR 0,0005, dropout 0,30 và loss có `pos_weight`. |

YAML là cấu hình chạy hiện tại. Để trích kết quả lịch sử, dùng `run_id`, config/metric và log tương ứng. Trong 5 MLP, LR 0,0005 đạt ROC-AUC holdout cao nhất ở epoch 11 và được dùng cho submission MLP. Với XGBoost và LightGBM còn có lượt huấn luyện lại với feature mở rộng. [Config ML](configs/ml.yaml) · [Config MLP v2](configs/dl_v2.yaml) · [Kiến trúc MLP](src/models/mlp.py) · [Manifest submission MLP](experiments/comparison/dl_tuned_v2_trial_submission_manifest.json)

Thứ tự bốn stream là XGBoost, CatBoost, LightGBM, MLP. Probability ensemble dùng trọng số 0,40/0,30/0,25/0,05. Sau khi mở rộng feature, tìm trọng số theo lưới bước 0,05 (969 tổ hợp mỗi lượt), chọn rank ensemble 0,30/0,30/0,35/0,05. Thử nghiệm CV tiếp theo fit 4 model × 5 outer fold chung và so probability average, rank average, logistic stack. Rank average thắng nhóm CV theo ROC-AUC holdout, vẫn thấp hơn optimized rank trước đó. [Lựa chọn ensemble](experiments/comparison/ensemble_selection.json) · [CV manifest](experiments/comparison/final_cv_ensemble_seed42/manifest.json)

### Phase 2 · Lịch sử 27 vòng tối ưu V1–V7

Nhóm đã dùng kết quả baseline và CV của Phase 1 làm mốc cho V1–V5. Hai vòng cuối xuất V6 rồi V7 bằng cách refit từng thành phần của kiến trúc đã chọn ở V4. V5 là một nhánh thử stacking có submission riêng. Bảng ghi quyết định tại thời điểm kết thúc mỗi phiên bản.

| Phiên bản | Giả thuyết, kết quả lựa chọn |
|---|---|
| V1, vòng 1–6 | Thử cây nông, khóa cent/chữ số từ số tiền, velocity và risk score. Digit target encoding dùng `(số fraud + 30 × prior)/(số mẫu + 30)` trong inner fold. Giữ blend hai nhánh XGBoost digit và prior ML/DL ở vòng 6. |
| V2, vòng 7–9 | Kiểm tra sức dự đoán đơn biến, thêm khóa numeric và khóa ghép. Xác nhận blend xác suất 40% numeric depth 3 + 40% combined depth 2 + 20% kết quả vòng 6. |
| V3, vòng 10–13 | Phân tích fraud bị xếp thấp dẫn tới precision digit encoding, gồm khóa chữ số ghép với `auth_method`. Giữ 80% rank V2 + 20% rank nhánh precision sau xác nhận 5 fold. Gain holdout nhỏ. |
| V4, vòng 14–17 | Thử EBM, Logistic và MLP với precision encoding. Giữ 80% rank V2 + 20% rank EBM. EBM dùng 8 tương tác, 128 bins, 32 interaction bins, LR 0,03, tối đa 3.000 vòng, early stopping 75. EBM đơn lẻ có holdout AP 0.513976, cao hơn blend V4. |
| V5, vòng 18–25 | RealMLP yếu ở fold sàng lọc. xRFM dừng vì giới hạn tài nguyên trước khi có prediction hợp lệ. LightGBM `linear_tree` có tín hiệu ở 3 fold nhưng blend xác nhận 5 fold thấp hơn V4 trên holdout. Xuất stack đã lưu ở vòng 19: Logistic `C=0.1` học trên logit chuẩn hóa của V2, EBM V4, Logistic V4 và MLP V4, cross-fit ở tầng meta. |
| V6, vòng 26 | Refit bốn nhánh XGBoost bằng 5 fold trên toàn bộ 699.960 hàng có nhãn, mỗi model fold fit 559.968 hàng. EBM mới gặp ngưỡng RAM hệ thống 85% ngay fold đầu, nên dùng prediction EBM V4. Giữ prior ML/DL. |
| V7, vòng 27 | Loại thử nghiệm leave-one-out target encoding (holdout ROC-AUC 0.780965) và các biến thể EBM capacity chỉ screen một fold. Giữ config EBM V4, giảm dữ liệu giữ trong RAM, dùng một worker và hoàn tất 5 fold EBM full-data. Dùng lại 20 prediction XGBoost V6 và prior ML/DL. |

Các vòng screen 3 fold và confirm 5 fold có cách chia khác nhau. Khi so các thay đổi nhỏ, dùng cùng outer fold và cùng giao dịch. Cross-fit tầng meta V5 vẫn có thể phụ thuộc gián tiếp vào nhãn qua việc tạo base OOF và chọn cấu hình nhiều vòng. Chưa có nested CV đánh giá độc lập toàn bộ quá trình chọn mô hình. [Phân tích các vòng](docs/05_MODEL_OPTIMIZATION.md) · [Ledger 27 vòng](experiments/comparison/final_results.csv)

**Cách dựng score cuối.** Trên test, lấy trung bình 5 prediction fold cho từng nhánh XGBoost. Đặt `P = 0.30 XGB_prior + 0.30 Cat_prior + 0.35 LGBM_prior + 0.05 MLP_prior`, `R6 = 0.50 digit6 + 0.30 digit3 + 0.20 P` (R6 là vòng 6 của V1), rồi `B = 0.40 numeric_extended + 0.40 combined + 0.20 R6`. Score cuối là `0.80 rank(B) + 0.20 rank(EBM)`, với rank dùng thứ hạng trung bình khi hòa, chia cho số hàng test. V6 lấy EBM V4, V7 lấy trung bình 5 fold EBM mới. Prior vẫn đóng băng ở cả hai. Công thức cho biết chính xác cần thay artifact nào khi phân tích chênh lệch giữa hai CSV. [Mã tổng hợp](scripts/rebuild_final_submissions.py) · [Config V7](experiments/deep_optimization/optimal_v7/config.yaml)

<a id="ket-qua"></a>
## 7. Thực nghiệm và kết quả

**ROC-AUC** đo khả năng xếp một fraud cao hơn một giao dịch hợp lệ. **AP** là `average_precision_score`, được gọi là PR-AUC trong repo, hữu ích khi lớp dương hiếm. **Precision** là tỷ lệ fraud trong các cảnh báo, **recall** là tỷ lệ fraud được phát hiện, **F1** là trung bình điều hòa của hai đại lượng. Ba chỉ số sau và confusion matrix dùng ngưỡng 0,50 trừ khi có ghi khác. Accuracy dễ cao chỉ vì lớp âm chiếm đa số. [Mã metric](src/evaluation/metrics.py) · [Đánh giá mô hình](docs/04_MODEL_EVALUATION.md)

### Holdout cố định · 7 run ML ngày 30/11 và 5 run MLP

| Phương án | ROC-AUC | AP | Phương án | ROC-AUC | AP |
|---|---:|---:|---|---:|---:|
| Logistic Regression | 0.939222 | 0.473676 | MLP v1 | 0.922535 | 0.425522 |
| Random Forest | 0.924625 | 0.357432 | MLP v2 | 0.940256 | 0.478447 |
| XGBoost cơ sở | 0.942850 | 0.488621 | MLP v2 dropout 0,30 | 0.940269 | 0.478175 |
| LightGBM cơ sở | 0.942481 | 0.487108 | MLP v2 LR 0,0005 | 0.940281 | 0.479217 |
| CatBoost | 0.942661 | 0.492784 | MLP v2 pos_weight | 0.939942 | 0.476999 |
| XGBoost mở rộng | 0.943388 | 0.492438 | | | |
| LightGBM mở rộng | 0.943060 | 0.488550 | | | |

XGBoost mở rộng có ROC-AUC cao nhất trong bảng. Ở ngưỡng 0,50, model phát hiện 712/2.338 fraud, bỏ sót 1.626 và tạo 252 cảnh báo sai. Ba feature đứng đầu theo gain là `cvv_retry_count`, `risk_flags_count` và `ip_country_mismatch`. LightGBM mở rộng có chênh AP train–validation 0.226246, gợi ý fit train mạnh. Với MLP, pos_weight tăng recall lên 0.855004 nhưng tạo 17.173 FP tại cùng ngưỡng. Những kết quả này giải thích vì sao cần báo cáo cả xếp hạng lẫn hành vi theo ngưỡng. [Gap, run ID và confusion matrix ML](experiments/evaluation/model_analysis/ml_train_validation_gap.csv) · [Metric MLP](experiments/evaluation/model_analysis/dl_validation_threshold_metrics.csv) · [Learning curves, importance và phân tích lỗi](experiments/evaluation/model_analysis/)

### Kết quả nội bộ của các ensemble đã chọn

| Phương án | OOF ROC-AUC | OOF AP | Holdout ROC-AUC | Holdout AP |
|---|---:|---:|---:|---:|
| Probability ML/DL | — | — | 0.943525 | 0.494312 |
| Optimized Rank | — | — | 0.944010 | 0.496160 |
| CV Rank | 0.946629 | 0.508026 | 0.943855 | 0.496070 |
| V1 vòng 6 | 0.948943 | 0.522384 | 0.945997 | 0.508393 |
| V2 | 0.949599 | 0.525124 | 0.946724 | 0.509922 |
| V3 | 0.949737 | 0.525692 | 0.946788 | 0.510320 |
| V4 | 0.949976 | 0.526992 | 0.946940 | 0.511701 |
| V5 stack xuất từ vòng 19 | 0.950294 | 0.528467 | 0.947018 | 0.513555 |
| CSV cuối V6 / V7 | — | — | — | — |

V5 có ROC-AUC holdout cao nhất trong các ensemble trong bảng. So với V4, delta ROC-AUC holdout khoảng +0.000079, khoảng bootstrap ghép cặp phân tầng 95% [−0.000134, 0.000369] chứa 0. Không đủ bằng chứng khẳng định mức tăng này ổn định. Ô trống ở hai dòng đầu là thiếu OOF tương ứng, còn V6/V7 đã dùng holdout cũ để học. Riêng AP Optimized Rank có sai khác nhỏ giữa hai nguồn: manifest của lần xuất ghi 0.4961603336 (giá trị làm tròn trong bảng), manifest CV ghi baseline cũ 0.4961579350. Chưa có kết luận về nguyên nhân. [Manifest Optimized Rank](experiments/comparison/optimized_submission_manifest.json) · [Manifest CV](experiments/comparison/final_cv_ensemble_seed42/manifest.json) · [Bootstrap V5](experiments/deep_optimization/optimal_v5/round19_significance.json)

### Test ẩn Kaggle · 12 submission được ghi nhận

Với mỗi CSV nộp, Kaggle tính ROC-AUC trên hai phần khác nhau của tập test ẩn. **Public** là điểm nhóm có thể theo dõi trong cuộc thi. **Private** được công bố khi chốt kết quả trên phần dữ liệu giữ kín còn lại. Nhóm chỉ có các score tổng hợp và ảnh minh chứng. Việc quan sát Public qua nhiều lần thử giới hạn giá trị của điểm này khi đánh giá khả năng tổng quát hóa. Phép đo nội bộ của nhóm dùng OOF và holdout ở hai bảng trên. [Nguồn điểm và phạm vi đánh giá](docs/06_KAGGLE_RESULTS.md)

| Submission | Public ROC-AUC | Private ROC-AUC |
|---|---:|---:|
| MLP | 0.94320 | 0.93858 |
| XGBoost | 0.94603 | 0.94246 |
| ML/DL Ensemble | 0.94678 | 0.94290 |
| Optimized Rank Ensemble | 0.94658 | 0.94245 |
| CV Ensemble | 0.94638 | 0.94242 |
| Optimal V1 (vòng 6) | 0.94951 | 0.94619 |
| Optimal V2 | 0.94970 | 0.94702 |
| Optimal V3 | 0.94957 | 0.94710 |
| Optimal V4 | 0.94978 | 0.94718 |
| Optimal V5 | 0.94976 | 0.94723 |
| **Optimal V6** | 0.95017 | **0.94746** |
| **Optimal V7** | **0.95024** | 0.94738 |

Thay EBM giữa V6 và V7 cho delta +0.00007 Public và −0.00008 Private. Nhãn test ẩn nên chưa thể quy nguyên nhân cho một nhóm giao dịch hoặc suy ra ý nghĩa thống kê. Tối ưu nhiều lần trên holdout và quan sát Public trong quá trình nghiên cứu cũng hạn chế kết luận tổng quát hóa. CSV tổng hợp để trống tên file của 5 submission nền. Tài liệu Kaggle đối chiếu đủ tên file và trạng thái Complete qua ảnh, chưa có URL hoặc thời điểm nộp chính xác từng lần. [CSV điểm](experiments/evaluation/model_analysis/kaggle_submissions.csv) · [Bảng đối chiếu và 12 ảnh gốc](docs/06_KAGGLE_RESULTS.md)

<a id="cach-chay"></a>
## 8. Tham chiếu cài đặt và tái tạo

Để chuẩn bị vấn đáp, dùng bảng ở mục 7 và các manifest đã dẫn. Nếu cần dựng lại đúng hai CSV cuối, dùng bundle ở mục 8.2. Mục 8.1 ghi cách tái hiện pipeline trong workspace riêng khi có yêu cầu, vì trainer và script đánh giá có ghi artifact theo `run_id`. Workspace khảo sát có checkpoint và bundle. Ba CSV Kaggle chỉ cần cung cấp khi chạy lại các bước đọc dữ liệu gốc.

### 8.1. EDA, train và predict

README và tài liệu tái lập ghi đã kiểm chứng trên Windows với Python 3.12.7. Manifest của run CV ghi NumPy 2.4.5, pandas 3.0.3 và PyTorch 2.12.0+cpu cho chính run đó. `requirements.txt` khai báo khoảng phiên bản, không khóa chính xác mọi dependency. Các lệnh sau dành cho lần chạy khác, từ thư mục gốc:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Tham gia cuộc thi và chấp nhận điều khoản trên Kaggle. Tải thủ công rồi đặt ba CSV vào `datasets/raw/`, hoặc cấu hình Kaggle CLI ngoài repository và dùng:

```powershell
python -m pip install kaggle
kaggle competitions download -c playground-series-s6e11 -p datasets/raw
python -m zipfile -e datasets/raw/playground-series-s6e11.zip datasets/raw
```

Mở `notebooks/01_eda.ipynb` bằng JupyterLab, chọn kernel của môi trường vừa cài. Lệnh chạy từng thành phần:

```powershell
python -m jupyter lab
python -m pytest -q
python -m src.training.train_ml --model all --config configs/ml.yaml
python -m src.training.train_dl --config configs/dl_v2_lr0005.yaml
python -m src.prediction.predict_ml --config configs/ml.yaml --output outputs/submissions/ml_review.csv
python -m src.prediction.predict_dl --config experiments/dl/dl_mlp_seed42_tune_lr0005_v2/config.yaml --checkpoint outputs/models/dl_mlp_seed42_tune_lr0005_v2.pt --preprocessor experiments/dl/dl_mlp_seed42_tune_lr0005_v2/preprocessor.joblib --output outputs/submissions/dl_review.csv
```

ML ở chế độ `--config` chọn run theo ROC-AUC rồi AP trong `experiments/ml/results.csv`, cần đúng model đã lưu, train, test và split ID. Ngoài đường dẫn `--output`, chế độ này còn ghi lại prediction validation và test theo `run_id`. Log gọi các giá trị validation này là “OOF”, nhưng code dự đoán trên holdout 20% cố định. DL cần test, sample, config/checkpoint/preprocessor của cùng run. Muốn chạy baseline MLP v2 dùng `configs/dl_v2.yaml`. Các lệnh này tạo run hoặc prediction của mô hình thành phần. Muốn nghiên cứu ensemble dùng `src/prediction/ensemble.py` cho rank averaging và `src/training/final_cv_ensemble.py` cho refit CV. Để xuất lại phân tích từ model/prediction/log có sẵn, entry point là `python -m scripts.export_model_evaluation`. V1–V7 có phụ thuộc vào prediction vòng trước, phải tra config/manifest từng vòng khi cần huấn luyện một nhánh cụ thể. [Hướng dẫn chung](README.md) · [Suy luận ML](src/prediction/predict_ml.py) · [Suy luận DL](src/prediction/predict_dl.py)

### 8.2. Dựng lại CSV V6/V7 từ saved predictions

ZIP cục bộ chứa 59 file, gồm 52 artifact riêng biệt, hai final manifest, script, dependency, hướng dẫn, manifest hợp nhất và `sample_submission.csv`. Đã kiểm tra danh mục ZIP và hash của ZIP khớp tài liệu. Trong workspace cũng có đủ 52 đường dẫn artifact của manifest. Bản clone Git thông thường cần nhận bundle riêng. README/docs ghi quyền phát hành công khai bundle, prediction và submission chưa được xác minh.

Từ gốc repository, trong môi trường có NumPy, pandas và SciPy, giải nén vào **thư mục mới** rồi chạy script từ bản đã giải nén:

```powershell
Expand-Archive -LiteralPath outputs/reproducibility/v6_v7_artifact_bundle.zip -DestinationPath ..\fraud-rebuild
Push-Location ..\fraud-rebuild
python -m scripts.rebuild_final_submissions --version v6 --output-dir rebuilt
python -m scripts.rebuild_final_submissions --version v7 --output-dir rebuilt
Pop-Location
```

Script đối chiếu artifact và thứ tự ID với sample, tính score, kiểm tra SHA-256 trước khi ghi, từ chối CSV đích đã tồn tại. Tài liệu tái lập nói lần kiểm tra độc lập được cung cấp sample từ bên ngoài, đồng thời ghi ZIP gốc vẫn chứa sample. Danh mục ZIP hiện có xác nhận có file này. Nếu tự tải lại sample, dùng đúng bản và giữ nguyên cây thư mục.

| CSV | SHA-256 kỳ vọng và đã đối chiếu với CSV có sẵn trong cả `outputs/submissions/` và `reproduced/` |
|---|---|
| `final_submission_optimal_v6.csv` | `23155ee2807e0bbb93ef1543e6d7a55c544712cce1450400895fd8dca0fccdb2` |
| `final_submission_optimal_v7.csv` | `2213137e2765ed9cc11b18125e2c41cdadaf4fcf7e240db86f57161f19f1f79e` |

Hash trùng xác nhận các CSV đã lưu khớp bản bàn giao. Tái lập toàn bộ training từ đầu vẫn chưa được chứng minh. [Manifest hợp nhất](experiments/reproducibility/reproducibility_manifest.json) · [Điều kiện và giới hạn tái tạo](docs/07_REPRODUCIBILITY.md)

<a id="tien-do"></a>
## 9. Kết quả bàn giao, phân công và thông tin học phần

### Phần đã hoàn thành

| Hạng mục | Bằng chứng và trạng thái |
|---|---|
| Data & EDA | Roadmap giao Người 1 phụ trách audit, notebook, split và preprocessing. Commit `3972add` ghi phần Data & EDA. Có notebook với output của 10 code cell, protocol, ID và tests. |
| ML | Người 2 phụ trách baseline, cây/boosting, tuning và phân tích ML. Commit `de67b67` triển khai pipeline ML. Có bảng results, manifest từng run và bảng lỗi/gap/importance. |
| DL & Integration | Người 3 phụ trách MLP, learning curves, tích hợp và xuất submission. Commit `6c35844` triển khai MLP. Có 5 run DL, bảng so sánh, ensemble và CSV. |
| Phối hợp và bàn giao | Roadmap giao cả nhóm chốt validation, kiểm tra chéo, viết báo cáo, rà demo và nộp. Báo cáo ghi 3 thành viên. Lịch sử commit ghi tác giả tương ứng ba phần trên lần lượt là `thaiduong2006`, `HuyHoangg1409`, `BuiHUy`. Đây là dấu vết đóng góp, không đo khối lượng hoặc xác nhận nghiệm thu từng cá nhân. |
| Báo cáo và minh chứng | Có PDF và nguồn LaTeX, 8 hình ở `reports/figures/`, bản Markdown trong `reports/demo/` và 12 ảnh Kaggle. Roadmap lịch sử ghi nhận bản nháp slide Markdown. |
| Kiểm thử và tái lập | Tài liệu tái lập ghi môi trường sạch cài được dependency, `pip check` thành công, 23 tests và 3 subtests passed, 10/10 code cell chạy với backend không tương tác. Đây là kết quả lần kiểm chứng được ghi trong [tài liệu tái lập](docs/07_REPRODUCIBILITY.md). |

**Những khác biệt theo thời điểm.** README nói dữ liệu gốc còn có sẵn cục bộ, nhưng ở checkout khảo sát cả `datasets/raw/` và `datasets/processed/` chỉ có placeholder. Roadmap cũ và summary CV từng ghi thiếu điểm hoặc minh chứng. Bản hiện tại đã lưu đủ 12 cặp điểm và ảnh. `experiments/comparison/summary.md` dùng prediction ở giai đoạn sớm, vì vậy phải chọn đúng run và thời điểm khi đối chiếu với bảng cuối. Lỗi RAM ở V6 đã được xử lý cho nhánh EBM V7. [Snapshot so sánh cũ](experiments/comparison/summary.md) · [Trạng thái dừng V6](experiments/deep_optimization/optimal_v6/pause_state.json) · [Log V7](experiments/deep_optimization/optimal_v7/research_and_log.md)

### Thông tin học phần chưa xác minh

Repository xác nhận báo cáo và các lần nộp **cho Kaggle**. Rubric chính thức, hạn nộp của giảng viên, biên nhận nộp bài cho lớp, lịch vấn đáp, kết quả chấm và nghiệm thu chưa có nguồn xác nhận. Mốc 30/11 là mốc trong kế hoạch nội bộ (§2). Chưa thấy bộ slide cuối hay ứng dụng demo riêng trong cây hiện tại, và cũng chưa xác định lớp có yêu cầu hai sản phẩm đó hay không.

<a id="tiep-theo"></a>
## 10. Chuẩn bị vấn đáp và vai trò của LLM

**Nhiệm vụ hiện tại của LLM là giúp người trình bày tự giải thích được các quyết định của nhóm và bảo vệ kết luận bằng bằng chứng.** Có thể luyện từng chủ đề bằng một câu trả lời ngắn, sau đó đặt câu hỏi sâu hơn và yêu cầu chỉ ra số liệu hoặc mã nguồn làm căn cứ.

| Mức độ | Câu hỏi vấn đáp | Điểm tựa cho câu trả lời |
|---|---|---|
| Cơ bản | Với 1,67% giao dịch gian lận, accuracy có thể gây hiểu nhầm thế nào? ROC-AUC, AP và recall@0,50 trả lời ba câu hỏi gì? | Dùng phân bố nhãn ở §4 và kết quả XGBoost mở rộng ở §7. Tại ngưỡng 0,50, model chỉ phát hiện 712 trong 2.338 fraud dù ROC-AUC đạt 0.943388. |
| Cơ bản | Đi từ một hàng CSV đến score cuối như thế nào? Vì sao giữ ID bên ngoài feature, giữ outlier và dùng cùng holdout cho ML/DL? | Theo luồng ở §3–5. Nêu lý do chọn split theo giao dịch và điều mà split này đo được khi thiếu timestamp hoặc ID khách hàng. |
| Trung cấp | Vì sao chuẩn hóa cho Logistic/MLP, dùng ordinal cho cây và tách inner fold khi target encode? | Theo dấu một hàng train và một hàng validation để giải thích nhãn nào được dùng lập mapping. Đối chiếu điểm khác nhau giữa tài liệu mô tả và transformer thực tế ở §5. |
| Trung cấp | Baseline tuyến tính, boosting, MLP và EBM có ưu nhược điểm gì trong bài này? Nhóm có căn cứ gì cho lựa chọn learning rate, độ sâu cây và trọng số ensemble? | Dùng YAML để xác nhận giá trị đã chạy, log để phân biệt lựa chọn mặc định với lựa chọn có so sánh. Đối chiếu 5 run MLP, chênh lệch train–validation và kết quả blend ở §6–7. Chỉ khẳng định mức tối ưu trong phạm vi đã thử. |
| Chuyên sâu | Vì sao V5 có holdout ROC-AUC cao hơn V4 mà nhóm vẫn dùng kiến trúc V4 cho refit? | Dẫn delta và khoảng bootstrap chứa 0 ở §7. Giải thích giới hạn của cross-fit tầng meta sau nhiều vòng chọn mô hình, và vì sao nested CV sẽ trả lời một câu hỏi đánh giá khác. |
| Chuyên sâu | V6 và V7 dùng lại những prediction nào? Nếu bị hỏi “mô hình nào tốt nhất”, trả lời theo tiêu chí nào? | Dựng lại công thức ở §6, chỉ ra phần EBM thay đổi. Dẫn đúng Public/Private ở §7, giải thích vì sao holdout cũ mất tính độc lập và vì sao rank score chưa cho biết xác suất gian lận đã hiệu chuẩn. |

Khi kiểm tra một câu trong báo cáo, LLM cần xác định phiên bản, tập đánh giá, metric, ngưỡng nếu có và file nguồn. Chẳng hạn, nhận định “V7 tốt nhất” chỉ được bảng điểm ủng hộ khi giới hạn vào Public ROC-AUC của 12 submission. Các vấn đề như drift theo thời gian, ablation nhóm digit, calibration và ngưỡng theo chi phí là chất liệu để thảo luận giới hạn áp dụng. Chỉ đề xuất thay đổi code hoặc thực nghiệm khi người dùng yêu cầu hoặc khi đối chiếu phát hiện vấn đề cụ thể cần khắc phục.

<a id="tra-cuu"></a>
## 11. Tra cứu nguồn và quy ước

| Câu hỏi cần tra cứu | Nguồn đọc trước |
|---|---|
| Kiểm tra lập luận trong báo cáo | [Báo cáo PDF](reports/main.pdf), [LaTeX](reports/main.tex), [bản giải thích Markdown](reports/demo/REPORT.md) |
| Kiểm tra feature, split, leakage | [Schema](src/data/loading.py), [split](src/data/splitting.py), [feature engineering](src/models/ml_features.py), [protocol](docs/02_VALIDATION_PROTOCOL.md) |
| Truy ngược điểm của model cơ sở | [ML results](experiments/ml/results.csv), [manifest ML](experiments/ml/run_manifests/), [config, metric, train log và validation probabilities của MLP](experiments/dl/), [CSV và hình đánh giá](experiments/evaluation/model_analysis/) |
| Tìm một thử nghiệm, cả khi bị loại | [Ledger](experiments/comparison/final_results.csv) → cột `evaluation_scope`, `notes`, `evidence_path` → [config, metric, research log và manifest theo phiên bản](experiments/deep_optimization/). V1 đã nộp dùng [manifest vòng 6](experiments/deep_optimization/optimal_v1/round6_final_manifest.json). |
| Phân biệt phiên bản cuối và dựng lại | [Manifest V6](experiments/deep_optimization/optimal_v6/final_manifest.json), [manifest V7](experiments/deep_optimization/optimal_v7/final_manifest.json), [manifest bundle](experiments/reproducibility/reproducibility_manifest.json), [script dựng lại](scripts/rebuild_final_submissions.py) |
| Xác minh điểm Kaggle, lập hình cho báo cáo | [Bảng kèm từng ảnh gốc](docs/06_KAGGLE_RESULTS.md), [bảng điểm dạng CSV](experiments/evaluation/model_analysis/kaggle_submissions.csv), [hình dùng trong PDF](reports/figures/) |
| Giải thích cách kiểm chứng pipeline | [Tests](tests/) bao phủ schema, ID/split, xử lý category mới, OOF target encoding, pipeline/serialization và thứ tự ID, miền score của submission. |

**Quy ước đọc số liệu.** `run_id` nhận diện lần chạy, `split_id` nhận diện tập hàng đánh giá. “Screen” là sàng lọc, “confirm” là xác nhận ứng viên trên giao thức ghi trong ledger. “Prior ML/DL” là dự đoán bốn mô hình đã lưu từ CV. “Full-data 5-fold” cho biết mọi hàng có nhãn tham gia chu trình refit và dự đoán test được lấy trung bình qua fold. “Precision encoding” là tên nhóm đặc trưng chữ số ở V3, còn “precision” trong bảng metric là độ chính xác của cảnh báo. Dấu “—” biểu thị thiếu phép đo phù hợp. Các đường dẫn trong tài liệu tính từ gốc repository.
