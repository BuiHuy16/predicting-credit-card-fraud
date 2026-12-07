# ROADMAP — PREDICTING CREDIT CARD FRAUD

> **Bài tập lớn môn Học máy | Kaggle Playground Series S6E11 | Kế hoạch rút gọn 2 tuần**  
> **Phiên bản:** 2.0 — 19/11/2026  
> **Hạn hoàn thành và nộp:** **30/11/2026**  
> **Thời gian thực hiện còn lại:** **19/11–30/11/2026 (12 ngày lịch)**  
> **Nhóm:** 3 thành viên  
> **Phạm vi:** Machine Learning (ML) + Deep Learning (DL), **không sử dụng LLM trong giải pháp**

**Quy ước:** Trong tài liệu này, ngày **30/11** là hạn chốt toàn bộ sản phẩm của nhóm. Không lập kế hoạch triển khai, báo cáo hay nghiệm thu sau ngày này. Đây là lịch nén từ mục tiêu “2 tuần”, do thời điểm bắt đầu thực tế là 19/11. Nên hoàn thành submission Kaggle sớm hơn hạn ít nhất 1 ngày.

## Trạng thái sau cuộc thi — FIN-02/FIN-02B/FIN-03/FIN-04 (06/12/2026)

### FIN-04 — verification và reproducibility

- [x] Gộp dependency V6/V7 thành 52 artifact duy nhất; kiểm tra tồn tại, dung lượng và SHA-256 từng file. Manifest, bundle và cách khôi phục: [`docs/07_REPRODUCIBILITY.md`](docs/07_REPRODUCIBILITY.md).
- [x] Tạo ZIP bàn giao riêng bị Git ignore; giải nén và dựng lại V6/V7 trong workspace độc lập, hai SHA-256 CSV khớp final manifest gốc.
- [x] Rà requirements/môi trường, chạy lại 10 code cell EDA bằng dependency cài tạm, và chạy toàn bộ test suite một lần (23 passed, 3 subtests passed).
- [ ] Tái lập toàn bộ training từ đầu, cài môi trường sạch đầy đủ và kiểm tra JupyterLab tương tác: ngoài phạm vi kiểm chứng này; không suy ra từ việc dựng lại submission bằng saved predictions.

### FIN-03 — source cleanup và tái tạo V6/V7

- [x] Bản đồ source EDA, ML, DL, Integration và Optimization; phân biệt pipeline chính với script thực nghiệm; xác định dependency chain V6/V7 tại [`docs/06_SOURCE_STRUCTURE.md`](docs/06_SOURCE_STRUCTURE.md).
- [x] Bỏ import không dùng ở các module được xác minh; giữ nguyên script vòng thực nghiệm, notebook EDA, models, kết quả 27 vòng và đánh giá FIN-02B.
- [x] Entry point chỉ đọc artifact: `python -m scripts.rebuild_final_submissions --version v6|v7 --output-dir <thư_mục_mới>`. Hai CSV dựng lại khớp SHA-256 manifest V6/V7, không ghi đè bản gốc.
- [x] Test liên quan: 18 passed, 3 subtests passed; 2 cảnh báo deprecation từ LightGBM. Pytest dùng thư mục tạm trong workspace vì thư mục Temp mặc định bị từ chối truy cập.
- [ ] Các import/nhánh có mức sử dụng chưa xác định trong script lịch sử: giữ nguyên, không refactor diện rộng.

### FIN-02B — hoàn thiện nội dung đánh giá trước FIN-03

- [x] ML: Train–Validation Gap ROC-AUC/AP cho 7 run; feature importance theo từng model; error analysis XGBoost feature mở rộng trên shared validation. Phương pháp, bảng và biểu đồ: [`docs/05_MODEL_EVALUATION.md`](docs/05_MODEL_EVALUATION.md).
- [x] DL: precision, recall, F1, confusion matrix tại threshold 0,50 cho 5 MLP run; learning curves từ training logs. Cùng tài liệu và artifact xuất ở [`experiments/evaluation/model_analysis/`](experiments/evaluation/model_analysis/).
- [x] Integration: ghi 12 cặp điểm Public/Private đã được cung cấp trong [`docs/04_KAGGLE_SUBMISSION.md`](docs/04_KAGGLE_SUBMISSION.md); xuất CSV/biểu đồ phục vụ báo cáo, slide và vấn đáp.
- [x] Tái tạo và kiểm tra từ model/prediction/log đã có; split nội bộ là `stratified-holdout-v1-seed42-val20-34abc885ee94`, metric theo nhãn dùng xác suất ≥ 0,50. Không retrain, tuning hay thay artifact/submission V6/V7.
- [ ] Minh chứng gốc từng submission: ảnh, URL, thời điểm nộp và accepted status chưa có trong repo; tên file của 5 submission nền chưa đối chiếu. Không điền giả các trường này.
- [x] FIN-03 source cleanup được thực hiện sau FIN-02B; báo cáo và slide chưa thực hiện trong FIN-03.

Các bảng trạng thái ngày 30/11 bên dưới là **snapshot lịch sử** và chưa phản ánh các vòng tối ưu 1–27 hay kết quả Kaggle công bố sau đó. Tổng hợp cuối cùng: [`docs/FINAL_EXPERIMENT_SUMMARY.md`](docs/FINAL_EXPERIMENT_SUMMARY.md); ledger 27 vòng và 5 submission nền: [`experiments/comparison/final_results.csv`](experiments/comparison/final_results.csv).

- `feature/finalization` hiện trùng commit `feature/optimal_v3` (`6859a6d`), bao gồm source, configs, metrics, manifests và research logs cho Optimal V1–V7. V7 là bản round 27, dùng XGBoost full-data của V6, EBM full-data của V7 và prior ML/DL đã đóng băng.
- Submission V7 `outputs/submissions/final_submission_optimal_v7.csv` hiện diện tại workspace, khớp checksum manifest; file này và 31 artifact đầu vào bị Git ignore. Cần bàn giao riêng 31 artifact theo đường dẫn, dung lượng và SHA-256 trong báo cáo cuối.
- Điểm Public/Private ROC-AUC của **12 submission** do người dùng cung cấp sau khi đối chiếu ảnh chụp Kaggle Submissions, được ghi trong báo cáo cuối; ảnh chưa lưu trong repo. **V7 có Public cao nhất 0.95024 và là pipeline kỹ thuật mới nhất; V6 có Private cao nhất 0.94746.** So với V6, V7 tăng Public 0.00007 nhưng giảm Private 0.00008. Private tăng liên tục từ Optimal V1 (0.94619) đến V6 (0.94746). So với MLP baseline (Public 0.94320, Private 0.93858), V6 tăng 0.00697/0.00888 và V7 tăng 0.00704/0.00880. Không gán điểm OOF/holdout cũ cho refit full-data V6/V7 và không suy diễn thứ hạng hoặc tính hợp lệ của thành tích thi đấu.
- Giữ cả V6 và V7 cùng manifests, configs, source, 31 đầu vào V7 và artifact V6 tương ứng để có thể tái lập hai submission ở task finalization tiếp theo. Không sửa hoặc thay thế submission gốc.
- Hai hash `config.yaml` và `research_and_log.md` V7 trong manifest khớp blob Git LF. Worktree Windows chuyển sang CRLF, nhưng nội dung chuẩn hóa newline trùng byte; không thay đổi pipeline và không cần sửa manifest.

---

## 1. Mục tiêu và sản phẩm cuối cùng

### 1.1. Mục tiêu

Xây dựng và so sánh mô hình ML/DL để **dự đoán xác suất một giao dịch thẻ tín dụng có gian lận** (`is_fraud`) trên dữ liệu Kaggle Playground Series S6E11. Hệ thống dự đoán cho các dòng trong `test.csv` và xuất file CSV đúng định dạng để Kaggle chấm **ROC-AUC**.

### 1.2. Sản phẩm cần có trước 30/11

| Sản phẩm | Vị trí dự kiến | Tiêu chí đạt | Trạng thái 30/11 |
|---|---|---|---|
| Khảo sát dữ liệu và EDA | `docs/01_DATA_AUDIT.md`, `notebooks/01_eda.ipynb` | Có số liệu thật, biểu đồ và nhận xét | Hoàn thành; notebook có 10 code cell đã chạy, không có error output |
| Giao thức validation, tiền xử lý | `docs/02_VALIDATION_PROTOCOL.md`, `src/data/` | Tái lập được; không data leakage | Hoàn thành; split ID/IDs, loader, splitter, preprocessing và tests có |
| Mô hình ML | `src/models/`, `src/training/`, `experiments/ml/` | Baseline + ít nhất 1 ML mạnh hơn được đánh giá | Hoàn thành; 5 model được chạy lại, artifacts/predictions local |
| Mô hình DL | `src/models/`, `src/training/`, `experiments/dl/` | Có MLP/PyTorch và kết quả validation thực | Hoàn thành; 5 run validation có; checkpoint/preprocessor local |
| So sánh ML/DL | `docs/03_MODEL_COMPARISON.md`, `experiments/comparison/` | Dùng chung tập validation và ROC-AUC | Hoàn thành cho INT-02; IDs, labels, split và metric đã kiểm tra |
| File dự đoán | `outputs/submissions/` | Đúng cột, đúng ID, xác suất trong [0,1] | Candidate cuối đã tạo riêng; chưa upload Kaggle |
| Minh chứng nộp Kaggle | `docs/04_KAGGLE_SUBMISSION.md` | Ghi lại thời gian, file/model và điểm nếu được chấm | Chưa làm; không upload theo yêu cầu hiện tại |
| Báo cáo, slide, hướng dẫn chạy | `docs/` và `README.md` | Có thể trình bày, giải thích và chạy lại | Có technical report và Markdown slide draft; rubric/format yêu cầu chưa xác minh |
| Kiểm thử tối thiểu | `tests/` | Kiểm tra schema, split, prediction và submission | Hoàn thành; 22 passed, DL smoke passed |

**Lưu ý:** Đây là mục tiêu nội bộ đề xuất; nếu giảng viên có rubric cụ thể thì ưu tiên rubric.

### 1.3. Tình trạng thực hiện đã xác minh

Các nhãn **ML-03** và **INT-02** được dùng theo yêu cầu triển khai hiện tại; roadmap ban đầu không định nghĩa các ID này.

| Hạng mục | Trạng thái | Bằng chứng/giới hạn |
|---|---|---|
| Data/EDA và validation | Hoàn thành | Initial audit, EDA notebook, validation protocol và shared split có trong repo |
| ML-03: ML run artifacts | Hoàn thành tại workspace | Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost đã được chạy từ `configs/ml.yaml`; mỗi run có model, validation/test prediction và manifest mới |
| DL | Hoàn thành tại workspace | Các DL checkpoint, preprocessors, metrics và validation predictions đã có; không retrain |
| INT-02: đối chiếu/tích hợp | Hoàn thành | 5 ML và 5 DL run khớp ordered validation IDs, labels và `split_id`; đã kiểm tra metric từ predictions |
| Feature engineering tối ưu | Hoàn thành | Thêm frequency/log/interactions và smoothed OOF target encodings; chỉ train XGBoost/LightGBM lại |
| Ensemble và selection | Hoàn thành | Quét rank/probability averaging trên 969 tổ hợp trọng số; rank ensemble với features mới đạt ROC-AUC 0.944010 |
| Final candidate | Hoàn thành | `outputs/submissions/final_submission_optimized.csv`; validation ROC-AUC vượt baseline 0.943525, schema/ID/range đã kiểm tra |
| External dataset | Chưa sử dụng | Dataset Kaggle ghi CC0/public; Kaggle cho phép external data theo điều kiện truy cập, nhưng chưa có quy định môn học để xác minh |
| Kaggle upload/proof | Chưa hoàn thành | Không tự upload theo yêu cầu; không có score/accepted claim |
| Báo cáo/slide | Hoàn thành dạng draft | Có technical report và Markdown slide draft; format theo rubric của giảng viên chưa xác minh |

Model/checkpoint/prediction files dưới `outputs/` bị `.gitignore` loại khỏi Git; manifests, metrics và comparison artifacts là bằng chứng nhẹ được giữ trong workspace.

---

## 2. Phân công công việc

| Người phụ trách | Vai trò công khai | Trách nhiệm chính | Bàn giao tối thiểu |
|---|---|---|---|
| **Người 1** | **Data & EDA** | Data audit, EDA, kiểm tra chất lượng dữ liệu, xác định split/validation và chuẩn bị dữ liệu dùng chung | Báo cáo dữ liệu; notebook EDA; quy ước split và preprocessing |
| **Người 2** | **ML** | Logistic Regression baseline; Random Forest/XGBoost hoặc mô hình cây phù hợp; tuning vừa đủ; phân tích kết quả ML | Script ML chạy được; xác suất validation/test; bảng metric và config |
| **Người 3** | **DL & Integration** | MLP bằng PyTorch; huấn luyện/tuning DL; kết nối pipeline dự đoán, so sánh kết quả và xuất submission | Script DL; learning curves; bảng so sánh; `submission.csv` |
| **Cả nhóm** | **Phối hợp** | Chốt giao thức đánh giá, kiểm tra chéo, viết phần báo cáo tương ứng, rà soát demo và nộp | Bản chạy cuối + báo cáo/slide nhất quán |

Không sử dụng chức danh quản lý trong tài liệu; bảng trên chỉ mô tả trách nhiệm chuyên môn và công việc phối hợp.

### Ranh giới trách nhiệm kỹ thuật

- **Người 1** đảm bảo **cùng tập dòng train/validation**; không phải ép mọi mô hình dùng y hệt các phép biến đổi.
- **Người 2 và Người 3** tự chịu trách nhiệm về việc fit tiền xử lý phù hợp cho mô hình của mình **chỉ trên phần train**; sử dụng thông tin validation/test đúng cách.
- **Người 3** tích hợp đầu ra dự đoán; **Người 1** đối chiếu schema; **Người 2** xác nhận lại việc nạp model ML và suy luận.
- Mỗi người tự ghi kết quả và viết phần báo cáo của mình. **Cả nhóm** chịu trách nhiệm kiểm tra tính nhất quán của bảng so sánh.

---

## 3. Hiện trạng repository và cách tổ chức

### 3.1. Cấu trúc repository hiện tại

```text
predicting-credit-card-fraud/
├── configs/                       # Config ML/DL
│   ├── ml.yaml
│   └── dl*.yaml
├── datasets/
│   ├── raw/                       # Ba CSV gốc, chỉ đọc
│   │   ├── train.csv
│   │   ├── test.csv
│   │   └── sample_submission.csv
│   └── processed/
├── docs/                          # Audit, validation protocol, guides, comparison
├── experiments/
│   ├── ml/                        # Metrics và run manifests
│   ├── dl/                        # Config, metrics, predictions; preprocessors local
│   ├── validation/                # Validation IDs chuẩn
│   └── comparison/                # So sánh và INT-02 selection artifacts
├── notebooks/
│   └── 01_eda.ipynb
├── outputs/
│   ├── models/                    # Model/checkpoint local, ignored
│   ├── predictions/               # Validation predictions ML, ignored
│   └── submissions/               # Test predictions/candidates, ignored
├── src/
│   ├── data/                      # Loading, split, preprocessing
│   ├── models/                    # ML pipelines, feature engineering, MLP
│   ├── training/                  # ML/DL trainers
│   ├── evaluation/                # Metrics
│   └── prediction/                # Inference, ensemble, submission validation
├── tests/                          # Schema, split, preprocessing, ML, prediction
├── .gitignore
├── README.md
├── requirements.txt
└── roadmap.md                     # Tài liệu này, đặt tại thư mục gốc
```

Các package, pipelines và tests trong `src/` đã được triển khai. Một số outputs sinh tự động bị `.gitignore` loại khỏi Git, vì vậy clone mới cần tái tạo hoặc nạp artifacts trước inference. Không di chuyển hoặc chỉnh sửa ba CSV gốc trong `datasets/raw/`.

### 3.2. Thành phần đã triển khai và artifact policy

- **Cấu hình và pipeline:** `configs/ml.yaml`, các DL configs, `src/data/`, `src/models/`, `src/training/`, `src/evaluation/` và `src/prediction/` đã có implementation.
- **Validation/EDA:** `notebooks/01_eda.ipynb`, `docs/01_DATA_AUDIT.md`, `docs/02_VALIDATION_PROTOCOL.md` và validation IDs đã có.
- **Thực nghiệm:** kết quả/manifest được ghi ở `experiments/ml/`, run metrics/predictions ở `experiments/dl/`; INT-02 mới nhất có comparison CSV/JSON và `docs/03_MODEL_COMPARISON.md`.
- **Inference/submission:** dùng CLI hiện có trong `src/prediction/`; chọn output path mới để bảo toàn baseline và submissions cũ.
- **Artifact sinh tự động:** model/checkpoint ở `outputs/models/`, ML validation predictions ở `outputs/predictions/` và test CSV ở `outputs/submissions/` bị `.gitignore` loại khỏi Git. Kaggle proof chỉ ghi sau khi nộp thật.

Dữ liệu gốc, checkpoint lớn, cache, log, output sinh tự động và bí mật không được commit lên Git. README mô tả entry points và quy tắc sử dụng pipeline.

---

## 4. Nguyên tắc kỹ thuật bắt buộc

1. **Bài toán nhị phân, đầu ra là xác suất:** mỗi `id` trong `test.csv` cần `is_fraud` nằm trong `[0, 1]`, không chỉ nhãn cứng 0/1.
2. **Chống leakage:** split trước khi fit imputation, scaling, encoding có thống kê học từ dữ liệu, feature selection hoặc oversampling. Nếu dùng resampling thì chỉ trên train fold.
3. **Cùng validation:** cố định seed, danh sách chỉ số dòng/tập split và quy tắc đánh giá; ML/DL cùng tập hàng validation.
4. **Kiểm tra đặc trưng nhạy cảm về thời gian/nhóm:** nếu audit phát hiện giao dịch có quan hệ theo thời gian hoặc nhóm, cân nhắc split phù hợp thay vì mặc định random stratified.
5. **Không xem `test.csv` là tập validation:** không có nhãn công khai và không được dùng điểm Public Leaderboard thay thế đánh giá nội bộ.
6. **Metric chính ROC-AUC**; bổ sung PR-AUC, precision, recall, F1 (các metric theo ngưỡng cần ghi rõ ngưỡng).
7. **Tái lập:** lưu seed, phiên bản thư viện, cấu hình, số fold, thời gian, metric và đường dẫn artifact.
8. **Không cần web/backend, cloud production, LLM:** tập trung chất lượng mô hình, phân tích và báo cáo.

---

## 5. Lộ trình theo ngày: 19–30/11/2026

### Giai đoạn A — Chốt dữ liệu và baseline (19–22/11)

| Ngày | Người 1 — Data & EDA | Người 2 — ML | Người 3 — DL & Integration | Mốc cần đạt |
|---|---|---|---|---|
| **19/11** | Kiểm tra `train`, `test`, `sample_submission`; thống kê shape, dtype, missing, duplicates, target | Chuẩn bị môi trường và bộ khung baseline; kiểm tra dependency | Chuẩn bị PyTorch/training skeleton; xác định giao diện dữ liệu/prediction | Dataset đọc được, thống nhất file/metric/đầu ra |
| **20/11** | EDA phân bố nhãn, numeric/categorical, outliers; kiểm tra nguy cơ leakage | Chạy baseline Logistic Regression trên split sơ bộ nếu hợp lệ | Smoke test MLP trên dữ liệu nhỏ để kiểm tra code, chưa kết luận chất lượng | Có bản audit và baseline đầu tiên |
| **21/11** | Chốt validation protocol (split, seed, feature, transform); xuất chỉ số split/cấu hình | Chạy lại baseline theo split chính thức; thử mô hình cây đầu tiên | Huấn luyện MLP cơ bản trên split chính thức, lưu train/val loss | **Gate A:** cùng validation, không leakage |
| **22/11** | Hoàn thiện notebook EDA và dữ liệu đầu vào ổn định | Huấn luyện Random Forest hoặc XGBoost; lưu metric | Thử dropout/early stopping/pos_weight nếu phù hợp; ghi training curves | Có ≥2 ML thử nghiệm và ≥1 DL chạy end-to-end |

**Gate A — Phải đạt trước 23/11:** Các file gốc không bị đổi; mô hình đọc được dữ liệu; có split chung, seed, baseline và ít nhất một kết quả DL hợp lệ. Nếu chưa đạt, dừng nâng cao, ưu tiên sửa pipeline.

### Giai đoạn B — Cải thiện và nộp thử (23–26/11)

| Ngày | Người 1 — Data & EDA | Người 2 — ML | Người 3 — DL & Integration | Mốc cần đạt |
|---|---|---|---|---|
| **23/11** | Phân tích sai khác train/test, missing, cardinality; đề xuất feature cải tiến hợp lý | Tuning nhỏ cho XGBoost/Random Forest hoặc thuật toán tốt nhất | Tuning MLP: width/depth, learning rate, batch size; theo dõi overfit | Có log thực nghiệm và baseline so sánh |
| **24/11** | Kiểm tra leakage, sự nhất quán giữa các mô hình, nguồn feature | So sánh ít nhất 2 mô hình ML; xuất OOF/validation probability | So sánh biến thể MLP; chọn checkpoint dựa trên validation | Bảng ROC-AUC/PR-AUC nội bộ phiên bản đầu |
| **25/11** | Đối chiếu thứ tự ID, schema train/test/sample | Đóng gói inference ML; dự đoán test | Ghép pipeline dự đoán, tạo và kiểm thử submission thử | **Có `submission.csv` hợp lệ lần đầu** |
| **26/11** | Kiểm tra kết quả validation, hỗ trợ xác nhận không leakage | Khắc phục lỗi inference nếu có; phân tích ML | **Nộp thử Kaggle**, ghi điểm/mốc submission; đối chiếu với CV | **Gate B:** ít nhất 1 submission được Kaggle chấp nhận |

**Gate B — Phải đạt trước 27/11:** Có script tái lập; ML và DL đều có chỉ số validation; submission đầu tiên được chấp nhận hoặc đã ghi rõ trở ngại truy cập Kaggle và phương án xử lý.

### Giai đoạn C — Chốt kết quả và nộp (27–30/11)

| Ngày | Người 1 — Data & EDA | Người 2 — ML | Người 3 — DL & Integration | Mốc cần đạt |
|---|---|---|---|---|
| **27/11** | Viết Data/EDA/Preprocessing/Validation vào tài liệu | Viết phương pháp ML + bảng tuning + error analysis | Viết phương pháp DL, training curves và kết quả; tổng hợp so sánh | Dự thảo báo cáo và bảng kết quả đầy đủ |
| **28/11** | Kiểm tra/hoàn thiện biểu đồ, nguồn số liệu, tính tái lập | Chốt cấu hình ML; hỗ trợ so sánh và demo | Chọn mô hình tốt nhất bằng validation; nếu có lợi ích rõ, thử blending đơn giản | **Gate C:** freeze pipeline, chọn ứng viên cuối |
| **29/11** | Rà soát dữ liệu, README, các file cho nộp | Test chạy lại ML từ đầu và inference | **Nộp submission cuối lên Kaggle**; lưu bằng chứng, khóa model | Submission cuối được gửi trước hạn nội bộ |
| **30/11** | Rà soát báo cáo, checklist và minh chứng | Rà soát code + kết quả ML + slide | Rà soát DL, tích hợp, `submission.csv`, demo | **Bàn giao toàn bộ project trước 30/11** |

**Gate cuối — 30/11:** Repo đọc được; quy trình chạy lại có hướng dẫn; có ML/DL thực nghiệm thật; có báo cáo, slide theo yêu cầu; có CSV hợp lệ và minh chứng nộp; không còn blocker P0.

### Trường hợp tiến độ trễ

- Nếu đến **21/11** chưa chốt được split → không triển khai tuning, ưu tiên validation/preprocessing.
- Nếu đến **24/11** mô hình DL chưa chạy ổn → dùng một MLP nhỏ với early stopping, không thêm kiến trúc mới.
- Nếu đến **25/11** chưa tạo được submission → dùng mô hình ML baseline tốt nhất để xuất CSV và nộp trước, sau đó cải thiện.
- Nếu đến **27/11** báo cáo chưa bắt đầu → dừng feature engineering nâng cao, chuyển sang tổng hợp và rà soát.
- Nếu đến **29/11** không còn thời gian → nộp mô hình ổn định đã được kiểm chứng, không thay đổi pipeline phút cuối.

---

## 6. Mô hình dự kiến và thứ tự ưu tiên

| Ưu tiên | Mô hình | Người thực hiện | Ghi chú |
|---|---|---|---|
| **P0** | Logistic Regression | Người 2 | Baseline nhanh, dễ đối chiếu |
| **P0** | XGBoost **hoặc** Random Forest | Người 2 | Ít nhất một mô hình phi tuyến có đánh giá thực |
| **P0** | MLP (PyTorch) | Người 3 | Deep Learning bắt buộc trong phạm vi nhóm |
| **P1** | Mô hình ML thứ ba (RF/XGBoost/LightGBM nếu phù hợp) | Người 2 | Chỉ nếu đủ thời gian |
| **P1** | Tuning MLP, early stopping, class weighting | Người 3 | Dựa trên bằng chứng validation |
| **P2** | Blending/ensemble hai mô hình | Người 3, Người 2 | Chỉ khi validation cải thiện có ý nghĩa |

Không cam kết một thuật toán luôn tốt hơn thuật toán khác. Không chọn chỉ dựa vào độ phức tạp kiến trúc hoặc một kết quả Public Leaderboard.

**Gợi ý MLP ban đầu:** đầu vào sau preprocessing → Dense(128)+ReLU → Dense(64)+ReLU → Dense(1) xuất **logit**; dùng `BCEWithLogitsLoss` khi train, sigmoid chỉ khi xuất xác suất. Cấu hình chỉ là điểm xuất phát, không phải kiến trúc tối ưu đã kiểm chứng.

---

## 7. Thiết kế thí nghiệm và bảng kết quả

### 7.1. Quy ước thí nghiệm

- Seed cho split phải thống nhất, ví dụ `42`; seed huấn luyện ghi riêng theo từng run.
- Nếu nhãn mất cân bằng, kiểm tra stratification và lựa chọn metric phụ hợp lý.
- Mỗi run ghi: `run_id`, `model`, `split_id`, `seed`, `features`, `preprocessing`, `params`, `roc_auc`, `pr_auc`, `train_seconds`, `artifact_path`.
- Điểm từ Kaggle ghi ở cột riêng `public_lb_auc`; **không trộn** với validation ROC-AUC.
- Có thể dùng 1 validation split để chạy nhanh giai đoạn đầu; nếu đủ thời gian kiểm tra tính ổn định bằng nhiều seed/fold cho mô hình tốt nhất.

### 7.2. Kết quả đã xác minh ngày 30/11

| Model/run | Split | Val ROC-AUC | Val PR-AUC | Public LB | Ghi chú |
|---|---|---:|---:|---:|---|
| Logistic Regression `20261130_183832` | Seed 42 | 0.939222 | 0.473676 | — | Baseline |
| Random Forest `20261130_183917` | Seed 42 | 0.924625 | 0.357432 | — | P0 nonlinear |
| XGBoost `20261130_183951` | Seed 42 | 0.942850 | 0.488621 | — | Individual baseline |
| LightGBM `20261130_184010` | Seed 42 | 0.942481 | 0.487108 | — | P1 |
| CatBoost `20261130_184059` | Seed 42 | 0.942661 | **0.492784** | — | Highest individual PR-AUC |
| DL MLP `dl_mlp_seed42_tune_lr0005_v2` | Seed 42 | 0.940281 | 0.479217 | — | Best DL ROC-AUC |
| Equal probability blend XGBoost+MLP | Seed 42 | 0.942761 | 0.491238 | — | Not selected |
| Enhanced XGBoost `20261130_191040` | Seed 42 | 0.943388 | 0.492438 | — | New frequency/log/interaction/OOF target features |
| Enhanced LightGBM `20261130_191111` | Seed 42 | 0.943060 | 0.488550 | — | Same enhanced features |
| Existing models, weighted rank avg (30/30/30/10) | Seed 42 | 0.943659 | 0.494794 | — | Rank baseline |
| Enhanced models, weighted probability avg (45/20/30/5) | Seed 42 | 0.943809 | 0.495644 | — | Candidate |
| Enhanced XGBoost/CatBoost/LightGBM/MLP weighted rank avg (30/30/35/5) | Seed 42 | **0.944010** | **0.496160** | — | Selected; 969 positive-weight combinations tested |

Tất cả dùng split ID `stratified-holdout-v1-seed42-val20-34abc885ee94`. Kết quả tối ưu, weights, feature list, submission hash và giới hạn external-data được ghi tại [`experiments/comparison/summary.md`](experiments/comparison/summary.md) và [`experiments/comparison/optimized_submission_manifest.json`](experiments/comparison/optimized_submission_manifest.json). Không dùng Public LB để chọn mô hình và không có lần upload mới.

---

## 8. Kiểm tra `submission.csv`

File phải bám theo `sample_submission.csv`, gồm `id` và xác suất `is_fraud` tương ứng với từng dòng trong `test.csv`.

**Checklist tối thiểu:**

- [x] Đúng tên cột và thứ tự cột theo `sample_submission.csv`.
- [x] Số dòng bằng số dòng `test.csv`.
- [x] `id` khớp đúng thứ tự/giá trị của `test.csv`.
- [x] `is_fraud` là số hữu hạn, không NaN/inf, thuộc `[0,1]`.
- [x] Dùng preprocessing/model đã fit trên train; không dùng nhãn test ẩn.
- [x] Lưu tên mô hình, run ID, split, seed/config và hash file trong comparison manifest.
- [ ] Nộp thử trước 29/11, lưu link hoặc hình minh chứng từ Kaggle.

**Mốc an toàn:** submission đầu tiên **26/11**, submission chốt **29/11**, ngày **30/11** chỉ dành cho xử lý sự cố và nộp toàn bộ. Đối chiếu thời điểm đóng Kaggle trên trang Timeline để tránh nhầm múi giờ.

---

## 9. Tiêu chí nghiệm thu nhanh

### Data & EDA — Người 1

- [x] Dữ liệu gốc được bảo toàn; có kiểm tra schema, missing, duplicate, target balance.
- [x] Có EDA và nhận xét dựa trên số liệu thật, không chỉ hình vẽ.
- [x] Có giao thức split/validation cố định và kiểm soát leakage.
- [x] Tiền xử lý có thể chạy lại bằng code.

### ML — Người 2

- [x] Có Logistic Regression baseline.
- [x] Có tối thiểu một mô hình ML phi tuyến chạy thật.
- [x] Có xác suất validation/test, ROC-AUC và log cấu hình.
- [x] Có giải thích kết quả và giới hạn mô hình trong comparison report.

### DL & Integration — Người 3

- [x] Có MLP/PyTorch, training loop, validation và checkpoint phù hợp.
- [x] Có learning curves/log, ROC-AUC và nhận xét giới hạn qua metrics/comparison.
- [x] Có bảng so sánh ML/DL trên chung validation.
- [x] Có pipeline inference và candidate submission hợp lệ ở đường dẫn riêng.
- [ ] Có minh chứng Kaggle; chưa upload theo yêu cầu.

### Cả nhóm

- [x] Chạy lại được ML baseline/mô hình cuối theo README; DL inference sử dụng artifact run hiện có.
- [x] Không còn lỗi blocker trong mã nguồn, dữ liệu hoặc định dạng candidate submission.
- [x] Kết quả so sánh có prediction/manifest nguồn đối chiếu được.
- [ ] Hoàn tất toàn bộ deliverables trước hạn: Kaggle proof chưa có; report/slide cần đối chiếu rubric và chuyển đổi format nếu được yêu cầu.

---

## 10. Rủi ro và phương án xử lý

| Rủi ro | Phòng ngừa / ứng phó |
|---|---|
| Dữ liệu lớn, máy yếu | Dùng sample cho smoke test; đọc tối ưu kiểu dữ liệu; Kaggle Notebook/Colab nếu cần |
| Data leakage | Fit mọi transform trên train fold; code review phần split và resampling |
| DL không hơn ML | Vẫn báo cáo kết quả trung thực; chọn mô hình tốt theo validation, không ép DL thắng |
| Bị chậm do phần dữ liệu | Người 1 bàn giao split ổn định sớm; Người 2/3 làm skeleton song song |
| Tuning tốn quá nhiều thời gian | Giới hạn số thử nghiệm; ưu tiên 1–2 mô hình tốt nhất |
| Kaggle không nhận submission | Kiểm tra đúng file mẫu, số dòng, ID, xác suất; nộp thử từ 26/11 |
| Public LB và validation lệch | Kiểm tra generalization/split; không overfit leaderboard |
| Báo cáo bị dồn cuối kỳ | Mỗi người cập nhật kết quả và phần viết sau mỗi mốc, hoàn thiện từ 27/11 |

---

## 11. Quy tắc làm việc với Git và tài liệu

- Tách nhánh theo công việc (`data-eda`, `ml`, `dl-integration`) nếu phù hợp; pull/review trước khi merge.
- `datasets/raw/` chỉ đọc; `datasets/processed/` lưu output sinh ra nếu thật sự cần và không commit dữ liệu nặng.
- `outputs/models/`, `outputs/logs/`, `outputs/submissions/` cần quy ước Git rõ ràng; giữ file submission cuối như artifact nộp riêng nếu `.gitignore` đang chặn.
- README phải mô tả setup, đường dẫn dữ liệu, lệnh EDA, lệnh training/evaluation và tạo CSV.
- Tài liệu `roadmap.md` nằm **ngay ở thư mục gốc**, không chuyển vào `docs/`.
- Không tự động xóa, ghi đè CSV gốc hoặc chạy `git commit`/`push` khi chưa thống nhất.

---

## 12. Nguồn tham khảo và giới hạn

- Cuộc thi: https://www.kaggle.com/competitions/playground-series-s6e11
- Dữ liệu: https://www.kaggle.com/competitions/playground-series-s6e11/data
- Đánh giá: https://www.kaggle.com/competitions/playground-series-s6e11/overview/evaluation
- Leaderboard: https://www.kaggle.com/competitions/playground-series-s6e11/leaderboard

Initial Data Audit là snapshot ngày 19/11/2026; không xem là lần kiểm tra raw mới. Model validation metrics được tính lại ngày 30/11/2026 và lưu cùng comparison evidence. Tại thời điểm viết snapshot này, **chưa có bằng chứng nộp Kaggle/điểm Public LB hoặc rubric báo cáo/slide chính thức**. Điểm Public/Private sau cuộc thi được cập nhật riêng ở mục FIN-02 đầu tài liệu; không suy đoán các kết quả ngoài số liệu đã được cung cấp.

**Chốt kế hoạch:** 19–22/11 chốt dữ liệu + baseline; 23–26/11 cải thiện + nộp thử; 27–30/11 viết báo cáo, chốt submission và bàn giao toàn bộ. **Deadline 30/11/2026.**
