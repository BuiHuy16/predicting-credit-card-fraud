# Giáo trình tự học · Predicting Credit Card Fraud

**Tiến độ: 33/33 bài giảng.** Bắt đầu từ F1 nếu bạn biết Python cơ bản và muốn học lại Machine Learning qua một dự án đã có kết quả. Mỗi bài có ví dụ, đoạn mã nguyên văn từ repo, câu hỏi vấn đáp, bài tập và lời giải cuối bài. [Bối cảnh](../../../context.md) · [Báo cáo PDF](../../../reports/main.pdf)

## Cách học

1. Làm bài tính hoặc vẽ hàng dữ liệu trước khi nhìn kết quả. Chạy đoạn Python sau khi đã dự đoán đầu ra.
2. Đóng tài liệu và nói lại trong 60–90 giây. Nêu rõ tập dữ liệu, phép tính và điều kết quả cho phép kết luận.
3. Làm phần I trước khi mở lời giải. Dùng câu hỏi tiếp trong phần H để tập bảo vệ lập luận. Đánh dấu phần J trước khi chuyển bài.
4. Chuyển sang phần chuyên sâu khi đã qua phần bắt buộc. Các thời lượng là ước tính đã gồm ví dụ và tự kiểm, ghi theo phút. F1–F3 dùng 80 phút mỗi bài trong lịch, nằm trong dải 75–90 phút đã ghi ở bài gốc.

## Mục lục theo thứ tự

### Nền tảng · 3/3

| Bài | Bắt buộc | Mở rộng |
|---|---:|---:|
| [F1 · Vector, ma trận, logit và gradient](F1_VECTOR_MATRIX_LOGIT_GRADIENT.md) | 80 | — |
| [F2 · Xác suất, phân phối và loss](F2_PROBABILITY_AND_LOSS.md) | 80 | — |
| [F3 · Generalization và kiểm soát độ phức tạp](F3_GENERALIZATION.md) | 80 | — |

### Dữ liệu và đánh giá · 4/4

| Bài | Bắt buộc | Mở rộng |
|---|---:|---:|
| [D1 · Bài toán, schema và EDA](D1_DATA_AND_EDA.md) | 85 | 30 |
| [D2 · Holdout, cross-validation, OOF và leakage](D2_SPLITTING_CV_AND_LEAKAGE.md) | 100 | 35 |
| [D3 · Tiền xử lý, target encoding và class weight](D3_PREPROCESSING_AND_ENCODING.md) | 95 | 35 |
| [D4 · Metric, ngưỡng và calibration](D4_METRICS_AND_CALIBRATION.md) | 100 | 35 |

### Machine Learning · 5/5

| Bài | Bắt buộc | Mở rộng |
|---|---:|---:|
| [M1 · Logistic Regression](M1_LOGISTIC_REGRESSION.md) | 85 | 30 |
| [M2 · Decision Tree, Bagging và Random Forest](M2_DECISION_TREES_AND_RANDOM_FOREST.md) | 95 | 35 |
| [M3 · Boosting và Gradient Boosting](M3_GRADIENT_BOOSTING.md) | 95 | 35 |
| [M4 · XGBoost và LightGBM](M4_XGBOOST_AND_LIGHTGBM.md) | 100 | 40 |
| [M5 · CatBoost và so sánh Phase 1](M5_CATBOOST_AND_SELECTION.md) | 85 | 30 |

### Deep Learning · 5/5

| Bài | Bắt buộc | Mở rộng |
|---|---:|---:|
| [L1 · Perceptron, MLP và forward propagation](L1_MLP_ARCHITECTURE.md) | 110 | 40 |
| [L2 · BCE, backpropagation và cập nhật Adam](L2_BACKPROPAGATION.md) | 125 | 50 |
| [L3 · Batch, dropout, checkpoint và learning curve](L3_TRAINING_LOOP_AND_CHECKPOINTS.md) | 105 | 40 |
| [L4 · Năm cấu hình MLP và mất cân bằng](L4_MLP_EXPERIMENTS_AND_IMBALANCE.md) | 100 | 35 |
| [L5 · MLP đứng riêng và vai trò trong ensemble](L5_MLP_AND_MODEL_DIVERSITY.md) | 80 | 30 |

### Feature Engineering và Integration · 3/3

| Bài | Bắt buộc | Mở rộng |
|---|---:|---:|
| [E1 · Feature engineering Phase 1](E1_PHASE1_FEATURE_ENGINEERING.md) | 95 | 35 |
| [E2 · Probability, rank và tìm trọng số](E2_PROBABILITY_RANK_AND_SEARCH.md) | 110 | 40 |
| [E3 · CV ensemble, stacking và model diversity](E3_CV_ENSEMBLE_AND_STACKING.md) | 125 | 50 |

### Nghiên cứu V1–V7 · 7/7

| Bài | Bắt buộc | Mở rộng |
|---|---:|---:|
| [O1 · V1 · Cây nông và digit target encoding](O1_V1_DIGIT_TARGET_ENCODING.md) | 95 | 35 |
| [O2 · V2 · Numeric Extended và Combined](O2_V2_NUMERIC_AND_COMBINED.md) | 85 | 30 |
| [O3 · V3 · Residual audit và Precision Encoding](O3_V3_RESIDUAL_AND_PRECISION.md) | 90 | 30 |
| [O4 · V4 · EBM và rank blend](O4_V4_EXPLAINABLE_BOOSTING_MACHINE.md) | 95 | 35 |
| [O5 · V5 · Stacking, nhánh bị loại và độ ổn định](O5_V5_STACKING_AND_STABILITY.md) | 110 | 45 |
| [O6 · V6 · Full-data refit từng thành phần](O6_V6_FULL_DATA_REFIT.md) | 90 | 35 |
| [O7 · V7 · Refit EBM và công thức cuối](O7_V7_EBM_AND_FINAL_FORMULA.md) | 110 | 45 |

### Implementation và tái lập · 3/3

| Bài | Bắt buộc | Mở rộng |
|---|---:|---:|
| [I1 · Data → train → metrics](I1_DATA_TO_METRICS.md) | 90 | 35 |
| [I2 · Prediction, Integration và submission contract](I2_PREDICTION_AND_SUBMISSION.md) | 105 | 40 |
| [I3 · Artifact, manifest và tái tạo V6/V7](I3_ARTIFACTS_AND_REPRODUCIBILITY.md) | 95 | 35 |

### Phản biện khoa học · 3/3

| Bài | Bắt buộc | Mở rộng |
|---|---:|---:|
| [C1 · Bốn vùng điểm và phân tích lỗi](C1_READING_AND_COMPARING_RESULTS.md) | 100 | 35 |
| [C2 · Bootstrap, rò nhãn và thiên lệch chọn](C2_BOOTSTRAP_AND_SELECTION_BIAS.md) | 110 | 40 |
| [C3 · Ngoại suy, đối chiếu nguồn và phản biện](C3_EXTERNAL_VALIDITY_AND_DEFENSE.md) | 95 | 35 |

## Thời lượng và lịch học

**Thời lượng toàn tuyến.** 53 giờ 20 phút bắt buộc và 18 giờ 20 phút mở rộng, tổng 71 giờ 40 phút. Đây là ước tính tự học, có thể chia một bài dài thành hai lượt.

### Lịch tiêu chuẩn · 14 ngày

| Ngày | Bài bắt buộc | Phút học | Phút luyện | Bài kiểm tra |
|---:|---|---:|---:|---|
| 1 | F1–F3 | 240 | 25 | Tính logit và gradient, vẽ learning curve |
| 2 | D1–D2 | 185 | 25 | Kiểm tra schema và vẽ hàng ở từng fold |
| 3 | D3–D4 | 195 | 25 | Tính target encoding, AP, AUC và confusion matrix |
| 4 | M1–M2 | 180 | 25 | Tính odds, Gini và dự đoán rừng |
| 5 | M3–M5 | 280 | 25 | Huấn luyện và suy luận cây boosting nhỏ |
| 6 | L1–L2 | 235 | 25 | Tự tính forward, backprop và Adam |
| 7 | L3–L5 | 285 | 25 | Trace trainer, lý giải checkpoint và 5 run |
| 8 | E1–E3 | 330 | 25 | Tính blend, gắn đúng ID, vẽ stacking |
| 9 | O1–O3 | 270 | 25 | Tự kể các vòng 1–13, tách screen và confirm |
| 10 | O4–O5 | 205 | 25 | Giải thích EBM, V4/V5 và từng nhánh bị loại |
| 11 | O6–O7 | 200 | 25 | Vẽ lineage và tính score cuối |
| 12 | I1–I3 | 290 | 25 | Trace source và hợp đồng dựng submission |
| 13 | C1–C2 | 210 | 25 | So đúng 4 vùng điểm, vẽ nested CV |
| 14 | C3 | 95 | 65 | Phản biện và diễn tập tổng hợp |

Tổng 59 giờ 50 phút gồm 53 giờ 20 phút học bài và 6 giờ 30 phút luyện, chưa tính mục mở rộng.

### Lịch cấp tốc · 7 ngày

Đọc phần A để xác định đích học ở mọi bài. Làm trọn ví dụ, mở code và trả lời câu hỏi chính ở các bài ghi **học kỹ**. Ở các bài **đọc chọn lọc**, tập trung vào bảng hoặc ý được nêu. Dùng checklist để quay lại những phần chưa học trọn khi có thời gian.

| Ngày | Phạm vi và ưu tiên | Phút học | Phút luyện | Bài kiểm tra |
|---:|---|---:|---:|---|
| 1 | Học kỹ F1–F2 và D2. Đọc chọn lọc F3 về holdout và D1 về schema. | 255 | 30 | Tính gradient và vẽ từng hàng ở inner/outer fold. |
| 2 | Học kỹ D3–D4. Đọc chọn lọc M1 về odds và M2 về Gini/bagging. | 255 | 30 | Tính TE, AUC/AP và confusion matrix. |
| 3 | Học kỹ L1. Đọc chọn lọc M3–M5, theo chuỗi residual, điểm lá và so sánh Phase 1. | 255 | 30 | Vẽ shape MLP và trình bày boosting qua hai lượt. |
| 4 | Học kỹ L2–L4, ưu tiên bài tính backward và code checkpoint. Đọc ví dụ diversity ở L5. | 300 | 45 | Tính gradient và mô phỏng phần Deep Learning không nhìn đáp án. |
| 5 | Học kỹ E2–E3. Đọc ví dụ feature ở E1 và bảng vòng 1–9 ở O1–O2. | 285 | 30 | Tính blend, vẽ OOF hai tầng và kể dự án giữ R6 thế nào. |
| 6 | Học kỹ O5–O7. Đọc chọn lọc O3–O4 về residual, EBM và guard xác nhận. | 285 | 35 | Tự kể vòng 10–27, tính score cuối và giải thích V4/V5. |
| 7 | Ưu tiên I2–I3 và C1–C2. Đọc sơ đồ I1 và bảng đối chiếu C3. | 270 | 65 | Mở source, giải thích checksum, trình bày và chịu phản biện. |

Tổng 36 giờ 10 phút gồm 31 giờ 45 phút học chọn lọc và 4 giờ 25 phút luyện. Dùng lịch tiêu chuẩn để học hết 53 giờ 20 phút của tuyến bắt buộc.

[Roadmap ôn nhanh](../00_STUDY_ROADMAP.md) · [Ngân hàng 50 câu](../09_DEFENSE_QUESTION_BANK.md) · [Mô phỏng](../10_MOCK_DEFENSE.md) · [Checklist](../11_STUDY_CHECKLIST.md)
