# Lộ trình ôn tập và vấn đáp · Predicting Credit Card Fraud

Dự án đã hoàn thành về mặt kỹ thuật. Mục tiêu của bộ tài liệu là giúp bạn tự trình bày, giải thích và phản biện bài tập lớn. **Ưu tiên phần bạn phụ trách: Deep Learning và Integration**, sau đó nối với giao thức đánh giá, mô hình cây và chuỗi V1–V7. Repo chưa xác nhận ngày vấn đáp. Ba lịch dưới đây tính theo ngày ôn tương đối. [Ngữ cảnh](../../context.md) · [README](../../README.md) · [Báo cáo PDF](../../reports/main.pdf)

## Tuyến học và thời lượng

| Giai đoạn | Bài và trọng tâm | Kết quả cần tự tạo |
|---|---|---|
| 0 · 1h50 | [F1–F3: vector, xác suất, loss, gradient, generalization](01_FOUNDATIONS.md) | Tính một bước gradient, phác learning curve. |
| 1 · 1h00 | [D1: bài toán, 24 feature, EDA](02_DATA_AND_EVALUATION.md#d1--bài-toán-kaggle-schema-và-eda) | Vẽ một hàng raw và giải thích outlier/imbalance. |
| 2 · 3h10 | [D2–D4: split, encoding, metric](02_DATA_AND_EVALUATION.md) | Vẽ inner/outer fold, tính AUC/AP và confusion matrix. |
| 3 · 4h00 | [M1–M5: Logistic, cây, bagging, boosting](03_MACHINE_LEARNING.md) | Trình bày mỗi họ theo mục tiêu tối ưu, hyperparameter và kết quả. |
| 4 · 4h50 | [L1–L5: MLP, backprop, 5 run và checkpoint](04_DEEP_LEARNING.md) | Tính forward/backward, đọc loop trực tiếp, bảo vệ chọn LR và trade-off weighting. |
| 5 · 3h05 | [E1–E3: đặc trưng, weight grid, rank, CV và stacking](05_FEATURE_ENGINEERING_AND_ENSEMBLE.md) | Tính blend tay, kiểm thứ tự ID và giải thích trọng số MLP. |
| 6 · 6h30 | [O1–O7: toàn bộ 27 vòng](06_PHASE2_OPTIMIZATION.md) | Kể đường từ baseline đến V6/V7, phân biệt các nhánh bị loại, vẽ công thức cuối. |
| 7 · 2h40 | [I1–I3: implementation, contract, tái tạo](07_IMPLEMENTATION_AND_REPRODUCIBILITY.md) | Trace source trong 90 giây và giải thích checksum. |
| 8 · 3h05 | [C1–C3: kết quả, CI, leakage và phản biện](08_CRITICAL_ANALYSIS.md) | Bảo vệ kết luận theo đúng tập, metric và bằng chứng. |
| 9 · Theo lịch bên dưới | [Kịch bản trình bày 5, 7–8 và 10 phút](12_PRESENTATION_SCRIPT.md) · [Ngân hàng 50 câu](09_DEFENSE_QUESTION_BANK.md) · [Ba phiên mô phỏng](10_MOCK_DEFENSE.md) · [Checklist](11_STUDY_CHECKLIST.md) | Tập nói theo bản 7–8 phút, sau đó tự trình bày theo dàn ý và trả lời câu hỏi đào sâu. |

**Tổng 33 bài kỹ thuật**, khoảng **30 giờ 10 phút** nếu học theo thời lượng từng bài. Lịch 3/7 ngày chọn phần bắt buộc và rút gọn bài mở rộng. Lịch 14 ngày bao phủ trọn tuyến và tính thêm nhiều lượt recall, đối chiếu và mô phỏng. P1 là ưu tiên vấn đáp, P2 là mở rộng. Số câu trong lịch tính theo lượt trả lời, gồm các câu làm lại sau khi mắc lỗi.

## Cách học mỗi ngày

1. **Active Recall.** Bắt đầu bằng 5–10 phút viết ra những gì nhớ được về buổi trước. Dùng câu hỏi của lịch trước khi mở file.
2. **Tính và kiểm chứng.** Làm ví dụ tay, rồi mở đúng function hoặc manifest để chỉ ra input, output, tập fit và bằng chứng. Ghi rõ ví dụ tự tạo và số thực nghiệm.
3. **Feynman.** Đóng tài liệu và giảng lại trong 60–90 giây như cho một bạn biết Python. Nếu chỉ nhớ thuật ngữ, vẽ một hàng hoặc phản ví dụ để giải thích.
4. **Chốt buổi.** Dùng [checklist](11_STUDY_CHECKLIST.md). Hôm sau nhắc lại lỗi đã ghi. Trong lịch dài, lặp lại sau 1 và 3 ngày. Đánh dấu đạt khi trả lời được cả câu chính lẫn câu hỏi tiếp mà không đọc mẫu.

## Lịch 3 ngày · 11 giờ 30 phút, 36 lượt câu

| Ngày | Phút và thứ tự bắt buộc | Mở rộng nếu đã đạt | Luyện và mốc qua |
|---:|---|---|---|
| 1 | 210 · F1–F3 → D1–D4 → M1–M4 ở mức trực giác. Tính BCE, AUC và vẽ split. | Ordered statistics của M5. | 10 câu Level 1–2, tự vẽ split và giải thích recall tại 0.50. |
| 2 | 240 · L1–L5 → E2–E3 → I2. Tự tính logit/backprop, đọc 5 run, đối chiếu checkpoint và score. | E1, chi tiết bộ tối ưu Adam. | 12 câu Level 2–4, chạy mô phỏng A rút gọn 15 phút. Đạt khi thuyết minh được MLP và ID đến CSV. |
| 3 | 240 · O1–O7 theo ledger, tập trung O5–O7 → C1–C2 → I3. | C3, tình huống ngân hàng. | 14 câu Level 3–5, mô phỏng C 25 phút. Trả lời được V4/V5, hai leaderboard, holdout refit và dựng lại CSV. |

## Lịch 7 ngày · 24 giờ 30 phút, 67 lượt câu

| Ngày | Phút và thứ tự bắt buộc | Mở rộng nếu đã đạt | Luyện và mốc qua |
|---:|---|---|---|
| 1 | 180 · F1–F3 → D1. | Tự giải thích Pearson/Spearman trên một ví dụ. | 8 câu Level 1, vẽ schema và tính một gradient. |
| 2 | 210 · D2–D4 → mở `load_split`, test split và metric. | Calibration và lựa chọn ngưỡng theo chi phí. | 9 câu Level 1–3, tính AUC/AP rồi vẽ 2 lớp fold. |
| 3 | 210 · M1–M5 theo thứ tự, so cấu hình và kết quả Phase 1. | Tính điểm lá XGBoost và ảnh hưởng λ. | 8 câu Level 2–4, so được Logistic/RF/XGB/LGB/Cat trên cùng holdout. |
| 4 | 210 · L1–L5, dành ít nhất 45 phút cho forward/backward và 5 run. | Bias correction Adam và learning curves. | 10 câu Level 2–4, tự trình bày quá trình train và predict DL. |
| 5 | 240 · E1–E3 → I1–I2 → O1–O2 ở mức tóm tắt. | Đếm 969 bộ weight, giải thích ví dụ rank hòa. | 10 câu Level 2–4, mô phỏng A và đọc một đoạn code ML/DL. |
| 6 | 210 · O3–O7 → C2. | Từng nhánh RealMLP/xRFM/linear tree, CI có điều kiện. | 10 câu Level 3–5, mô phỏng B, vẽ đồ thị phụ thuộc V1–V7. |
| 7 | 210 · I3 → C1, C3 → ôn theo checklist. | Đặt đề bài nested CV và calibration cho triển khai thực tế. | 12 câu trộn mức, mô phỏng C. Chốt khi đo đúng bốn vùng điểm và nói rõ giới hạn nghiên cứu. |

## Lịch 14 ngày · 37 giờ 40 phút, 109 lượt câu

| Ngày | Phút và thứ tự bắt buộc | Mở rộng nếu đã đạt | Luyện và mốc qua |
|---:|---|---|---|
| 1 | 145 · F1–F3, tự tính sigmoid, BCE và một bước gradient. | Giải thích bias–variance qua hai learning curve giả lập. | 6 câu Level 1, qua khi tính đúng shape và dấu gradient. |
| 2 | 155 · D1, mở notebook theo nhóm cell schema/EDA. | Lý giải KS/IQR và diễn giải tỷ lệ subgroup ít mẫu. | 6 câu Level 1, nêu giới hạn thời gian/ID. |
| 3 | 155 · D2–D3, vẽ outer/inner và tính TE hai lần. | Theo dấu category mới ở Logistic và cây. | 7 câu Level 1–3, chỉ được đường rò nhãn trước split. |
| 4 | 155 · D4 → I1, tính confusion matrix, ROC-AUC và AP. | So calibration với ranking bằng ví dụ đơn điệu. | 7 câu Level 1–3, tự đọc 2 tests. |
| 5 | 150 · M1–M3, viết rõ loss/giá trị lá/ensemble. | So ảnh hưởng max depth và min samples leaf bằng nút 4 hàng. | 6 câu Level 2, qua khi tách được bagging và boosting. |
| 6 | 175 · M4–M5 → so bảng ML. | Hỏi vì sao native CatBoost không thể suy từ tên thuật toán. | 8 câu Level 2–4, giải thích một manifest ML. |
| 7 | 165 · L1–L2, tính forward/backward giấy rồi mở architecture. | Đếm parameter, đọc cập nhật Adam. | 8 câu Level 2–3 và 5 phút trình bày giữa kỳ. |
| 8 | 165 · L3–L5, so bảng 5 run, đọc train loop và checkpoint. | Tách giả thuyết effect feature, weight, LR khỏi căn cứ. | 7 câu Level 2–4, mô phỏng A. |
| 9 | 180 · E1–E3 → I2. | Đối chiếu `ensemble_results.json` với manifest cuối và ablation DL. | 8 câu Level 2–4, trace ID mong đợi. |
| 10 | 175 · O1–O3, 13 vòng đầu. | So 3-fold vs 5-fold, tính một digit TE. | 8 câu Level 3–5, mỗi phiên bản kể 4 ý trong 60 giây. |
| 11 | 155 · O4–O5, phân biệt hướng bị loại và stack được xuất. | Tính logit clipped và đọc meta-stability. | 8 câu Level 4–5, mô phỏng B. |
| 12 | 155 · O6–O7 → I3, đọc rebuild. | Tính blend rank có hòa và đếm artifact dùng chung. | 8 câu Level 3–5, giải thích V6/V7 trong 90 giây. |
| 13 | 150 · C1–C3, phân tích bootstrap và giới hạn triển khai. | Thử đề xuất nested CV và time/group split. | 10 câu Level 4–5, phản biện ba nhận định báo cáo. |
| 14 | 180 · Tái trình bày toàn dự án → mô phỏng C → chữa theo checklist. | Đổi vai: tự đặt câu hỏi và phản bác câu trả lời của mình. | 12 câu trộn mức. Đạt chuẩn ở [mô phỏng](10_MOCK_DEFENSE.md) và bổ sung lại chủ đề còn điểm 0–1. |

**Bắt đầu ngay.** Mở [F1](01_FOUNDATIONS.md#f1--vector-ma-trận-logit-và-gradient), dùng giấy tính ví dụ x=(2,1) từ logit tới một bước gradient. Sau đó đóng trang và giải thích tại sao xác suất không được đưa tiếp vào `BCEWithLogitsLoss`. Ghi một câu còn vướng rồi mới chuyển sang F2.
