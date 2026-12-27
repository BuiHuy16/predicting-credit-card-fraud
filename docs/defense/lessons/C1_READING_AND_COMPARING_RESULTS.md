# C1 · Bốn vùng điểm và phân tích lỗi

[Mục lục](00_INDEX.md) · [Bài trước · I3](I3_ARTIFACTS_AND_REPRODUCIBILITY.md) · [Bài sau · C2](C2_BOOTSTRAP_AND_SELECTION_BIAS.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Một câu “AUC tăng” dễ bị hỏi tiếp: trên tập nào, model nào, và so cùng những hàng không? Bài này luyện cách xây kết luận từ bốn vùng điểm, đọc sai số theo ngưỡng và đối chiếu toàn bộ 12 submission mà không nhập lẫn kết quả.

**Tiên quyết.** [D4](D4_METRICS_AND_CALIBRATION.md), [M5](M5_CATBOOST_AND_SELECTION.md), [L4](L4_MLP_EXPERIMENTS_AND_IMBALANCE.md), [O7](O7_V7_EBM_AND_FINAL_FORMULA.md), [I2](I2_PREDICTION_AND_SUBMISSION.md). **Thời lượng ước tính.** 100 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

| Vùng đo | Nhãn đến từ đâu? | Được dùng để kết luận gì? |
|---|---|---|
| OOF | Các hàng train protocol, mỗi hàng do model ngoài fold dự đoán | So ứng viên cùng fold và cách dựng feature. Tuning trên cùng OOF qua nhiều vòng làm phép đo thích nghi. |
| Holdout | 20% nhãn của file train giữ ngoài các base fits trước refit | So nội bộ những run dùng cùng ID. Đã được quan sát để chọn ứng viên. |
| Public | Một phần test ẩn do Kaggle chấm, điểm xuất hiện trong thời gian thi | Đo trên phần Public của dữ liệu cuộc thi. Các lượt so trên bảng có thể tác động lựa chọn. |
| Private | Phần test ẩn khác, dùng khi chốt kết quả | Đo trên phần Private của dữ liệu cuộc thi. Nhóm không có nhãn để phân tích theo subgroup. |

Một model có thể dẫn OOF và tụt thứ hạng ở holdout vì tập hàng, cách fit và điều kiện chọn khác. V6/V7 đã đưa các ID holdout cũ vào train folds, nên các ô local trước refit không điền sang hai CSV này. Ranking, threshold và calibration là ba lớp đánh giá, xem D4.

## C — Cơ sở toán học

Chênh lệch $\Delta=M(B;D)-M(A;D)$ có nghĩa khi D là cùng mẫu và metric cùng định nghĩa. V5 holdout trừ V4 khoảng 0.000079 dựa trên số đầy đủ; chỉ lấy số sáu chữ số có thể ra 0.000078. Ghi nguồn làm tròn. Với V7−V6 trên Kaggle, Public 0.95024−0.95017=+0.00007, Private 0.94738−0.94746=−0.00008. Không gộp hai chênh thành một “test score” khi không có nhãn và không có metric gộp của cuộc thi.

Ở XGB mở rộng, TP=712, FP=252, FN=1.626, TN=137.402 tại 0.50. Trong 2.338 fraud có 712 được phát hiện, recall≈0.3045. Có 964 cảnh báo, precision 712/964≈0.7386. FPR=252/(137.402+252)≈0.00183, thấp nhưng vẫn có 252 cảnh báo sai. Tập mất cân bằng khiến mẫu số quan trọng.

### Chuyên sâu mở rộng

Feature importance dạng gain đo mức đóng góp split của một mô hình trong fit, không cô lập tác động bỏ cột và không chứng minh vì sao một người bị phân loại sai. Phân tích FN theo merchant/amount/risk cần xem số hàng và recall của từng nhóm, không chỉ tổng FN, vì nhóm lớn có thể có nhiều FN ngay cả khi recall tốt.

## D — Ví dụ thực hành

Giả lập hai nhóm. Nhóm A có 50 fraud, phát hiện 30, bỏ 20. Nhóm B có 5 fraud, phát hiện 1, bỏ 4. A có nhiều FN hơn về số lượng, nhưng recall A=60%, B=20%. Nếu chỉ ưu tiên theo số FN, A là gánh nặng lớn. Nếu hỏi mức phát hiện yếu tương đối, B mới đáng xem và cần cẩn trọng vì chỉ 5 fraud. Khi soi artifact thật, đọc cả mẫu số và threshold. Đổi threshold làm một số nhóm tăng cảnh báo sai.

## E — Liên hệ với project

Trên holdout Phase 1, Logistic 0.939222, RF 0.924625, XGBoost mở rộng 0.943388, LightGBM mở rộng 0.943060 và CatBoost 0.942661. MLP tốt nhất 0.940281. Probability ML/DL 0.943525; Optimized Rank 0.944010; CV Rank 0.943855. V1 vòng 6→V5 tăng từ 0.945997 tới 0.947018 theo những ứng viên đã ghi. V6/V7 không có phép đo holdout độc lập. Bảng 12 hàng sau chép từ CSV Kaggle đã lưu.

| Submission | Public | Private |
|---|---:|---:|
| MLP | 0.94320 | 0.93858 |
| XGBoost | 0.94603 | 0.94246 |
| ML/DL Ensemble | 0.94678 | 0.94290 |
| Optimized Rank Ensemble | 0.94658 | 0.94245 |
| CV Ensemble | 0.94638 | 0.94242 |
| V1 vòng 6 | 0.94951 | 0.94619 |
| V2 | 0.94970 | 0.94702 |
| V3 | 0.94957 | 0.94710 |
| V4 | 0.94978 | 0.94718 |
| V5 | 0.94976 | 0.94723 |
| V6 | 0.95017 | **0.94746** |
| V7 | **0.95024** | 0.94738 |

Nêu rõ **trong 12 submission ghi nhận**, không ngoại suy toàn leaderboard. Gain LightGBM mở rộng train 0.986389 đến val 0.943060 là gap 0.043329 và gợi ý khớp train mạnh hơn, chưa cô lập nguyên nhân. [docs/04_MODEL_EVALUATION.md](../../../docs/04_MODEL_EVALUATION.md) · [experiments/evaluation/model_analysis/kaggle_submissions.csv](../../../experiments/evaluation/model_analysis/kaggle_submissions.csv) · [experiments/comparison/final_results.csv](../../../experiments/comparison/final_results.csv) · [docs/06_KAGGLE_RESULTS.md](../../../docs/06_KAGGLE_RESULTS.md)

## F — Phân tích source code

**scores · phân tích model.** Tách hai phép tính score liên tục và threshold. Đọc confusion matrix theo thứ tự TN,FP,FN,TP. [scripts/export_model_evaluation.py](../../../scripts/export_model_evaluation.py)

```python
def scores(y: np.ndarray, p: np.ndarray) -> dict:
    pred = p >= THRESHOLD
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc_ap": average_precision_score(y, p),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
```

## G — Sai lầm thường gặp

So số OOF với holdout khác mẫu như thể cùng phép thử là sai. Không biến tốt nhất ở Private thành tốt nhất ở Public. Không coi gap train–validation là khoảng tin cậy. Không gọi các số Kaggle là đo chất lượng ngân hàng.

## H — Câu hỏi vấn đáp

**Cơ bản · Bốn vùng điểm khác nhau thế nào?**

OOF và holdout dùng nhãn train protocol. Public/Private là hai phần test ẩn Kaggle.

*Hỏi tiếp.* V6/V7 còn ô nào local độc lập?

**Hiểu · Tại sao nhóm có nhiều FN hơn có thể recall tốt hơn?**

Recall cần mẫu số tổng fraud. Nhóm lớn có thể vẫn bỏ nhiều ca dù tỷ lệ tốt.

*Hỏi tiếp.* Cần xem thêm precision theo nhóm không?

**Dự án · Model tốt nhất là gì?**

V6 dẫn Private, V7 dẫn Public. V5 dẫn holdout trong các blend đã báo nhưng chênh nhỏ.

*Hỏi tiếp.* Nêu đúng cả hai số Kaggle.

**Phản biện · Public cao hơn Private 0.00286 của V7 nói gì?**

Hai phần dữ liệu ẩn khác nhau. Không có nhãn để tìm nguyên nhân hoặc CI cho chênh đó.

*Hỏi tiếp.* Có thể có ảnh hưởng của nhiều lượt chọn Public không?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Tính F1 của XGB mở rộng từ bốn ô.
2. Private của ML/DL và Optimized Rank chênh thế nào?
3. Vì sao không gán AUC V5 cho V7?

## J — Tổng kết

Dẫn điểm theo phiên bản, vùng, metric và phạm vi ứng viên. Bảng mạnh nhất phục vụ vấn đáp là bảng có cả ô trống hợp lý.

- [ ] Tính được FP/FN, recall và precision của run thật.
- [ ] Đọc đúng khoảng 12 submission và hai mốc cao nhất.
- [ ] Giải thích được một trường hợp đảo thứ hạng.

## Lời giải phần I

1. 2×712/(2×712+252+1.626)=1424/3302≈0.4313.
2. 0.94290−0.94245=0.00045 có lợi cho ML/DL ở Private; thứ tự holdout lại khác.
3. Hai kiến trúc khác và holdout cũ đã vào fit của full-data folds.

[Tiếp tục C2](C2_BOOTSTRAP_AND_SELECTION_BIAS.md)
