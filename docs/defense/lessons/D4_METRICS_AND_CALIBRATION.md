# D4 · Metric, ngưỡng và calibration

[Mục lục](00_INDEX.md) · [Bài trước · D3](D3_PREPROCESSING_AND_ENCODING.md) · [Bài sau · M1](M1_LOGISTIC_REGRESSION.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Cùng một model có thể xếp fraud cao nhưng chưa cảnh báo nhiều nếu đặt ngưỡng quá cao. Bạn sẽ tính hết một bảng từ score, rồi dùng số thật của XGBoost để giải thích AUC, AP, recall và calibration theo đúng câu hỏi.

**Tiên quyết.** [D3](D3_PREPROCESSING_AND_ENCODING.md), [F2](F2_PROBABILITY_AND_LOSS.md). **Thời lượng ước tính.** 100 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

Score sắp ưu tiên. **Threshold** biến ưu tiên thành hành động. Nếu score ≥t, ta đánh dấu dương. **Confusion matrix** đếm theo nhãn thật và hành động: TP là phát hiện fraud, FN là bỏ sót fraud, FP là báo nhầm giao dịch hợp lệ, TN là bỏ qua hợp lệ. Thay t khiến nhiều hoặc ít hàng được báo mà không tự thay thứ tự score.

ROC vẽ tỷ lệ phát hiện fraud (TPR) theo tỷ lệ báo nhầm trong các hàng âm (FPR). PR vẽ precision theo recall khi thay t. FPR nhỏ vẫn có thể sinh nhiều FP vì hàng âm áp đảo. Calibration hỏi giá trị cụ thể có thể dùng như xác suất hay không. Nhóm p≈0.2 có khoảng 20% fraud mới ủng hộ calibration ở vùng ấy, cần đủ dữ liệu có nhãn.

## C — Cơ sở toán học

Accuracy=(TP+TN)/N, precision=TP/(TP+FP), recall=TP/(TP+FN), FPR=FP/(FP+TN), và F1=$2TP/(2TP+FP+FN)$. F1 cao khi cả precision và recall đều ổn, không tính TN trực tiếp.

AUC có cách hiểu theo cặp. Đếm mỗi cặp fraud–hợp lệ được xếp đúng là 1, hòa là 0.5, chia tổng số cặp. AP dùng $\sum_i(R_i-R_{i-1})P_i$ với $R_i$ recall và $P_i$ precision sau mỗi mức score phân biệt. Chỉ khi có thêm ca dương thì bước recall góp diện tích. Vì vậy AP không phải diện tích hình thang nối các điểm PR.

### Chuyên sâu mở rộng

Nếu 10.000 giao dịch có 100 fraud, TPR 0.8 và FPR 0.02 cho 80 TP nhưng 198 FP, precision 80/278≈28,8%. Khi gán chi phí FN khác FP, chọn ngưỡng bằng tập validation phù hợp. Nếu score là rank, 0.8 là điểm thứ hạng. Dùng cùng số 0.8 như xác suất sẽ nhầm bài toán ra quyết định.

## D — Ví dụ thực hành

Score giảm dần (0.9,0.8,0.4,0.1), nhãn (1,0,1,0). Đọc từ trên xuống và thêm từng hàng vào tập được báo.

| Ngưỡng | TP | FP | TN | FN | Precision | Recall |
|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 1 | 1 | 1 | 1 | 1/2 | 1/2 |
| 0.40 | 2 | 1 | 1 | 0 | 2/3 | 1 |
| 0.10 | 2 | 2 | 0 | 0 | 1/2 | 1 |

Fraud đầu thắng hai âm. Fraud thứ ba thắng âm cuối và thua âm thứ hai. AUC 3/4. Precision tại hai chỗ tăng recall là 1 và 2/3, nên AP=(1+2/3)/2=5/6. Ở 0.40, accuracy 3/4 và F1=4/5. Kiểm tra phép đếm cặp bằng Python.

```python
from math import isclose

positive = [0.9, 0.4]
negative = [0.8, 0.1]
wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
auc = wins / (len(positive) * len(negative))
assert isclose(auc, 0.75)
print(auc)
```

## E — Liên hệ với project

XGBoost mở rộng trên holdout đạt ROC-AUC 0.943388, AP 0.492438. Tại 0.50 có TP=712, FP=252, FN=1.626, TN=137.402. Recall 712/(712+1.626)≈0.3045 và precision 712/964≈0.7386. Vẫn còn nhiều fraud dưới ngưỡng. Metric Kaggle chấm dự đoán liên tục trên hai phần test ẩn; 0.50 là ngưỡng báo cáo nội bộ. [experiments/evaluation/model_analysis/ml_train_validation_gap.csv](../../../experiments/evaluation/model_analysis/ml_train_validation_gap.csv) · [docs/06_KAGGLE_RESULTS.md](../../../docs/06_KAGGLE_RESULTS.md)

## F — Phân tích source code

**compute_metrics.** Hai metric đầu đọc trực tiếp dãy score. Chỉ dòng tạo y_pred chèn threshold. Các phép tính theo nhãn phía sau dùng zero_division=0. [src/evaluation/metrics.py](../../../src/evaluation/metrics.py)

```python
roc_auc = float(roc_auc_score(y_true_arr, y_score_arr))
pr_auc = float(average_precision_score(y_true_arr, y_score_arr))

y_pred = (y_score_arr >= threshold).astype(int)
prec = float(precision_score(y_true_arr, y_pred, zero_division=0))
rec = float(recall_score(y_true_arr, y_pred, zero_division=0))
f1 = float(f1_score(y_true_arr, y_pred, zero_division=0))
```

## G — Sai lầm thường gặp

Không gọi recall tại 0.50 là phần trăm xếp hạng đúng. Không áp ngưỡng trước khi xuất CSV cho metric ranking. Average precision khác AUC-PR hình thang và khác precision tại một ngưỡng. Việc đổi score đơn điệu nghiêm ngặt giữ thứ hạng, còn gom nhiều score thành một mức có thể tạo hòa.

## H — Câu hỏi vấn đáp

**Cơ bản · FP là giao dịch nào?**

Giao dịch hợp lệ bị báo fraud.

*Hỏi tiếp.* FP tăng khi hạ ngưỡng có nhất thiết xảy ra ở mọi bước?

**Hiểu · AUC giữ nguyên khi nào?**

Giữ nguyên thứ tự và các cặp hòa, như khi nhân score với hằng dương.

*Hỏi tiếp.* Recall có giữ nếu tiếp tục dùng ngưỡng cũ?

**Dự án · Nêu hai số phản ánh lợi ích và gánh nặng ở 0.50.**

XGB mở rộng tìm 712 fraud và báo nhầm 252 trên holdout.

*Hỏi tiếp.* Vì sao số FN 1.626 quan trọng?

**Phản biện · Muốn score 0.2 nghĩa là 20% fraud cần kiểm gì?**

So tần suất fraud trong nhóm score gần 0.2 trên dữ liệu phù hợp và đủ lớn.

*Hỏi tiếp.* Nếu chỉ có Public AUC thì làm được việc này không?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Tính F1 ở 0.50 và 0.40 từ bảng.
2. Đổi fraud score 0.4 thành 0.8 để hòa. Tính AUC.
3. Giảm tất cả score một nửa, giữ ngưỡng 0.50. Giải thích thay đổi.

## J — Tổng kết

Đọc metric theo mục tiêu: ranking, chi phí theo ngưỡng hay chất lượng xác suất. Giữ phạm vi split bất cứ khi nào dẫn điểm.

- [ ] Tính đúng AUC, AP và F1 trên bảng nhỏ.
- [ ] Giải thích AUC cao nhưng recall 0.50 thấp.
- [ ] Trình bày một giới hạn của score rank khi dùng như xác suất.

## Lời giải phần I

1. 0.50: 2/(2+1+1)=0.5. 0.40: 4/(4+1+0)=0.8.
2. Fraud 0.9 thắng hai. Fraud 0.8 hòa một và thắng một. AUC=3.5/4=0.875.
3. Không hàng nào được báo, recall 0. AUC và AP giữ vì thứ tự cũ không thay đổi.

[Tiếp tục M1](M1_LOGISTIC_REGRESSION.md)
