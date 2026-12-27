# L4 · Năm cấu hình MLP và mất cân bằng

[Mục lục](00_INDEX.md) · [Bài trước · L3](L3_TRAINING_LOOP_AND_CHECKPOINTS.md) · [Bài sau · L5](L5_MLP_AND_MODEL_DIVERSITY.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Thay dropout, learning rate hoặc trọng số lớp có thể làm biến đổi kết quả theo những cách khác nhau. Dùng năm run cùng holdout để tự kiểm câu nào là quan sát và câu nào mới là giả thuyết.

**Tiên quyết.** [L3](L3_TRAINING_LOOP_AND_CHECKPOINTS.md), [D4](D4_METRICS_AND_CALIBRATION.md), [D3](D3_PREPROCESSING_AND_ENCODING.md). **Thời lượng ước tính.** 100 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

Đặt một cấu hình làm mốc, đổi có chủ đích một cài đặt và giữ split. v1 tạm loại hai feature rủi ro và có input 52. v2 dùng đủ feature và có input 54. Mức tăng từ v1 đến v2 liên quan đến thay cả hai cột. Các lượt tiếp theo bắt đầu từ v2: tăng dropout có thể giảm phụ thuộc activation, giảm learning rate làm cập nhật nhỏ hơn, và thêm positive class weight tăng phạt khi bỏ qua nhãn dương. Dùng cùng metric để so câu hỏi ranking; khi dùng ngưỡng thì chỉ ra ngưỡng nào.

## C — Cơ sở toán học

Với $q=n_-/n_+$ trên train, q=550.617/9.351≈58.88. Một batch giả lập có hai hàng y=(1,0), p đều 0.5. BCE thường mỗi hàng ln2, mean ln2≈0.693. BCE weighted có hàng dương $q\ln2$, âm $\ln2$, mean $(q+1)\ln2/2$. Với q≈58.88, mean khoảng 20.75. Do metric loss khác định nghĩa, không dùng mức loss tuyệt đối để nói run weighted khớp kém hơn run thường.

Recall =TP/(TP+FN), precision =TP/(TP+FP). MLP LR 0.0005 có TP 650 và FP 234, nên recall 650/2.338≈0.2780 và precision 650/884≈0.7353. Weighted có TP 1.999, FP 17.173, recall 1.999/2.338≈0.8550 và precision 1.999/19.172≈0.1043.

### Chuyên sâu mở rộng

Nếu giả sử một bài toán lý tưởng có xác suất dương π thật tại x, tối ưu kỳ vọng weighted BCE cho p*=qπ/(qπ+1−π). Đặt đạo hàm theo p bằng 0 sẽ cho công thức này. Ví dụ π=0.1 và q=9 làm p*=0.5. Điều này minh họa vì sao cùng ngưỡng 0.50 có thể có hành vi khác khi weight đổi. Score thực tế còn phụ thuộc mô hình, dữ liệu và fit.

## D — Ví dụ thực hành

Bảng mini giả lập 10 giao dịch, hai fraud. Cấu hình A báo 1 fraud và 1 giao dịch hợp lệ, B báo cả 2 fraud và 5 giao dịch hợp lệ. A có precision 1/2 và recall 1/2. B có precision 2/7 và recall 1. Nếu nhân viên chỉ xử lý 3 cảnh báo, số 7 là vấn đề. Nếu bỏ sót fraud rất đắt, phải kiểm thêm chi phí. Hãy nêu tiêu chí trước khi chọn. Ở dự án, ranking ROC-AUC là tiêu chí chính, không suy từ bài toán ngân hàng minh họa.

## E — Liên hệ với project

| Cấu hình | Khác biệt | Epoch chọn | Holdout ROC-AUC | Holdout AP |
|---|---|---:|---:|---:|
| Baseline v1 | 52 chiều | 8 | 0.922535 | 0.425522 |
| Baseline v2 | 54 chiều | 8 | 0.940256 | 0.478447 |
| Dropout v2 | 0.30 | 8 | 0.940269 | 0.478175 |
| LR v2 | 0.0005 | 11 | 0.940281 | 0.479217 |
| Weighted v2 | pos_weight theo train | 8 | 0.939942 | 0.476999 |

LR 0.0005 được export cho MLP trial. Chênh AUC so baseline v2 ≈+0.000025 theo bảng làm tròn. Đây là lựa chọn quan sát được trong năm lượt và một split, không chứng minh ưu thế ổn định qua seed. Weighted đổi trade-off tại 0.50, không tối ưu AUC hơn. [Năm YAML cấu hình DL](../../../configs) · [experiments/evaluation/model_analysis/dl_validation_threshold_metrics.csv](../../../experiments/evaluation/model_analysis/dl_validation_threshold_metrics.csv) · [experiments/comparison/dl_tuned_v2_trial_submission_manifest.json](../../../experiments/comparison/dl_tuned_v2_trial_submission_manifest.json)

## F — Phân tích source code

**make_criterion.** Đếm nhãn dương và âm trong targets do train_baseline truyền, từ chối tập thiếu một lớp, rồi tạo weight_tensor cho BCE. [src/training/train_dl.py](../../../src/training/train_dl.py)

```python
positive_count = int(np.count_nonzero(labels == 1))
negative_count = int(np.count_nonzero(labels == 0))
if positive_count == 0 or negative_count == 0:
    raise ValueError("pos_weight requires both target classes in the training partition.")

pos_weight = negative_count / positive_count
weight_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=device)
return nn.BCEWithLogitsLoss(pos_weight=weight_tensor), pos_weight
```

## G — Sai lầm thường gặp

Không gọi tăng recall là tăng chất lượng mọi mặt. Không xem chênh 0.000025 là có ý nghĩa thống kê nếu chưa có kiểm tra phù hợp. Không gán tăng từ v1 đến v2 cho riêng một cột vì cả hai được đưa lại cùng lúc.

## H — Câu hỏi vấn đáp

**Cơ bản · LR v2 khác baseline v2 thế nào?**

Hạ LR từ 0.001 xuống 0.0005.

*Hỏi tiếp.* Checkpoint chọn ở epoch mấy?

**Hiểu · Weight lớp dương tác động gì?**

Nhân phần loss dương nên tăng lực sửa các ca fraud.

*Hỏi tiếp.* Có làm tăng số dòng fraud trong training không?

**Dự án · Vì sao chọn trial LR 0.0005?**

AUC holdout cao nhất trong năm run, epoch 11.

*Hỏi tiếp.* Có dám gọi tốt hơn ổn định theo seed không?

**Phản biện · Muốn chọn một model ở chi phí FP cao thì làm gì?**

So threshold trên validation theo chi phí và khả năng xử lý, báo TP/FP/FN. AUC chỉ hỗ trợ ranking.

*Hỏi tiếp.* Có nên dùng holdout đã tuning như test cuối không?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Tính số TP tăng và FP tăng từ LR sang weighted.
2. Nếu chọn theo recall tại 0.50, run nào cao nhất? Bảo lưu điều gì?
3. Thiết kế kiểm từng feature của v1.

## J — Tổng kết

Giải thích thay đổi metric bằng cùng split và phạm vi bằng chứng. Phần trọng số đặc biệt hữu ích để trả lời vì sao AUC và recall có thể đổi khác hướng.

- [ ] Nói được năm run và tiêu chí chọn.
- [ ] Tính được precision/recall từ đếm.
- [ ] Nêu giới hạn attribution và độ ổn định.

## Lời giải phần I

1. TP tăng 1.349, FP tăng 16.939.
2. Weighted, còn precision ~0.1043. Cần nêu chi phí và threshold.
3. Trên cùng protocol, ablation bốn cấu hình bỏ cả hai, chỉ thêm A, chỉ thêm B, thêm cả hai, dùng chung seed và so chênh.

[Tiếp tục L5](L5_MLP_AND_MODEL_DIVERSITY.md)
