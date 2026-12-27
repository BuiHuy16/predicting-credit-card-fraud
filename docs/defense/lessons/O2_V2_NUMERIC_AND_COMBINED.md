# O2 · V2 · Numeric Extended và Combined

[Mục lục](00_INDEX.md) · [Bài trước · O1](O1_V1_DIGIT_TARGET_ENCODING.md) · [Bài sau · O3](O3_V3_RESIDUAL_AND_PRECISION.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Nếu tín hiệu chữ số xuất hiện ở amount và velocity, nó có thể có mặt ở các biến số khác hoặc chỉ hữu ích khi xét đi cùng loại giao dịch. V2 kiểm tra hai giả thuyết đó, rồi chọn một blend xác suất giữa hai nhánh mới và R6 đã đóng băng.

**Tiên quyết.** [O1](O1_V1_DIGIT_TARGET_ENCODING.md), [D4](D4_METRICS_AND_CALIBRATION.md), [E2](E2_PROBABILITY_RANK_AND_SEARCH.md). **Thời lượng ước tính.** 85 phút bắt buộc và 30 phút mở rộng.

## B — Giải thích từ nền tảng

**Numeric extended** mở digit encoding từ sáu cột V1 sang mười cột, thêm txn_count_last_24h, cvv_retry_count, customer_age và prior_disputes. **Combined** gồm nhóm extended và ba khóa ghép. Ghép nghĩa là một category mới thể hiện hai điều kiện cùng lúc. Ví dụ risk leading2 "34" và retry 2 cho key "34|2". Đây là một giá trị category, không phải phép nhân 34×2.

Nhóm kiểm tín hiệu từng cột trước để đặt giả thuyết. Điểm đơn biến cho biết mức xếp hạng khi chỉ dùng một score ứng viên; không đo giá trị bổ sung khi các biến khác đã có. Nhiều khóa ghép làm nhóm nhỏ hơn, TE dễ biến động. Giữ smoothing và dùng cây nông giúp thử nghiệm có kiểm soát.

## C — Cơ sở toán học

V2 dùng cent $r\bmod100$ và leading2 của $r=\operatorname{round}(|x|\times100)$. Với merchant risk 0.347, r=35 nên cent=35, leading2="35". Nếu retry=2 key combined là "35|2". Một mapping train giả lập có 4 hàng cùng key, 2 fraud và prior .02. TE=(2+.6)/34≈.07647. Nếu cùng prefix "35" nhưng retry=1, đây là nhóm khác.

Blend V2 $=0.40N+0.40C+0.20R6$. N là prediction XGB extended depth 3, C là prediction combined depth 2, R6 là O1. Với N=.60,C=.50,R6=.70, V2=.24+.20+.14=.58. Cả ba score phải thuộc cùng hàng trong cùng vùng đánh giá, rồi dùng công thức với mọi hàng.

### Chuyên sâu mở rộng

Thử cố định 50/50 ở screen để tránh tìm quá nhiều weight trên cùng OOF. Confirm dùng 5 fold chung và guard holdout so với R6. Lựa chọn có điều kiện trên các ứng viên đã thử, chưa phải tối ưu toàn cục. Smoothing đặc biệt ảnh hưởng các tổ hợp category hiếm.

## D — Ví dụ thực hành

Hàng A và B cùng merchant risk 0.347, A retry 2, B retry 1. Numeric extended có cùng risk cent/leading2 cho cả hai, nhưng cả retry cũng là feature riêng. Combined thêm key risk prefix×retry để trực tiếp cho estimator một thống kê theo cặp. Nếu A's group có 2 fraud/4 và B's group 0/6 với prior .02, hai giá trị lần lượt 2.6/34≈.0765 và .6/36≈.0167. Một key mới dùng .02. Vẽ bảng outer train rồi thực hiện quy tắc O1 cho cả hai key. Không tính lại mapping trên A,B khi chúng thuộc validation.

## E — Liên hệ với project

| Vòng | Thiết kế | Kết quả và quyết định |
|---|---|---|
| 7 | Audit đơn biến trong train protocol | Merchant risk AUC 0.749903, đủ gợi ý xem vai trò số nhưng khác score ensemble. |
| 8 | Screen 3-fold, thử extended và combined theo depth/thuật toán | Blend 50/50 0.949429 OOF. Combined depth 2 làm ứng viên mạnh trong screen; LightGBM không cải thiện đủ ở nhánh xét. |
| 9 | Confirm 5-fold cùng protocol, so blend và R6 | 40/40/20, OOF 0.949599, holdout 0.946724. Kaggle 0.94970/0.94702. |

Hai XGB chính giữ tối đa 1.300, LR 0.044, subsample/colsample 0.85, pos weight 2.3. Ba key ghép gồm risk×CVV retry, velocity×new merchant, amount×merchant category. CatBoost không được refit ở vòng 9. So V1 0.945997 holdout, tăng khoảng 0.000727. Chưa đo được phần lợi ích riêng của mỗi key. [Ledger 27 vòng](../../../experiments/comparison/final_results.csv) · [Config V2](../../../experiments/deep_optimization/optimal_v2/config.yaml) · [Research log V2](../../../experiments/deep_optimization/optimal_v2/research_and_log.md) · [Manifest V2](../../../experiments/deep_optimization/optimal_v2/final_manifest.json)

## F — Phân tích source code

**key_features.** Nối strings với dấu phân cách để tạo key. Ba phép ghép khác nhau trước khi đưa vào encode. [src/training/optimal_v2.py](../../../src/training/optimal_v2.py)

```python
keys["risk_digit_x_cvv"]=risk+"|"+cvv
keys["velocity_digit_x_new_merchant"]=velocity+"|"+new
keys["amount_digit_x_category"]=amount+"|"+category
```


**encode.** Tạo train_keys và valid_keys theo cùng hàm, nhớ chỉ train có y. Inner 5 fold tạo encodings cho train, prior tính từ train. [src/training/optimal_v2.py](../../../src/training/optimal_v2.py)

```python
def encode(train,y,valid,variant):
    train_keys=key_features(train,variant)
    valid_keys=key_features(valid,variant)
    a=train.copy(); b=valid.copy(); maps={}
    inner=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    prior=float(y.mean())
```

## G — Sai lầm thường gặp

Không so AUC 0.749903 audit với AUC 0.949599 như hai model ensemble. Combined không chỉ gồm interactions; nó chứa numeric_extended. Trọng số xác suất ở V2 áp trước khi dùng rank ở V4 trở đi.

## H — Câu hỏi vấn đáp

**Cơ bản · Extended thêm cột nào?**

Txn count, CVV retry, customer age và prior disputes trên nhóm sáu cột.

*Hỏi tiếp.* Cent và last2 còn tạo hai bản không?

**Hiểu · Tại sao ký tự phân cách quan trọng?**

Hai cặp khác nhau có thể thành cùng chuỗi nếu nối mơ hồ.

*Hỏi tiếp.* Key 12|3 khác 1|23 thế nào?

**Dự án · 40/40/20 ghép ba gì?**

Numeric depth 3, combined depth 2 và R6.

*Hỏi tiếp.* Tính weight hiệu dụng của prior trong V2.

**Phản biện · Chênh V2 so V1 có chứng minh key ghép riêng tốt?**

Thay hai stream và hệ số; cần đối chứng từng nhánh.

*Hỏi tiếp.* Cần cùng folds và giữ ranh giới fit ở đâu?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Với N=.4,C=.7,R6=.3, tính blend.
2. Tính weight digit3 trong V2.
3. Theo dấu key amount×merchant của hàng outer validation.

## J — Tổng kết

V2 đưa nhiều feature hơn nhưng giữ protocol. Tách nhánh kết hợp feature khỏi nhánh blend prediction.

- [ ] Tạo đúng key ghép và TE giả lập.
- [ ] Kể mục tiêu vòng 7,8,9.
- [ ] Tính đúng V2 và weight hiệu dụng trước rank.

## Lời giải phần I

1. 0.16+0.28+0.06=0.50.
2. 0.20×0.30=0.06.
3. Tạo khóa từ x hàng đó, apply mapping học trên outer train, fallback prior nếu lạ.

[Tiếp tục O3](O3_V3_RESIDUAL_AND_PRECISION.md)
