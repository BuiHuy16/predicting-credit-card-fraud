# O4 · V4 · EBM và rank blend

[Mục lục](00_INDEX.md) · [Bài trước · O3](O3_V3_RESIDUAL_AND_PRECISION.md) · [Bài sau · O5](O5_V5_STACKING_AND_STABILITY.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Sau V3, nhóm thử một learner khác để bổ sung V2. EBM cho phép đọc đóng góp của từng cột và một số tương tác. Bạn sẽ thực hiện một lượt cập nhật hàm theo bin rồi kiểm vì sao blend được giữ dù EBM đơn lẻ tốt ở một số metric.

**Tiên quyết.** [O3](O3_V3_RESIDUAL_AND_PRECISION.md), [M3](M3_GRADIENT_BOOSTING.md), [E2](E2_PROBABILITY_RANK_AND_SEARCH.md). **Thời lượng ước tính.** 95 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

Explainable Boosting Machine là mô hình cộng trên logit. Mỗi feature có một hàm theo bin hoặc category. **Bin** gom giá trị gần nhau thành nhóm, gán chung một đóng góp. Thêm một số hàm theo cặp biến giúp biểu diễn tương tác. Khi predict, tra từng bin, cộng các hạng với intercept rồi qua sigmoid. Bạn có thể nhìn chính hàng đó nhận +0.4 ở cờ bất nhất hoặc −0.2 ở bin số tiền nào.

EBM học hàm feature tuần tự theo tinh thần boosting: điều chỉnh một phần mô hình từ lỗi còn lại, lặp lại để cải thiện. Khác cây sâu, số tương tác có giới hạn giúp việc đọc từng đóng góp có ý nghĩa hơn. Đóng góp dương là tác động trong mô hình, không chứng minh rằng sửa feature ngoài thực tế làm giảm rủi ro.

## C — Cơ sở toán học

Đặt logit $z=b+\sum_j f_j(x_j)+\sum_{(j,k)\in S}f_{jk}(x_j,x_k)$. b là intercept, S là danh sách cặp đưa vào. Với b=−3, bin risk +0.8, bin amount 0, cặp risk×auth +0.4 thì z=−1.8, p≈0.14185. Bỏ riêng hạng tương tác trong phép tính, z=−2.2, p≈0.09975. Đây là kiểm ảnh hưởng số học của term, không tương đương với refit mô hình bỏ feature.

Học minh họa với mức risk [low,low,high,high], nhãn [0,0,1,1], b=0. Residual y−p=[−.5,−.5,.5,.5]. Một lượt cập nhật chỉ trên risk, η=0.4, thêm −.2 cho low, +.2 cho high. Hàng high mới đi vào bin high và cho sigmoid(.2)≈.5498 trước các term khác. Dự án gọi thư viện InterpretML, thuật toán bên trong có bagging và cách cập nhật của thư viện; bài tính giản lược giúp hiểu cấu trúc.

### Chuyên sâu mở rộng

main bins và interaction bins có giới hạn riêng. Với hai feature mỗi cái 32 bin cho tương tác, bảng đầy đủ có thể cần tới 32×32 ô, nhiều hơn từng bảng một chiều. Outer bags, min_samples_leaf và early stopping giúp kiểm tài nguyên và độ phức tạp. Categorical/boolean được khai báo nominal trong nhánh EBM, khác preprocessing ordinal của tree pipeline cơ sở.

## D — Ví dụ thực hành

Ba giao dịch A,B,C. V2 xếp ranks [0,1,0.5], EBM [0.5,0,1] theo percentile giả lập. Rank blend 80/20 cho [0.10,0.80,0.60]. Nếu C là fraud và A,B là âm, EBM xếp C trên cả hai, blend vẫn để B trước C. Như vậy blend có thể cải thiện V2 mà kém EBM ở phép đo khác. Khi đọc bảng sau, luôn ghi mốc mà tác giả muốn cải thiện.

## E — Liên hệ với project

| Vòng | Thiết kế 5 fold và metric | Quyết định |
|---|---|---|
| 14 | EBM với precision encoding, OOF AUC 0.950001, holdout 0.946944, AP holdout 0.513976 | Giữ stream bổ sung. |
| 15 | Logistic + precision, C=0.2, OOF 0.946477, holdout 0.942321 | Không giữ cho blend V4, còn artifact để thử V5. |
| 16 | MLP + precision, OOF 0.947169, holdout 0.943955 | Tương tự, không giữ trực tiếp cho blend V4. |
| 17 | Chọn 80% rank V2 +20% rank EBM; OOF 0.949976, holdout 0.946940, AP holdout 0.511701 | Đạt guard so V2, 5/5 fold AUC dương. Kaggle 0.94978/0.94718. |

EBM chọn 128 main bins, 32 interaction bins, 8 cặp, outer_bags 2, validation_size 0.15, 3.000 rounds tối đa, early stopping 75, learning rate 0.03 theo triển khai/net config refit. Các fold ngoài giữ riêng validation, target encoding precision nằm bên trong train fold. Blend cải thiện V2, còn EBM đơn lẻ AP holdout cao hơn blend. [Ledger 27 vòng](../../../experiments/comparison/final_results.csv) · [Config V4](../../../experiments/deep_optimization/optimal_v4/config.yaml) · [Research log V4](../../../experiments/deep_optimization/optimal_v4/research_and_log.md) · [Manifest V4](../../../experiments/deep_optimization/optimal_v4/final_manifest.json)

## F — Phân tích source code

**_fit_candidate · EBM.** Dựng danh sách feature gồm số đã bổ sung và category/bool; giá trị thiếu của nhóm chuỗi có token. Code bên dưới khai báo feature_types phù hợp. [src/training/optimal_v4.py](../../../src/training/optimal_v4.py)

```python
elif name == "ebm":
    try:
        from interpret.glassbox import ExplainableBoostingClassifier
    except ImportError as error:
        raise RuntimeError(
            "The EBM experiment requires the optional interpret package."
        ) from error
    feature_names = [*numeric_features, *CATEGORICAL_FEATURES, *BINARY_FEATURES]
    train_values = train_features.loc[:, feature_names].copy()
    evaluation_values = evaluation_features.loc[:, feature_names].copy()
    for column in (*CATEGORICAL_FEATURES, *BINARY_FEATURES):
        train_values[column] = train_values[column].fillna("__MISSING__").astype(str)
```

## G — Sai lầm thường gặp

EBM cộng hàm tra bin theo từng feature, không hiểu như Logistic cộng hệ số tuyến tính trên x. Outer_bags của thư viện khác outer CV của dự án. Không nói blend thắng EBM đơn lẻ trên mọi metric.

## H — Câu hỏi vấn đáp

**Cơ bản · EBM cộng gì?**

Intercept, các đóng góp một feature và vài cặp tương tác theo bin.

*Hỏi tiếp.* Sigmoid áp khi nào?

**Hiểu · Giới hạn interaction bins làm gì?**

Hạn chế số ô của bảng cặp, trade-off độ chi tiết và tài nguyên.

*Hỏi tiếp.* Nếu tăng gấp đôi số bin của hai phía thì sao?

**Dự án · V4 lấy V2 hay V3?**

V2 và EBM, weight rank 0.8/0.2.

*Hỏi tiếp.* Nêu kết quả AP EBM đơn và blend.

**Phản biện · Giải thích được model có đồng nghĩa hiểu quan hệ nhân quả?**

Đóng góp thuộc hàm dự đoán đã học. Cần thiết kế khác để nói về tác động can thiệp.

*Hỏi tiếp.* Feature tương quan ảnh hưởng cách đọc term ra sao?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Cho z=−2+0.5−0.25+0.75. Tính p.
2. Với hai feature interaction 8×4 bins, số ô tối đa lý thuyết?
3. Diễn giải vì sao V4 được giữ dù EBM đơn AP cao hơn.

## J — Tổng kết

Hãy dùng logit từng term để giải thích EBM, dùng ledger để giải thích quyết định V4, và gọi đúng baseline comparator.

- [ ] Tính một score EBM từ các bin.
- [ ] Kể đúng vòng 14–17 và các khác biệt về metric.
- [ ] Giải thích EBM đơn không đồng nghĩa V4 blend.

## Lời giải phần I

1. z=−1, p≈0.2689.
2. 32 ô, trước các xử lý riêng của thư viện.
3. Guard đối chiếu mốc V2 và AUC/độ nhất quán fold. AP của EBM đơn là dữ kiện bổ sung, không xóa được mục tiêu chọn đã đặt.

[Tiếp tục O5](O5_V5_STACKING_AND_STABILITY.md)
