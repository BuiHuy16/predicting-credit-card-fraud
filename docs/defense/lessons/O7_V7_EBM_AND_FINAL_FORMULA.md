# O7 · V7 · Refit EBM và công thức cuối

[Mục lục](00_INDEX.md) · [Bài trước · O6](O6_V6_FULL_DATA_REFIT.md) · [Bài sau · I1](I1_DATA_TO_METRICS.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

V7 giữ bốn nhánh XGB đã refit và làm xong phần EBM bị dừng ở V6. Bài này tính từng lớp của công thức cuối, rồi giải thích vì sao V7 dẫn Public còn V6 dẫn Private từ hai phần dữ liệu ẩn.

**Tiên quyết.** [O6](O6_V6_FULL_DATA_REFIT.md), [O4](O4_V4_EXPLAINABLE_BOOSTING_MACHINE.md), [E2](E2_PROBABILITY_RANK_AND_SEARCH.md). **Thời lượng ước tính.** 110 phút bắt buộc và 45 phút mở rộng.

## B — Giải thích từ nền tảng

Vòng 27 tách ba việc. Đầu tiên thử leave-one-out target encoding (LOO) trên giao thức cũ. Thứ hai screen các mức capacity của EBM chỉ với fold 0. Cuối cùng giữ EBM cấu hình V4 để refit trên cả nguồn train có nhãn. Giảm bộ nhớ bằng cách giữ đúng ma trận test cần dự đoán, giải phóng trung gian và dùng một worker EBM. Đây là thay đổi cách thực thi để hoàn thành, không phải lý do tự suy ra cộng điểm Kaggle.

LOO cho hàng train lấy thống kê nhóm trừ chính hàng. Khi n nhỏ, quy tắc bỏ đúng một hàng có thể làm feature train khác cách tính mapping lúc predict. Thử nghiệm cho thấy hiệu năng giảm trong bối cảnh này. LOO screen dùng XGBoost numeric extended, không phải metric của EBM full-data hay của V7 cuối.

## C — Cơ sở toán học

LOO smoothing 30 dùng $(s-y_i+30p)/(n-1+30)$ nếu support n−1 đạt 20, ngược lại về prior. Validation dùng $(s+30p)/(n+30)$ học từ fold train, với fallback khi support n<20. Ví dụ group n=21, s=3, yᵢ=1, p=.02: train encoding (2+.6)/(20+30)=.052. Hàng validation cùng key nhận (3+.6)/51≈.07059.

Đối với CSV cuối, lấy mean 5 folds mỗi nhánh XGB trước. Đặt D6,D3,N,C là digit6, digit3, numeric extended, combined. P là prior, một vector test score.
$$
P=.30XGB+.30Cat+.35LGB+.05MLP,\qquad R6=.50D6+.30D3+.20P.
$$
$$
B=.40N+.40C+.20R6,\qquad S=.80r(B)+.20r(EBM).
$$
$r(p)=\operatorname{rankdata}(p,\text{average})/n$ trên toàn vector test của stream. V6 đưa EBM V4 đã lưu vào; V7 đưa mean năm EBM refit vào. Rank thực hiện cuối, nên không thể gọi MLP có weight xác suất cuối 0.002. 0.002 chỉ là weight hiệu dụng trong B trước rank.

### Chuyên sâu mở rộng

Rank phụ thuộc tập đầy đủ. Xóa một hàng có thể đổi giá trị chuẩn hóa và score kết quả của các hàng khác. Rank của trung bình fold thường khác trung bình rank fold. Với các score ties, use average rank để ghép đúng hash CSV.

## D — Ví dụ thực hành

Giả lập cho một ID: prior streams XGB=.6, Cat=.5, LGB=.4, MLP=.8 cho P=.18+.15+.14+.04=.51. D6=.7, D3=.5 cho R6=.35+.15+.102=.602. N=.45, C=.65 cho B=.18+.26+.1204=.5604. Sau bước tính B cho mọi ID, ví dụ ba hàng có B=(.5604,.8,.2), rank B=(2/3,1,1/3). EBM V4 (.7,.2,.5) cho rank (1,1/3,2/3). Hàng đầu V6 đạt .8×2/3+.2×1≈.7333. EBM refit (.3,.5,.8) cho rank (1/3,2/3,1). Hàng đầu V7 ≈.6000. Thay đúng một stream có thể đổi thứ tự các giao dịch. Các số ở đây chỉ để tính tay.


```mermaid
flowchart LR
    ML["Prior XGB Cat LGB MLP"] --> P["Probability prior"]
    P --> R["R6 digit6 + digit3 + prior"]
    R --> B["B: numeric + combined + R6"]
    B --> X["rank B"]
    E["EBM V4 hoặc mean 5 EBM V7"] --> Y["rank EBM"]
    X --> S["0.80 rank B + 0.20 rank EBM"]
    Y --> S
```

Kiểm lại hai score của hàng đầu bằng Python thuần. Hàm rank dùng vị trí trung bình cho các giá trị hòa.

```python
from math import isclose

def percentile_rank(values):
    ranks = []
    for value in values:
        below = sum(x < value for x in values)
        tied = sum(x == value for x in values)
        ranks.append((below + (tied + 1) / 2) / len(values))
    return ranks

b_rank = percentile_rank([.5604, .8, .2])
ebm_v4 = percentile_rank([.7, .2, .5])
ebm_v7 = percentile_rank([.3, .5, .8])
assert isclose(.8 * b_rank[0] + .2 * ebm_v4[0], 11 / 15)
assert isclose(.8 * b_rank[0] + .2 * ebm_v7[0], .6)
assert percentile_rank([.5, .5, .1]) == [2.5/3, 2.5/3, 1/3]
```

## E — Liên hệ với project

LOO screen: holdout cũ 0.780965 so digit 0.946455 trong cùng phép thử. Capacity screen fold 0: EBM V4 0.948780, giảm bins 64 →0.948645, giảm tương tác 4 →0.948465, LR 0.05 →0.948691. Giữ V4 config: bins 128, interaction bins 32, 8 interactions, 2 outer bags, LR 0.03, 3.000 rounds tối đa, early stopping 75. Một lượt thử giữ thêm ma trận từng bị dừng. Bản chỉ giữ ma trận test đã hoàn thành đủ năm fold; thời gian fit gộp khoảng 488 giây theo log. V7 có **Public 0.95024** cao nhất trong 12 submission, Private 0.94738 thấp hơn V6 0.94746. Chênh lệch trái hướng, và holdout cũ tham gia refit, không dùng làm điểm độc lập. [Ledger 27 vòng](../../../experiments/comparison/final_results.csv) · [Config V7](../../../experiments/deep_optimization/optimal_v7/config.yaml) · [Research log V7](../../../experiments/deep_optimization/optimal_v7/research_and_log.md) · [Manifest V7](../../../experiments/deep_optimization/optimal_v7/final_manifest.json) · [docs/06_KAGGLE_RESULTS.md](../../../docs/06_KAGGLE_RESULTS.md)

## F — Phân tích source code

**fit_fold · giảm bộ nhớ.** Sau encode, giải phóng bảng gốc và trung gian. Giữ cột đã chọn cho train và test. EBM ở phía dưới dùng đúng feature_types và n_jobs=1. [src/training/optimal_v7.py](../../../src/training/optimal_v7.py)

```python
del train_x, test_x
extra = [c for c in a if c.startswith("digit_te_")]
names = [*NUMERIC_FEATURES, *extra, *CATEGORICAL_FEATURES, *BINARY_FEATURES]
aa = a.loc[:, names].copy()
bb = b.loc[:, names].copy()
del a, b
for column in (*CATEGORICAL_FEATURES, *BINARY_FEATURES):
    aa[column] = aa[column].fillna("__MISSING__").astype(str)
```


**rebuild · công thức score.** Thứ tự weight theo matrix prior. Mean test folds có trước đoạn này; cuối mới rank. Kết quả phải xếp đúng test IDs. [scripts/rebuild_final_submissions.py](../../../scripts/rebuild_final_submissions.py)

```python
prior = prior_matrix @ np.array([.30, .30, .35, .05])
r6 = .5 * component["digit6_xgb_d3"] + .3 * component["digit3_xgb_d3"] + .2 * prior
v2 = .4 * component["numeric_extended_xgb_d3"] + .4 * component["combined_xgb_d2"] + .2 * r6
rank = lambda p: rankdata(p, method="average") / len(p)
final = .8 * rank(v2) + .2 * rank(ebm)
```

## G — Sai lầm thường gặp

Còn prior đông lạnh ở cả V6 và V7, nên gọi V7 partial refit, không nói mọi stream đều refit. LOO và EBM capacity là screen riêng, không phải metric local của CSV. Public cao hơn không kết luận V7 dẫn ở mọi nơi.

## H — Câu hỏi vấn đáp

**Cơ bản · V7 khác V6 ở stream nào?**

EBM, từ V4 đã lưu sang mean năm EBM refit.

*Hỏi tiếp.* XGB dùng từ phiên bản nào?

**Hiểu · Tại sao chỉ rank sau probability blend B?**

Công thức giữ khoảng cách score cho tới sau khi ghép numeric/combined/R6. Rank sớm làm đổi thứ tự blend.

*Hỏi tiếp.* Tie dùng quy tắc nào?

**Dự án · Cơ chế giảm RAM gồm gì?**

Giữ test matrix, giải phóng trung gian, một worker, giữ guard.

*Hỏi tiếp.* Tại sao vẫn fit train matrix?

**Phản biện · V7 tăng Public 0.00007 thì có nên gọi tốt hơn?**

Private giảm 0.00008, không có holdout độc lập mới. Chỉ nói tốt nhất theo từng bảng score đã ghi.

*Hỏi tiếp.* Muốn đánh giá ổn định qua mẫu cần gì?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Tính weight hiệu dụng của D6 và MLP trong B.
2. Nếu EBM V7 có scores [.5,.5,.1], r của hai hàng đầu là gì?
3. Diễn giải việc V7 không có score holdout local độc lập.

## J — Tổng kết

Tự vẽ lineage từ prior và bốn nhánh XGB tới rank cuối, giải thích thay EBM và đọc Public/Private theo đúng phạm vi.

- [ ] Tính được P→R6→B→S cho bảng nhiều ID.
- [ ] Giải thích LOO, capacity screen và sửa RAM đúng phạm vi.
- [ ] Nói chính xác kết quả V6/V7 và lý do giữ cả hai.

## Lời giải phần I

1. D6=.2×.5=.10. MLP=.2×.2×.05=.002 trước rank.
2. Hai hàng hòa ở rank 2,3, trung bình 2.5; r=2.5/3.
3. ID holdout cũ xuất hiện trong fit của nhiều full-data folds. Score của phụ thí nghiệm cũ không phải phép đo của CSV cuối.

[Tiếp tục I1](I1_DATA_TO_METRICS.md)
