# C2 · Bootstrap, rò nhãn và thiên lệch chọn

[Mục lục](00_INDEX.md) · [Bài trước · C1](C1_READING_AND_COMPARING_RESULTS.md) · [Bài sau · C3](C3_EXTERNAL_VALIDITY_AND_DEFENSE.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

AUC của V5 tăng trên holdout, nhưng tăng rất nhỏ. Giảng viên có thể hỏi: mức tăng đó do mô hình hay mẫu đánh giá, và quy trình đã nhìn holdout bao nhiêu lần? Bài này tính paired bootstrap bằng ID và vẽ một thiết kế nested CV thực sự tách cả tầng base lẫn meta.

**Tiên quyết.** [D2](D2_SPLITTING_CV_AND_LEAKAGE.md), [E3](E3_CV_ENSEMBLE_AND_STACKING.md), [O5](O5_V5_STACKING_AND_STABILITY.md), [C1](C1_READING_AND_COMPARING_RESULTS.md). **Thời lượng ước tính.** 110 phút bắt buộc và 40 phút mở rộng.

## B — Giải thích từ nền tảng

**Bootstrap** lấy mẫu lại có hoàn lại từ tập đánh giá. Chọn n hàng, mỗi lượt có thể lặp hàng và bỏ hàng khác. **Stratified** lấy riêng trong từng lớp để mỗi lần có cả fraud và hợp lệ, giữ kích thước lớp. **Paired** là dùng đúng cùng mẫu ID cho A và B. Vì hai model predict cùng hàng, câu hỏi là trên mỗi mẫu đó B hơn A bao nhiêu. Nếu trộn hai samples độc lập, thay đổi thành phần đánh giá làm nhiễu đi chênh cần đo.

Điểm tốt nhất trong nhiều ứng viên có thể cao đôi chút do nhiễu, ngay cả nếu các ứng viên đều tương đương. Đây là **selection bias** khi chọn dựa vào cùng một vùng đánh giá. CI của một cặp đã chọn không tự sửa việc trước đó đã xem nhiều phiên bản. Bài E3 đã vẽ đường rò gián tiếp của stack: base model sinh feature cho meta-train có thể từng fit trên nhãn meta-validation. Tách riêng hàng khi fit meta chưa chặn đường đó.

## C — Cơ sở toán học

Với $I_b$ là mẫu chỉ số paired của lần lặp b, $\delta_b=\mathrm{AUC}(y_{I_b},p_{B,I_b})-\mathrm{AUC}(y_{I_b},p_{A,I_b})$. Trên B mẫu bootstrap, sắp các δ từ nhỏ tới lớn. Percentile 2.5% và 97.5% xấp xỉ cận dưới/trên. Ví dụ chênh minh họa [−0.02,−0.01,0,0.01,0.02]; lấy nội suy tuyến tính theo index $(B-1)q$. Với B=5, index 0.1 và 3.9 cho −0.019 và +0.019. Đây chỉ minh họa cách lấy phân vị, 5 mẫu quá ít để ước lượng đuôi.

CI holdout của repo chứa 0, nên chưa đủ dữ kiện xác lập gain dương ở mức đo đó. Trong diễn giải frequentist, tránh nói “95% xác suất gain thật nằm trong khoảng quan sát này”. Confidence level mô tả tính chất của quy trình dựng khoảng qua nhiều mẫu, dưới giả định phù hợp.

### Chuyên sâu mở rộng

Nếu các hàng phụ thuộc theo khách hàng, bootstrap theo từng hàng có thể cho khoảng quá hẹp. Khi có group ID, có thể xem bootstrap theo nhóm nếu khớp mục tiêu đánh giá. Nếu muốn đánh giá cả việc training lại và chọn cấu hình, cần resampling ngoài quy trình hoặc outer splits độc lập; CI của prediction cố định chỉ phản ánh dao động đánh giá có điều kiện.

## D — Ví dụ thực hành

Giả lập fraud A,B và âm C,D. Model X score A=.9,B=.2,C=.8,D=.1. Model Y A=.65,B=.9,C=.7,D=.1. Cả hai thắng 3/4 cặp. Nếu bootstrap chọn [A,A,C,C], X thắng hết, Y thua hết ⇒ Δ=−1. Nếu chọn [B,B,C,C], X thua hết, Y thắng hết ⇒ Δ=+1. Hai lượt chọn cùng danh sách cho cả hai, nên đo đúng sai khác trên mẫu đó. Tập nhỏ dễ cho giá trị cực đoan, không áp tần suất ví dụ vào repo.


```python
labels = {"A": 1, "B": 1, "C": 0, "D": 0}
x = {"A": .9, "B": .2, "C": .8, "D": .1}
y = {"A": .65, "B": .9, "C": .7, "D": .1}
def auc(ids, scores):
    pos = [scores[i] for i in ids if labels[i] == 1]
    neg = [scores[i] for i in ids if labels[i] == 0]
    return sum((a>b) + .5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg))
assert auc("ABCD", x) == auc("ABCD", y) == .75
assert auc("AACC", y) - auc("AACC", x) == -1
assert auc("BBCC", y) - auc("BBCC", x) == 1
```


**Vẽ nested CV cho stack.** Giữ outer [A,B] làm test của lượt này. Chỉ trong C,D,E,F, tạo inner OOF: base học E,F cho C,D, học C,D cho E,F; toàn bộ preprocessing fold-local. Dùng inner OOF đã tạo để fit meta; mọi quyết định chọn biểu diễn/weight/grid phải nằm trong outer train. Refit hoặc lấy mean base của outer train theo thiết kế đã đặt trước, tạo cột score cho A,B rồi đưa vào meta. Nhãn A,B chỉ vào metric cuối lượt. Lặp các outer folds. Nó tốn hơn dùng lại OOF cố định nhưng đánh giá đúng quy trình lựa chọn.

```mermaid
flowchart LR
    T["Outer train C,D,E,F"] --> B["Inner base fits và OOF trong outer train"]
    B --> M["Fit và chọn meta trong outer train"]
    T --> P["Base prediction cho A,B"]
    M --> S["Meta prediction cho A,B"]
    P --> S
    V["Nhãn A,B giữ riêng"] --> Q["Metric outer"]
    S --> Q
```

## E — Liên hệ với project

Artifact vòng 19 ghi 120 replicates. Holdout chênh +0.0000786738 với CI khoảng [−0.00013411,+0.00036915]; OOF chênh +0.00031893 với CI [0.00018765,0.00046718]. OOF của meta tạo từ fixed base folds nên không tương đương nested CV. Quyết định giữ cấu trúc V4 cho refit đi cùng gain holdout không chắc, dù prediction stack được xuất V5 riêng sau đó. Không nên diễn giải fraction_positive 0.725 là xác suất V5 thật sự tốt hơn. [experiments/deep_optimization/optimal_v5/round19_significance.json](../../../experiments/deep_optimization/optimal_v5/round19_significance.json) · [experiments/deep_optimization/optimal_v5/research_and_log.md](../../../experiments/deep_optimization/optimal_v5/research_and_log.md) · [docs/02_VALIDATION_PROTOCOL.md](../../../docs/02_VALIDATION_PROTOCOL.md)

## F — Phân tích source code

**boot.** Tách ID theo class, lấy mẫu có hoàn lại trong từng lớp và dùng cùng ix cho cả hai score arrays. Delta đúng chiều b trừ a; quantile tính trên phân phối delta. [src/training/optimal_v5_significance.py](../../../src/training/optimal_v5_significance.py)

```python
def boot(y, a, b, seed, reps=120):
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    deltas = np.empty(reps)
    for i in range(reps):
        ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        deltas[i] = roc_auc_score(y[ix], b[ix]) - roc_auc_score(y[ix], a[ix])
    return {"point_delta": float(roc_auc_score(y, b)-roc_auc_score(y, a)),
            "ci95_percentile": np.quantile(deltas, [0.025, .975]).tolist(),
            "fraction_positive": float(np.mean(deltas > 0)), "replicates": reps}
```

## G — Sai lầm thường gặp

Lấy bootstrap từng model riêng làm mất cặp. CI chứa 0 không chứng minh không có gain, chỉ chưa xác lập gain dương. Tăng số bootstrap không sửa leakage hoặc selection bias. Tách outer chỉ ở meta là chưa đủ.

## H — Câu hỏi vấn đáp

**Cơ bản · Paired bootstrap nghĩa là gì?**

Ở từng lần lấy mẫu, dùng cùng danh sách ID cho hai model rồi lấy chênh AUC.

*Hỏi tiếp.* Stratified thêm điều kiện gì?

**Hiểu · Vì sao giữ ID outer ngoài mọi training?**

Để nhãn outer không vào cả base scores, scaler, tuning và meta fit.

*Hỏi tiếp.* Chỉ bỏ outer khi fit meta còn đường nào?

**Dự án · Cận holdout V5 có nghĩa ra sao?**

Khoảng chứa 0 nên mức tăng còn bất định theo phép đo cặp. Team giữ V4 cho refit.

*Hỏi tiếp.* OOF CI dương có phủ định giới hạn trên không?

**Phản biện · Nếu thử 100 variants rồi chọn model cao nhất, CI có phủ đủ quá trình đó?**

CI của hai prediction fixed không lặp quy trình chọn. Cần đánh giá outer giữ riêng.

*Hỏi tiếp.* Thiết kế train/time split nếu đủ metadata?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Xem mẫu [A,B,C,C] của D, tính hai AUC.
2. Nếu meta validation E,F, chỉ một đường phụ thuộc gián tiếp.
3. Viết lại câu 'V5 hơn V4 có ý nghĩa thống kê'.

## J — Tổng kết

Đánh giá model và đánh giá quy trình chọn là hai câu hỏi. Bootstrap cho độ bất định của phép so đã định nghĩa, nested CV giúp cô lập toàn quy trình.

- [ ] Tính delta trên hai mẫu paired.
- [ ] Vẽ đầy đủ outer train/test và inner base fits.
- [ ] Giải thích CI và lý do refit V4 một cách có điều kiện.

## Lời giải phần I

1. X: A thắng C hai lần, B thua; 2/4=0.5. Y: B thắng C, A thua; 2/4=0.5, delta 0.
2. OOF A,B sinh từ base fit chứa E,F, nên nhãn E,F có thể đi vào meta-train.
3. V5 hơn khoảng 0.000079 ROC-AUC trên holdout quan sát, CI paired 95% chứa 0 nên chưa đủ bằng chứng gain dương. OOF bị giới hạn do giao thức chọn.

[Tiếp tục C3](C3_EXTERNAL_VALIDITY_AND_DEFENSE.md)
