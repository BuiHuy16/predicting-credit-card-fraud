# M4 · XGBoost và LightGBM

[Mục lục](00_INDEX.md) · [Bài trước · M3](M3_GRADIENT_BOOSTING.md) · [Bài sau · M5](M5_CATBOOST_AND_SELECTION.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Hai model đều thêm cây nối tiếp. XGBoost và LightGBM khác nhau ở cách tính lợi ích của split, cách biểu diễn ứng viên và cách tăng trưởng. Bài này dùng cùng bốn hàng để tính điểm lá, rồi thực hành vì sao số lá và độ sâu ảnh hưởng khác nhau.

**Tiên quyết.** [M3](M3_GRADIENT_BOOSTING.md), [M2](M2_DECISION_TREES_AND_RANDOM_FOREST.md), [D4](D4_METRICS_AND_CALIBRATION.md). **Thời lượng ước tính.** 100 phút bắt buộc và 40 phút mở rộng.

## B — Giải thích từ nền tảng

Gradient chỉ dự báo hướng thay đổi loss. **Hessian** ở đây là đạo hàm bậc hai theo logit, biểu thị độ cong. XGBoost dùng tổng gradient và Hessian trong mỗi lá cùng phạt trọng số lá để tính giá trị tốt. LightGBM nổi bật với histogram, gom giá trị feature vào bin để cộng thống kê nhanh. Thay vì mở đều theo chiều sâu, **leaf-wise** ưu tiên tách lá hiện có mang gain lớn nhất. Nó có thể mở sâu một nhánh, nên num_leaves và điều kiện lá tối thiểu hữu ích để hạn chế quá khớp.

Cả hai dùng cây ngưỡng nên nhánh tiền xử lý cây phù hợp. CatBoost ở bài kế tiếp dùng thêm cấu trúc và chiến lược khác. Các chế độ xây cây có thể phụ thuộc config và phiên bản thư viện.

## C — Cơ sở toán học

Với logistic objective, $g_i=p_i-y_i$ và $h_i=p_i(1-p_i)$. Với một lá, đặt $G=\sum g_i, H=\sum h_i$. Xấp xỉ loss nếu cộng logit w ở lá là $Gw+\frac12(H+\lambda)w^2$ (bỏ hạng hằng). Đạo hàm bằng 0 cho $w=-G/(H+\lambda)$. Tách nút có gain minh họa:
$$
\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}\right]-\gamma.
$$
γ là phạt thêm một lá. Khi p=0.5 cho cả bốn hàng y=[0,0,1,1], nút trái có G=1, H=0.5, nút phải có G=−1, H=0.5. λ=1 và γ=0 cho gain 2/3 và hai điểm lá −2/3, +2/3. η=0.3 cho logit mới ±0.2, xác suất ≈0.4502/0.5498.

Histogram: gom các giá trị x=1,2 vào bin 0 và 3,4 vào bin 1. Mỗi bin lưu G,H, với dữ liệu trên ước lượng được split giữa hai bin chỉ từ hai cặp tổng. Binning nhanh hơn xét mọi giá trị, nhưng mất thông tin giữa hai giá trị thuộc cùng bin.

### Chuyên sâu mở rộng

Histogram còn có thể tận dụng hiệu giữa histogram của nút cha và một nút con để ra nút còn lại. Với heuristic leaf-wise, nếu hai lá có gain tốt nhất 0.3 và 0.1, hệ thống mở lá 0.3 trước. max_depth giới hạn đường đi, num_leaves giới hạn tổng lá; thay một cái không mô phỏng hoàn toàn cái kia.

## D — Ví dụ thực hành

Với x=(1,2,3,4), đã biết label ở C, thử split sau x=1. Trái G=0.5,H=0.25; phải G=−0.5,H=0.75. λ=1 cho gain 0.5×(0.25/1.25+0.25/1.75)≈0.1714, thấp hơn split 2.5. Chọn split 2.5 và tạo score lá ±2/3. Với hàng x=3.4, đi bin thứ hai, dự đoán p≈0.5498 sau lượt đầu. Nếu bị gom cả bốn hàng vào một bin, không còn ứng viên split trên x trong lượt minh họa.

```python
from math import isclose
score = lambda g, h: g * g / (h + 1)
gain = (score(1, .5) + score(-1, .5) - score(0, 1)) / 2
assert isclose(gain, 2 / 3)
assert isclose(-(-1) / (0.5 + 1), 2 / 3)
print(round(gain, 4))
```

## E — Liên hệ với project

Cấu hình Phase 1: XGB max_depth 6, subsample/colsample 0.8, LR 0.03; LGB num_leaves 63, max_depth −1 và LR 0.03. Cả hai đặt tối đa 1.000 cây theo YAML, khác default nội bộ trong builder nếu không truyền YAML. XGB cơ sở AUC 0.942850, LGB cơ sở 0.942481. Với feature mở rộng, tương ứng 0.943388 và 0.943060. Trong repo, LightGBM fit truyền callback early stopping và eval_metric="auc". Tuning cùng model, feature và split mới cho phép kiểm tra từng ảnh hưởng. [configs/ml.yaml](../../../configs/ml.yaml) · [docs/04_MODEL_EVALUATION.md](../../../docs/04_MODEL_EVALUATION.md)

## F — Phân tích source code

**MLPipeline.fit.** Validation transform được đưa vào fit để tính AUC cho callback. LGB có API callback riêng; dữ liệu fit chính vẫn là train. [src/models/ml.py](../../../src/models/ml.py)

```python
elif self.model_name == "lightgbm":
    callbacks = [
        lgb_early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)
    ]
    self.estimator.fit(
        X_train_trans,
        y_train,
        eval_set=[(X_val_trans, y_val)],
        eval_metric="auc",
        callbacks=callbacks,
    )
```

## G — Sai lầm thường gặp

Đừng nói Hessian là xác suất. Nó ở đây là p(1−p) từ đạo hàm BCE. Số lá tối đa không nói mỗi lá có bao nhiêu hàng. Không suy từ config subsample rằng mọi thư viện kích hoạt lấy mẫu giống nhau, hành vi có thể phụ thuộc tham số bổ sung.

## H — Câu hỏi vấn đáp

**Cơ bản · LightGBM lưu histogram để làm gì?**

Gộp thống kê theo bin để xét nhiều split nhanh.

*Hỏi tiếp.* Nếu hai giá trị cùng bin có tách riêng được ở lượt đó không?

**Hiểu · Tăng λ sẽ đổi điểm lá thế nào?**

Mẫu H+λ lớn hơn kéo độ lớn w về 0.

*Hỏi tiếp.* Nếu G=0 thì w bằng bao nhiêu?

**Dự án · AUC XGB mở rộng cao hơn LGB mở rộng bao nhiêu?**

0.943388−0.943060=0.000328 trên holdout theo số làm tròn.

*Hỏi tiếp.* Có thể kết luận chênh ổn định qua mẫu không?

**Phản biện · Leaf-wise có luôn tốt hơn?**

Tăng gain tức thời có thể đào sâu nhóm nhỏ; kết quả phụ thuộc dữ liệu và regularization.

*Hỏi tiếp.* Thử đối chiếu depth và min leaf size thế nào?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Tính w khi G=−2,H=3,λ=1 rồi áp η=0.1.
2. Tăng γ lên 0.7 ở split 2.5. Gain còn dương không?
3. Giải thích chênh gap của hai model có nói chắc nguyên nhân không.

## J — Tổng kết

Tách phép toán cây khỏi cài đặt thư viện và nguồn đo. Học gradient, độ cong, cách giữ độ phức tạp rồi dùng config xác minh run.

- [ ] Tự tính một split theo G,H và gamma.
- [ ] Vẽ hai lá leaf-wise và histogram.
- [ ] Truy được max cây, early stopping và metric holdout.

## Lời giải phần I

1. w=0.5, score tăng 0.05.
2. 2/3−0.7≈−0.0333.
3. Gap còn phụ thuộc feature, cách fit và split. Nó gợi kiểm tra chứ chưa xác lập nguyên nhân.

[Tiếp tục M5](M5_CATBOOST_AND_SELECTION.md)
