# M1 · Logistic Regression

[Mục lục](00_INDEX.md) · [Bài trước · D4](D4_METRICS_AND_CALIBRATION.md) · [Bài sau · M2](M2_DECISION_TREES_AND_RANDOM_FOREST.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Ta cần một mốc đơn giản để xem các tín hiệu cộng lại có đủ phân biệt fraud. Logistic Regression là mô hình đưa tổng có trọng số vào sigmoid để xếp hạng các hàng. Học xong, bạn có thể tự fit một bước trên dữ liệu nhỏ, giải thích hệ số theo odds và đọc vì sao config thật dùng lbfgs.

**Tiên quyết.** [F1](F1_VECTOR_MATRIX_LOGIT_GRADIENT.md), [F2](F2_PROBABILITY_AND_LOSS.md), [D3](D3_PREPROCESSING_AND_ENCODING.md), [D4](D4_METRICS_AND_CALIBRATION.md). **Thời lượng ước tính.** 85 phút bắt buộc và 30 phút mở rộng.

## B — Giải thích từ nền tảng

Với một feature x, tăng x có thể làm khả năng fraud tăng. Nếu ta dùng p=wx+b trực tiếp, x đủ lớn có thể cho p>1. Tính điểm z rồi chuyển qua sigmoid giữ p trong (0,1). Quan hệ được gọi là tuyến tính trong **log-odds**, tức log của tỷ số p/(1−p). Với nhiều feature, mỗi cột làm điểm dịch một phần. Hệ số âm kéo điểm xuống khi cột tăng và các cột kia giữ nguyên.

Dữ liệu gồm cột số ở các thang khác nhau và category. Fit scaler/one-hot trước khi học w giúp các cột có biểu diễn số phù hợp. Hệ số của một cột đã chuẩn hóa mô tả thay đổi trên thang đã biến đổi. Nếu feature A và B thường xuất hiện cùng nhau, model có thể phân bổ ảnh hưởng giữa chúng. Lý giải hệ số như phản ứng của model, không tự suy thành nguyên nhân.

## C — Cơ sở toán học

Từ F2, $z=w^\top x+b=\ln[p/(1-p)]$. Tăng một đơn vị $x_j$ làm z tăng wⱼ, odds mới chia odds cũ bằng $e^{w_j}$. Ví dụ wⱼ=ln(2), odds từ 0.25 thành 0.50, p mới 0.50/1.50=1/3.

Fit chọn w,b giảm trung bình BCE và có thể thêm phạt L2. Với BCE không weight, gradient theo w là trung bình $(p_i-y_i)x_i$ và theo b là trung bình $(p_i-y_i)$. Nếu mục tiêu có trọng số lớp, mỗi hàng đóng góp theo weight và cách chuẩn hóa của thuật toán. Gradient là thông tin cần thiết cho solver. L-BFGS dùng thêm các thay đổi gradient ở những bước gần đây để ước lượng độ cong và chọn bước.

### Chuyên sâu mở rộng

Tương tác XOR là ví dụ cần feature bổ sung. Bốn điểm (0,0),(1,1) âm, (0,1),(1,0) dương. Một đường thẳng không tách được hai đường chéo. Thêm x₁x₂ giúp điểm z=x₁+x₂−2x₁x₂−0.5 dương đúng hai hàng XOR. Logistic có thể học trên feature phi tuyến đã tạo, dù vẫn tuyến tính theo các cột mới.

## D — Ví dụ thực hành

Dataset minh họa có x=[0,2], y=[0,1], khởi tạo w=b=0. Cả hai p=0.5. Gradient từng hàng theo w: (0.5−0)×0=0 và (0.5−1)×2=−1. Trung bình −0.5. Gradient theo b=(0.5−0.5)/2=0. Dùng η=0.2, w mới=0.1, b vẫn 0. Hàng x=2 có z=0.2, p≈0.5498. Hàng mới x=1 có z=0.1, p≈0.5250. Một bước đã xếp x=2 cao hơn x=0. Đây là tính tay SGD trên batch nhỏ, đủ làm rõ hướng học.

```python
from math import exp, isclose
xs, ys = [0, 2], [0, 1]
gradient = sum((0.5 - y) * x for x, y in zip(xs, ys)) / len(xs)
w = -0.2 * gradient
assert isclose(w, 0.1)
print(round(1 / (1 + exp(-w)), 4))
```

## E — Liên hệ với project

Run baseline Logistic đạt 0.939222 ROC-AUC, 0.473676 AP holdout trên bảng 30/11. Dùng C=1, lbfgs, max_iter 1000, bật balanced, tiền xử lý tuyến tính. C nhỏ nghĩa sức phạt mạnh hơn theo quy ước thư viện. Run là mốc so sánh với cây/MLP, không suy được hiệu quả của một cột chỉ bằng độ lớn hệ số. [configs/ml.yaml](../../../configs/ml.yaml) · [docs/04_MODEL_EVALUATION.md](../../../docs/04_MODEL_EVALUATION.md)

## F — Phân tích source code

**build_model.** Khởi tạo preprocessor, gán mặc định, bật class_weight nếu được yêu cầu, rồi overlay tham số do caller cung cấp. Đầu vào estimator là X đã transform và y. [src/models/ml.py](../../../src/models/ml.py)

```python
if model_name == "logistic_regression":
    preprocessor = make_linear_preprocessor(scale_numeric=True)
    default_params: dict[str, Any] = {
        "C": 1.0,
        "max_iter": 1000,
        "solver": "lbfgs",
        "random_state": random_seed,
    }
    if handle_imbalance:
        default_params["class_weight"] = "balanced"
    default_params.update(user_params)
    estimator = LogisticRegression(**default_params)
    return MLPipeline(
```

## G — Sai lầm thường gặp

Logit tuyến tính, còn p qua sigmoid nên phi tuyến theo feature. Class weighting có thể đổi calibration và recall. Tăng C làm phạt yếu hơn, ngược cách hiểu trực giác nếu nhầm C là λ.

## H — Câu hỏi vấn đáp

**Cơ bản · Linear score khác xác suất ở đâu?**

Score có thể bất kỳ, sigmoid biến sang p.

*Hỏi tiếp.* z âm thì p so với 0.5?

**Hiểu · Hệ số ln2 có nghĩa gì?**

Odds gấp đôi nếu cột tăng một đơn vị và giữ các cột khác.

*Hỏi tiếp.* Nếu feature đã scale, đơn vị ở đây là gì?

**Dự án · Vì sao dùng Logistic làm baseline?**

Tạo mốc cộng trọng số đơn giản trên feature đã biến đổi.

*Hỏi tiếp.* So với cây theo metric và split nào?

**Phản biện · Có thể kết luận một feature gây fraud từ hệ số không?**

Hệ số mô tả mô hình và phụ thuộc các biến khác.

*Hỏi tiếp.* Làm cách nào kiểm tra ích lợi dự báo khi bỏ feature?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Nếu x=−1 ở mô hình minh họa sau update thì p bao nhiêu?
2. Đổi η=0.4 rồi tính prediction x=2.
3. Hai feature có trọng số 1.5 và 0.1. Kết luận gì khi chúng khác thang?

## J — Tổng kết

Logistic nối phép tính F1 và BCE F2 với pipeline có thể đo. Đọc hệ số theo log-odds và nhớ phạm vi mô hình cộng.

- [ ] Tự tính một bước fit và dự đoán hàng mới.
- [ ] Giải thích C, lbfgs và class weight theo code.
- [ ] Diễn giải odds mà giữ đúng thang feature.

## Lời giải phần I

1. z=−0.1, p≈0.4750.
2. w=0.2, z=0.4, p≈0.5987.
3. Cần đọc thang và preprocessing trước khi so. Không kết luận tác động nhân quả.

[Tiếp tục M2](M2_DECISION_TREES_AND_RANDOM_FOREST.md)
