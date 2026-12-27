# L1 · Perceptron, MLP và forward propagation

[Mục lục](00_INDEX.md) · [Bài trước · M5](M5_CATBOOST_AND_SELECTION.md) · [Bài sau · L2](L2_BACKPROPAGATION.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Một tổ hợp tuyến tính phản ứng giống nhau với một feature bất kể cột khác. Nếu hai tín hiệu chỉ quan trọng khi cùng xuất hiện, ta muốn có một lớp trung gian học những điều kiện khác nhau. Bài này mở MLP của repo từ một neuron đến tensor cả batch. Tự tính hai giao dịch qua từng lớp và tự kiểm shape trước khi chuyển sang backprop.

**Tiên quyết.** [F1](F1_VECTOR_MATRIX_LOGIT_GRADIENT.md), [F2](F2_PROBABILITY_AND_LOSS.md), [D3](D3_PREPROCESSING_AND_ENCODING.md), [M1](M1_LOGISTIC_REGRESSION.md). **Thời lượng ước tính.** 110 phút bắt buộc và 40 phút mở rộng.

## B — Giải thích từ nền tảng

Một **perceptron** cổ điển dùng tổng có trọng số rồi hàm bước để cho nhãn. **Neuron** trong mạng hiện đại cũng tính tổng, nhưng có thể dùng đầu ra liên tục để còn thông tin học. **Linear** tạo tổng trọng số và bias. **Activation** xử lý đầu ra. ReLU giữ phần dương và chặn phần âm về 0, nên hai vùng theo hai chế độ khác nhau.

Giả sử x là mức tín hiệu. Nếu lớp thứ nhất phát hiện "cao hơn mốc" bằng ReLU(x−2), lớp sau có thể dùng độ vượt mốc thay vì chỉ x. Hai lớp Linear liên tiếp mà không có activation chỉ tạo lại một phép biến đổi affine: W₂(W₁x+b₁)+b₂=(W₂W₁)x+(W₂b₁+b₂). ReLU nằm giữa mới làm phép tổng hợp thay đổi theo vùng. **Tầng ẩn** là tầng trung gian không trực tiếp xuất nhãn. Trên run MLP, mỗi tầng ẩn có Linear, ReLU rồi Dropout. Dropout làm thay đổi activation trong lúc train, bài L3 sẽ giải thích chi tiết.

## C — Cơ sở toán học

Với B hàng và 54 feature đã encode, $X\in\mathbb R^{B\times54}$, $W_1\in\mathbb R^{128\times54}$, bias 128 số. Ta tính $A_1=XW_1^\top+b_1$. $H_1=\operatorname{Dropout}(\max(0,A_1))$ có B×128. Tính tương tự $A_2=H_1W_2^\top+b_2$ với $W_2$ 64×128, rồi $Z=H_2W_3^\top+b_3$ với $W_3$ 1×64. Z có B×1. Bias được cộng riêng theo đúng cột đầu ra trên mỗi hàng. Chữ hoa thường biểu thị batch hoặc ma trận. Một phần tử A₁ tại hàng i, cột j là tổng $X_{ik}W_{1,jk}$ qua k rồi cộng $b_{1,j}$.

Số tham số một Linear là out×in+out. Tầng 54→128 có 6.912 weight và 128 bias =7.040. Tầng 128→64 có 8.192+64=8.256. Tầng 64→1 có 64+1=65. Tổng 15.361. ReLU và Dropout không có weight được học trong kiến trúc này.

### Chuyên sâu mở rộng

Hiểu broadcasting: bias vector [b₁,b₂] được cộng cho từng hàng của A, không phải mỗi bias cho một hàng khác. Khi B=1, shape vẫn 1×1 ở đầu ra. Dùng squeeze không chỉ định chiều có thể biến nó thành scalar và làm code ghép batches khó xử lý.

## D — Ví dụ thực hành

```mermaid
flowchart LR
    X["X · B × 54"] --> A["Linear · B × 128"]
    A --> H["ReLU → Dropout"]
    H --> C["Linear · B × 64"]
    C --> G["ReLU → Dropout"]
    G --> Z["Linear · B × 1 logit"]
    Z --> T["Train · BCEWithLogitsLoss cùng y"]
    Z --> P["Eval và predict · sigmoid → p"]
```

Mạng giả lập 2→2→1, dropout tắt để theo dõi. Tầng ẩn có w₁=(0.3,−0.4), b₁=0.1, w₂=(−0.2,0.5), b₂=−0.2. Tầng cuối có w=(2,−1), b=−0.2.

| X | Trước ReLU | Sau ReLU | Logit | Sigmoid |
|---|---|---|---:|---:|
| [2,1] | [0.3,−0.1] | [0.3,0] | 2×0.3−1×0−0.2=0.4 | ≈0.5987 |
| [1,3] | [−0.8,1.1] | [0,1.1] | 0−1.1−0.2=−1.3 | ≈0.2142 |

Forward propagation chỉ truyền giá trị xuôi. Khi thêm nhãn (1,0), loss sẽ được tính sau forward. Tập giá trị này sẽ được dùng khi học backward.

```python
from math import exp, isclose
def affine(x, w, b):
    return sum(a * v for a, v in zip(x, w)) + b
def forward(x):
    h = [max(0, affine(x, w, b))
         for w, b in [((.3, -.4), .1), ((-.2, .5), -.2)]]
    return affine(h, (2, -1), -.2)
zs = [forward((2, 1)), forward((1, 3))]
assert all(isclose(z, expected) for z, expected in zip(zs, (.4, -1.3)))
print([round(1 / (1 + exp(-z)), 4) for z in zs])
```

## E — Liên hệ với project

Run v1 có input_dim=52 do tạm loại merchant_risk_score và is_ai_generated_scam_attempt. V2 dùng 24 feature gốc, sau encoding thành 54 chiều. Config [128,64] và dropout 0.20 tạo kiến trúc trong C. Run LR 0.0005 báo parameter_count=15361, AUC 0.940281 trên holdout. Kết quả không cô lập riêng kiến trúc, vì feature, optimizer và loss cùng tham gia. [configs/dl_v2_lr0005.yaml](../../../configs/dl_v2_lr0005.yaml) · [experiments/dl/dl_mlp_seed42_tune_lr0005_v2/metrics.json](../../../experiments/dl/dl_mlp_seed42_tune_lr0005_v2/metrics.json) · [reports/main.tex](../../../reports/main.tex)

## F — Phân tích source code

**FraudMLP.__init__.** Zip nối kích thước từng cặp tầng. ReLU và Dropout gắn sau từng Linear ẩn. Linear cuối trả một đầu ra, wrapper forward còn kiểm shape B×1. [src/models/mlp.py](../../../src/models/mlp.py)

```python
dimensions = (input_dim, *hidden_dims)
layers: list[nn.Module] = []
for in_features, out_features in zip(dimensions[:-1], dimensions[1:]):
    layers.extend(
        [
            nn.Linear(in_features, out_features),
            nn.ReLU(),
            nn.Dropout(dropout),
        ]
    )
layers.append(nn.Linear(dimensions[-1], 1))
self.network = nn.Sequential(*layers)
```

## G — Sai lầm thường gặp

Ẩn 128 chiều nghĩa là mỗi hàng có 128 giá trị trung gian. Các trọng số không nhân theo chiều batch. MLP fraud chỉ cần một logit do y=0 có xác suất 1−p. Logit âm đi vào BCE bình thường, không chèn ReLU ở đầu ra.

## H — Câu hỏi vấn đáp

**Cơ bản · Tầng ẩn làm gì?**

Biến đổi đầu vào thành biểu diễn dùng tiếp cho tầng sau.

*Hỏi tiếp.* Tại sao cần activation giữa hai Linear?

**Hiểu · ReLU của −0.1 bằng bao nhiêu?**

Bằng 0, còn ReLU 0.3 giữ 0.3.

*Hỏi tiếp.* Nếu cả hai vào âm, điều gì còn lại ở logit?

**Dự án · B=4.096, input_dim=54, output shape gì?**

4.096×1, một logit mỗi giao dịch.

*Hỏi tiếp.* V1 khác input_dim do đâu?

**Phản biện · Tăng số hidden unit có chắc tốt hơn?**

Tăng khả năng biểu diễn và số tham số. Chất lượng phải so trên cùng validation.

*Hỏi tiếp.* Cách phân biệt benefit kiến trúc và feature?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Đổi bias neuron ẩn đầu tiên thành −0.4, tính logit hàng [2,1].
2. Tính parameter_count nếu v2 chỉ thêm một feature numeric.
3. Ghi shape W₃ và grad W₃.

## J — Tổng kết

Đọc mạng từ shape và giá trị một hàng. Chốt đâu là z, đâu là p, rồi dùng hai tầng minh họa để học gradient.

- [ ] Vẽ được kiến trúc 54→128→64→1 và tính 15.361 tham số.
- [ ] Chạy forward hai hàng bằng tay rồi kiểm Python.
- [ ] Chỉ đúng vị trí ReLU, Dropout và sigmoid.

## Lời giải phần I

1. A₁=−0.2, neuron hai vẫn −0.1, H=[0,0], logit −0.2.
2. Tầng đầu thêm 128 weight. Tổng 15.489.
3. Cả hai đều 1×64. L2 giải thích cách tính gradient.

[Tiếp tục L2](L2_BACKPROPAGATION.md)
