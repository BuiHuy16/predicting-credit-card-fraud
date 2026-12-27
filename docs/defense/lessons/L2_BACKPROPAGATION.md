# L2 · BCE, backpropagation và cập nhật Adam

[Mục lục](00_INDEX.md) · [Bài trước · L1](L1_MLP_ARCHITECTURE.md) · [Bài sau · L3](L3_TRAINING_LOOP_AND_CHECKPOINTS.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Sau forward, ta biết score sai theo hướng nào, nhưng cần đưa tín hiệu sai ngược về đúng trọng số. Bài này tính đạo hàm cho cả lớp đầu và lớp ra, rồi tách gradient khỏi cách Adam biến gradient thành bước cập nhật.

**Tiên quyết.** [L1](L1_MLP_ARCHITECTURE.md), [F1](F1_VECTOR_MATRIX_LOGIT_GRADIENT.md), [F2](F2_PROBABILITY_AND_LOSS.md). **Thời lượng ước tính.** 125 phút bắt buộc và 50 phút mở rộng.

## B — Giải thích từ nền tảng

Forward đi từ X đến z. Loss dùng z và nhãn. Backward bắt đầu từ đạo hàm loss theo z. Nếu một trọng số thay đổi z mạnh hơn, nó nhận phần tín hiệu lớn hơn. Nếu đường qua ReLU đang bị chặn, thay đổi nhỏ ở đầu vào ReLU không đổi đầu ra, nên gradient qua nhánh ấy bằng 0 tại điểm đang xét. **Gradient mask** là dãy 0/1 của điều kiện này.

PyTorch ghi lại các phép toán dùng để tạo loss và áp quy tắc dây chuyền khi gọi backward. Gradient được giữ trên tham số. Optimizer mới cập nhật trị số tham số. Trong loop có zero_grad để không trộn gradient của batch trước, trừ khi chủ động muốn cộng dồn.

## C — Cơ sở toán học

Dùng hàng [2,1] của L1, $H=(0.3,0)$, $z=0.4$, y=1. BCE≈0.513015 và $d_z=p-y\approx-0.401312$. Đạo hàm với $z=v_1h_1+v_2h_2+c$ như sau.

1. $\partial L/\partial v =d_z H=(-0.120394,0)$ và $\partial L/\partial c=d_z$. Derivative của z theo mỗi v chính là activation của nó.
2. Đạo hàm theo H bằng $d_z(2,-1)=(-0.802625,0.401312)$. ReLU đang tại (0.3,−0.1), mask (1,0). Sau nhân mask, đạo hàm theo preactivation A là (−0.802625,0).
3. Gradient của hàng đầu W₁ bằng $-0.802625(2,1)=(-1.605249,-0.802625)$, hàng thứ hai đều 0. Gradient bias tầng ẩn là (−0.802625,0). Nếu minh họa SGD η=0.1, hàng đầu của W₁ đổi thành (0.460525,−0.319738). Đồng thời phải cập nhật các bias và lớp ra bằng gradient đã tính trên bộ tham số cũ.
4. Với batch B, nếu D là gradient theo preactivation có B×k, $\partial L/\partial W=D^\top X$ có k×d. $\partial L/\partial b$ cộng D qua B hàng. Nếu D được tính từ loss mean thì hệ số 1/B đã nằm trong D. Tránh chia hai lần.

**Khép vòng một bước SGD.** Bias neuron ẩn thứ nhất tăng từ 0.1 lên 0.180262, weight lớp ra nối neuron này tăng từ 2 lên 2.012039, bias lớp ra tăng từ −0.2 lên −0.159869. Neuron thứ hai và weight nối nó giữ nguyên vì activation và gradient qua ReLU của nhánh này đều bằng 0 trên hàng đang xét. Forward với tham số mới cho preactivation thứ nhất $2(0.460525)-0.319738+0.180262\approx0.781575$. Logit mới $2.012039(0.781575)-0.159869\approx1.412691$, sigmoid ≈0.804190 và BCE $-\ln(0.804190)\approx0.217920$. Loss giảm từ 0.513015 trên hàng vừa fit. Đây là kiểm tra dấu và cách cập nhật, chưa đánh giá khả năng tổng quát.

**Adam.** Với một tham số, gradient tại bước t là gₜ. Adam giữ $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$, $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$. Ban đầu trạng thái 0, nên hiệu chỉnh bằng $1-\beta_1^t$ và $1-\beta_2^t$. Bước mới là $\theta_t=\theta_{t-1}-\eta\hat m_t/(\sqrt{\hat v_t}+\epsilon)$. ε là số nhỏ để mẫu không bằng 0. Với g₁=−0.2, β₁=0.9 và β₂=0.999, m₁=−0.02, v₁=0.00004. Hiệu chỉnh cho m̂₁=−0.2, v̂₁=0.04, nên với η=0.001 bước tăng gần 0.001. Bước SGD cùng η chỉ tăng 0.0002. Đây là minh họa một tham số ở Adam với weight decay bằng 0.

### Chuyên sâu mở rộng

Trong mạng hai tầng ẩn, gradient D ở tầng 2 nhân W₂ để về H₁, rồi nhân mask ReLU và mask/dropout scale đã sử dụng ở forward trong train. Gradient qua ReLU tại đúng 0 dùng quy ước của framework. Khi khảo sát một neuron bị tắt, nên chọn preactivation âm rõ ràng để tránh nhập nhằng biên.

## D — Ví dụ thực hành

Kiểm đạo hàm theo trọng số đầu w₁₁ bằng sai phân hai phía. Giữ các weight khác cố định. Tại w₁₁=0.3, sai phân với bước 10⁻⁵ gần bằng −1.605249. Khi thực hành, tự viết thứ tự z→H→A→W rồi điền giá trị.

```python
from math import exp, log1p, isclose
def loss(weight):
    activation = max(0, 2 * weight - 0.4 + 0.1)
    logit = 2 * activation - 0.2
    return log1p(exp(-logit))
delta = 1e-5
finite_difference = (loss(.3 + delta) - loss(.3 - delta)) / (2 * delta)
analytical = (1 / (1 + exp(-.4)) - 1) * 2 * 2
assert isclose(finite_difference, analytical, rel_tol=1e-8)
print(round(analytical, 6))
```

**Tính batch hai hàng.** Thêm hàng [1,3] của L1 với y=0. Hai activation ẩn là (0,1.1), z=−1.3 và $d_z\approx0.214165$. Hàng này góp gradient weight đầu ra (0,0.235582). Hàng [2,1] đã góp (−0.120394,0). BCE lấy mean nên gradient lớp ra của batch là (−0.060197,0.117791) và gradient bias là (−0.401312+0.214165)/2≈−0.093574. Ở neuron ẩn thứ hai, hàng [1,3] đi qua ReLU đang bật và nối ra với weight −1, nên góp $-0.214165(1,3)$ cho hàng thứ hai của ma trận gradient W₁. Lấy mean với phần đóng góp 0 của hàng kia thu được (−0.107083,−0.321248). Một neuron bị tắt trên một hàng vẫn có thể học từ hàng khác trong cùng batch.

## E — Liên hệ với project

Training dùng Adam qua model.parameters(), BCEWithLogitsLoss và target B×1. Với config LR 0.0005, weight_decay=0 và BCE không weight. Config pos_weight có gradient lớp dương nhân thêm q trước bước tổng hợp. Train tối ưu loss. Validation ROC-AUC chọn checkpoint. Giữ riêng gradient minh họa một hàng và kết quả run đã đo. [configs/dl_v2_lr0005.yaml](../../../configs/dl_v2_lr0005.yaml) · [configs/dl_v2_posweight.yaml](../../../configs/dl_v2_posweight.yaml) · [reports/main.tex](../../../reports/main.tex)

## F — Phân tích source code

**train_baseline · bước học.** Zero_grad đặt lại gradient. Forward và criterion dùng đúng logit/nhãn. Finite check chặn loss NaN/Inf. Backward tính đạo hàm và step cập nhật. [src/training/train_dl.py](../../../src/training/train_dl.py)

```python
optimizer.zero_grad(set_to_none=True)
logits = model(features)
loss = criterion(logits, target)
if not torch.isfinite(loss):
    raise RuntimeError(f"Training loss became NaN/Inf at epoch {epoch}.")
loss.backward()
optimizer.step()
```


**train_baseline · bộ tối ưu.** Trong thân train_baseline, tham số model, learning_rate và weight_decay được truyền cho Adam. Dòng tương tự ở smoke test chỉ phục vụ kiểm thử nhỏ. [src/training/train_dl.py](../../../src/training/train_dl.py)

```python
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=float(training["learning_rate"]),
    weight_decay=float(training["weight_decay"]),
)
```

## G — Sai lầm thường gặp

Backprop tính gradient, còn Adam cập nhật. Không tính đạo hàm theo weight đã update trong khi vẫn tính gradient cho batch cũ. Một unit ReLU âm có gradient 0 trên hàng đang xét, chưa chắc 0 với mọi hàng.

## H — Câu hỏi vấn đáp

**Cơ bản · Backward có đổi weight không?**

Backward tính gradient; step mới đổi weight.

*Hỏi tiếp.* Tại sao cần zero_grad?

**Hiểu · Tầng ẩn có gradient bằng 0 khi nào trong ví dụ?**

Neuron âm bị ReLU chặn, mask bằng 0.

*Hỏi tiếp.* Nếu neuron vẫn bật ở hàng khác trong batch thì sao?

**Dự án · Input loss là z hay sigmoid(z)?**

BCEWithLogitsLoss nhận z, sigmoid dùng để xuất p.

*Hỏi tiếp.* Ở evaluate, hai phép gọi ở đâu?

**Phản biện · Gradient gần 0 thì Adam có chắc hoàn toàn đứng yên?**

Adam còn trạng thái từ các bước trước. Nếu m còn khác 0, vẫn có thể cập nhật.

*Hỏi tiếp.* Weight decay trong run LR 0.0005 có tác động không?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Dùng lại hàng trên nhưng y=0, tính gradient hàng đầu của W₁.
2. Gradient H₂ của neuron ẩn thứ hai khác gradient A₂ ra sao?
3. Nếu g₁=0.5, state 0, η=0.01 và ε rất nhỏ, cập nhật hướng nào?

## J — Tổng kết

Forward lưu giá trị, backward nối đạo hàm, optimizer áp bước. Giữ shape và mask để phát hiện nhầm chiều.

- [ ] Tính được gradient cho hai lớp và bias.
- [ ] Giải thích Adam qua m, v, bias correction và η.
- [ ] Mở source, trace từ zero_grad tới step.

## Lời giải phần I

1. d_z=p≈0.598688, qua v₁=2 và x=(2,1) cho (2.394751,1.197375).
2. dH₂≈+0.401312 ở y=1. A₂ âm nên dA₂=0.
3. m̂≈0.5, sqrt(v̂)≈0.5 nên tham số giảm gần 0.01.

[Tiếp tục L3](L3_TRAINING_LOOP_AND_CHECKPOINTS.md)
