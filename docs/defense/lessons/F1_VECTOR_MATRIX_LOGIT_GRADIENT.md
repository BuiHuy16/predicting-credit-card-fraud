# F1 · Từ một giao dịch đến logit và bước cập nhật

[Mục lục](00_INDEX.md) · [Bài tiếp theo: F2](F2_PROBABILITY_AND_LOSS.md) · [Bản ôn nhanh](../01_FOUNDATIONS.md)

## A — Giới thiệu

Hãy tưởng tượng bạn giao cho một chương trình hai thông tin về một giao dịch và yêu cầu nó cho biết mức nghi ngờ. Nếu chương trình cho điểm quá thấp ở một giao dịch đã biết là gian lận, bạn sửa những con số nào trong chương trình? Tăng hay giảm chúng? Tăng bao nhiêu? Bài này xây dựng câu trả lời từ phép nhân và cộng. Đó cũng là phần toán nằm dưới `nn.Linear` và ba lệnh tính gradient trong trainer.

**Tiên quyết.** Bạn chỉ cần biết danh sách trong Python, cách nhân số âm và cách đọc dấu ngoặc. Dành khoảng 75–90 phút, phần lớn cho các phép tính ở C–D và I. Sau bài, bạn cần tự tính một logit, đọc được kích thước của batch và giải thích bằng lời từng thao tác của một bước cập nhật.

## B — Giải thích từ nền tảng

### Từ cột CSV tới một dãy số có thứ tự

Một **feature** là thông tin đưa vào mô hình, chẳng hạn số lần nhập lại CVV. Trước khi đưa vào lớp tuyến tính, các thông tin được biểu diễn bằng số. Một **vector** là dãy số có thứ tự. Nếu phần tử đầu mô tả mức tiền đã biến đổi và phần tử thứ hai mô tả số lần nhập lại CVV, vector `[2, 1]` mang ý nghĩa khác `[1, 2]`. Cùng số chiều vẫn có thể sai nếu đảo thứ tự. Các giá trị 2 và 1 trong bài là dữ liệu giả lập, bạn không cần biết cách tiền xử lý để làm phép tính.

Một **ma trận** là bảng số hình chữ nhật. Nếu gộp hai hàng giao dịch có cùng hai feature, ma trận có **shape** 2×2. Shape ghi số hàng trước và số cột sau. Một **batch** là nhóm hàng được xử lý chung trong một lượt tính. Gom batch cho phép thực hiện nhiều phép tính cùng dạng một lần. Kết quả vẫn có một dòng tương ứng với mỗi giao dịch.

### Từ dãy số tới một điểm

Xem điểm như tổng đóng góp của mỗi tín hiệu. Mỗi cột có một **trọng số**. Đổi cột đầu từ 2 sang 3 với trọng số 0.3 làm điểm tăng 0.3, nếu các cột khác giữ nguyên. **Bias** của lớp là số cộng vào điểm ngay cả khi các feature đều bằng 0. Trọng số và bias là **tham số** mà quá trình huấn luyện điều chỉnh. Việc một trọng số mang dấu âm chỉ mô tả phản ứng của điểm mô hình khi giữ các đầu vào khác cố định.

Khi điểm này được dùng làm đầu vào cho sigmoid trong mô hình phân loại nhị phân, ta gọi nó là **logit**. Logit có thể âm, dương hoặc lớn hơn 1. Sigmoid là phép biến đổi đưa nó vào khoảng (0,1) để mô hình diễn giải như xác suất ước lượng. Việc ước lượng có đáng tin trên dữ liệu mới hay không là câu hỏi đánh giá riêng. Ở các tầng bên trong mạng, đầu ra của một lớp Linear thường chỉ gọi là đầu ra tuyến tính của tầng đó. Tên logit ở đây dành cho điểm cuối dùng để dự đoán lớp.

### Tại sao cần một đại lượng chỉ hướng sửa?

**Nhãn** là kết quả đã biết trong dữ liệu huấn luyện. Ta quy ước 1 là fraud, 0 là hợp lệ. Ban đầu tham số có thể cho điểm thấp ở hàng có nhãn 1. **Loss**, hay hàm mất mát, biến độ sai theo một quy tắc cụ thể thành một số để chương trình cố giảm. Ví dụ, nếu loss thay đổi từ 0.25 xuống 0.16 sau khi sửa tham số, ta biết phép sửa giúp cho mục tiêu đó trên dữ liệu đang xét.

Thử tăng nhẹ một trọng số, giữ các trọng số khác nguyên. Nếu loss tăng, hướng giảm trọng số có triển vọng làm loss hạ quanh vị trí hiện tại. **Đạo hàm riêng** đo độ dốc theo đúng một trọng số. Gom độ dốc theo mọi tham số theo đúng thứ tự, ta được **gradient**. **Gradient Descent** là cách cập nhật tham số theo hướng ngược gradient. **Learning rate** chọn độ lớn bước đi. Một bước quá dài có thể đi qua vùng tốt. Nhiều bước liên tiếp trên các batch làm mô hình dần điều chỉnh lại các trọng số, với kết quả cuối phụ thuộc dữ liệu, loss và bộ tối ưu.

## C — Cơ sở toán học

### C1. Tính điểm và xác suất

Gọi x là vector feature, w là vector trọng số, b là bias. Với d cột đầu vào, **tích vô hướng** w·x nghĩa là nhân từng cặp cùng vị trí rồi cộng lại.

$$
z=w\cdot x+b=\sum_{j=1}^d w_j x_j+b,\qquad p=\sigma(z)=\frac{1}{1+e^{-z}}.
$$

Với x=(2,1), w=(0.3,−0.4) và b=0.1, đóng góp của cột đầu là 0.3×2=0.6, cột hai là −0.4×1=−0.4. Cộng bias cho z=0.6−0.4+0.1=0.3. Ký hiệu e là cơ số của hàm mũ, xấp xỉ 2.718. Ta có e^(−0.3)≈0.740818, vậy p≈1/1.740818≈0.574443. Tại z=0, p=0.5. Khi z tăng, e^(−z) giảm, mẫu số giảm và p tăng. Ở F2, bạn sẽ dùng lại đúng hàng này để tính loss của mô hình.

### C2. Viết một lớp nhiều đầu ra bằng ma trận

Nếu cần k đầu ra, mỗi đầu ra có d trọng số và một bias. Xếp k vector trọng số thành các hàng của W có shape k×d. Ma trận đầu vào X có shape B×d với B hàng. Phép **chuyển vị** Wᵀ đổi hàng thành cột, thành d×k. Nhân X với Wᵀ cho B×k. Mỗi phần tử là tích vô hướng giữa một hàng dữ liệu và bộ trọng số của một đầu ra. Bias là vector dài k được cộng vào từng hàng.

$$
Z=XW^\top+b,\qquad (B\times d)(d\times k)\longrightarrow B\times k.
$$

Ví dụ minh họa dùng hai giao dịch X=[[2,1],[1,3]], W=[[0.3,−0.4],[−0.2,0.5]] và b=[0.1,−0.1]. Hàng thứ hai, đầu ra số một là 0.3×1−0.4×3+0.1=−0.8. Hàng thứ hai, đầu ra số hai là −0.2×1+0.5×3−0.1=1.2. Hàng thứ nhất cho (0.3,0.0). Shape là 2×2. Ví dụ dùng hai đầu ra để tập đọc ma trận. Đầu ra cuối của mô hình fraud thực tế chỉ dài 1 trên mỗi hàng.

### C3. Tính trọn vẹn một bước Gradient Descent

Để tập trung vào độ dốc, ta chọn **một loss minh họa trên điểm thô z**. Đặt $L=\tfrac12(z-y)^2$. Trong ví dụ này muốn z tiến về mục tiêu y=1. Loss này phục vụ bài tập toán. Hàm mà MLP của dự án tối ưu nhận logit, so xác suất suy ra với nhãn bằng BCE và sẽ được giải thích ở F2.

Ở x=(2,1), với z=0.3 và y=1, sai số e_z=z−y=−0.7. Loss ban đầu L=0.5×(−0.7)²=0.245. Xét độ dốc dưới các thay đổi nhỏ.

1. Nếu z tăng thêm một lượng rất nhỏ Δz, loss thay đổi $e_z\,\Delta z + \tfrac12(\Delta z)^2$. Hạng thứ hai nhỏ nhanh hơn khi Δz về 0. Vì vậy độ dốc theo z bằng e_z=−0.7. Dấu âm nói rằng tăng z nhẹ làm loss giảm.
2. Với w₁, tăng Δw₁ làm z tăng x₁Δw₁. Vì vậy $\partial L/\partial w_1=(\partial L/\partial z)x_1=(-0.7)\times2=-1.4$. Đây là **quy tắc dây chuyền**. Tốc độ thay đổi của L theo w₁ đi qua z. Tương tự, $\partial L/\partial w_2=-0.7\times 1=-0.7$. Tăng bias một lượng nào thì z tăng đúng lượng đó, nên $\partial L/\partial b=-0.7$.
3. Gom tham số θ=(w₁,w₂,b), gradient là (−1.4,−0.7,−0.7). Với learning rate η=0.1, dùng quy tắc $\theta_{\mathrm{mới}}=\theta-\eta\,\nabla_\theta L$. Do đang trừ số âm, cả ba tham số tăng. Ta thu được w₁=0.44, w₂=−0.33, b=0.17. Tính gradient ở trạng thái cũ trước khi thay cả ba tham số.
4. Kiểm tra bằng cách chạy phép tính lần nữa. z mới =0.44×2−0.33+0.17=0.72. Loss mới là 0.5×(0.72−1)²=0.0392, nhỏ hơn 0.245. Bước này sửa được lỗi trên một hàng theo loss đã chọn. Chất lượng trên các hàng khác cần đánh giá riêng.

Khi một batch có nhiều hàng, mỗi hàng hướng tham số theo một cách. Với **loss lấy trung bình** trên B hàng, đạo hàm của loss batch cũng là trung bình đạo hàm từng hàng. Hai hàng có thể tạo gradient trái dấu, giống như hai yêu cầu sửa khác nhau. Batch giúp tổng hợp các yêu cầu đó trước khi cập nhật. Một vòng đi qua toàn bộ tập train gọi là một **epoch**.

## D — Ví dụ thực hành

**Bài chạy Python thuần.** Dự đoán trước giá trị được in cuối cùng. Chương trình chỉ lặp lại phép tính trên số giả lập ở C3, không đọc CSV và không cần cài thư viện.

```python
from math import exp

x = [2.0, 1.0]
weights = [0.3, -0.4]
bias = 0.1
target = 1.0
rate = 0.1

logit = sum(weight * value for weight, value in zip(weights, x)) + bias
probability = 1 / (1 + exp(-logit))
error = logit - target
gradient_weights = [error * value for value in x]
gradient_bias = error
new_weights = [
    weight - rate * gradient
    for weight, gradient in zip(weights, gradient_weights)
]
new_bias = bias - rate * gradient_bias
new_logit = sum(weight * value for weight, value in zip(new_weights, x)) + new_bias

print(f"logit={logit:.2f}, sigmoid={probability:.6f}")
print("weights:", [round(weight, 2) for weight in new_weights])
print(f"bias={new_bias:.2f}, new_logit={new_logit:.2f}")
print(f"loss: {0.5 * error**2:.4f} -> {0.5 * (new_logit - target)**2:.4f}")
```

Đầu ra đầu tiên là `logit=0.30, sigmoid=0.574443`. Sau cập nhật, weights là `[0.44, -0.33]`, bias 0.17, new_logit 0.72 và loss đi từ 0.2450 tới 0.0392. Thử thay η=0.4, rồi tính z trước khi chạy lại. Bạn sẽ thấy dấu gradient ban đầu vẫn đúng còn bước đi lớn làm loss tăng. Đáp án phép thử nằm ở cuối bài.

## E — Liên hệ với project

**Logistic Regression.** Sau tiền xử lý, model áp dụng trực tiếp một phép tính dạng w·x+b và diễn giải qua sigmoid. Nó làm mốc cơ sở vì ta có thể kiểm tra xem tổng đóng góp của feature đã đủ để xếp hạng tốt đến đâu. Cấu hình ML dùng solver `lbfgs`, một thuật toán tối ưu dùng thông tin đạo hàm để chọn bước. Phép trừ đơn giản trong C3 minh họa Gradient Descent. Khi trình bày, gọi đúng tên solver trong repo. Run Logistic trong bảng phân tích có ROC-AUC holdout 0.939222, là số đo xếp hạng trên tập dữ liệu giữ lại, được giải thích ở F2. Kết quả này không đo chất lượng của bài tính hai feature. [Cấu hình ML](../../../configs/ml.yaml) · [Báo cáo so sánh](../../04_MODEL_EVALUATION.md) · [Phần Logistic trong báo cáo](../../../reports/main.tex)

**MLP.** MLP là mạng gồm nhiều lớp ghép nối, lớp sau nhận đầu ra lớp trước. Bên giữa các lớp Linear, ReLU thay giá trị âm bằng 0 để mạng có thể biểu diễn quan hệ phi tuyến. Dropout bỏ ngẫu nhiên một phần activation trong lúc train, xem F3. Run LR 0.0005 dùng 54 cột số sau tiền xử lý, hai tầng ẩn 128 và 64 đầu ra, rồi một logit. Với batch đủ 4.096 hàng, shape đi từ 4.096×54 tới 4.096×128, 4.096×64 rồi 4.096×1. Trainer dùng Adam, bộ tối ưu sử dụng gradient hiện tại và thống kê gradient của các bước trước. LR 0.0005 trong file cấu hình điều khiển optimizer này. Validation ROC-AUC của checkpoint epoch 11 là 0.940281, xem cách đọc ở F3. [Cấu hình](../../../configs/dl_v2_lr0005.yaml) · [Metric run](../../../experiments/dl/dl_mlp_seed42_tune_lr0005_v2/metrics.json)

## F — Phân tích source code

**Lớp tạo logit.** Hai dòng trong `FraudMLP.__init__` tạo lớp Linear cuối với đúng một đầu ra, rồi xếp các lớp đã chuẩn bị thành chuỗi. Nếu lớp ẩn trước đó có 64 đầu ra, lớp cuối nhận B×64 và tạo B×1. Hàm `forward` kiểm tra shape này trước khi trả tensor, tức mảng số mà PyTorch dùng để tính toán. [`FraudMLP` trong src/models/mlp.py](../../../src/models/mlp.py)

```python
layers.append(nn.Linear(dimensions[-1], 1))
self.network = nn.Sequential(*layers)
```

**Một bước học trong `train_baseline`.** Các dòng dưới đây là hai đoạn nguyên văn. Giữa chúng, source kiểm tra loss có hữu hạn. `features` là B×54 ở cấu hình đang xét, `target` và `logits` là B×1, còn `loss` là một giá trị tổng hợp cho batch. Nếu gradient cũ còn trong bộ nhớ, PyTorch có thể cộng thêm gradient mới, nên trainer xóa nó trước khi tính tiếp. [`train_baseline` trong src/training/train_dl.py](../../../src/training/train_dl.py)

```python
optimizer.zero_grad(set_to_none=True)
logits = model(features)
loss = criterion(logits, target)
```

```python
loss.backward()
optimizer.step()
```

`loss.backward()` dùng quy tắc dây chuyền để tính gradient ngược qua các lớp. `optimizer.step()` mới cập nhật tham số, và ở đây là cập nhật của Adam. Bạn có thể đối chiếu bốn ý đã tính tay: tạo z, tính một loss, tìm gradient và đổi tham số. Để học sâu cách truyền đạo hàm qua sigmoid, đọc tiếp F2.

## G — Sai lầm thường gặp

| Hiểu nhầm | Cách tự phát hiện và sửa |
|---|---|
| “Vector chỉ cần đúng số phần tử.” | Giữ w rồi thử đảo x=(2,1) thành (1,2). Logit đổi từ 0.3 thành −0.4 vì mỗi trọng số đang gắn với một feature cụ thể. |
| “Logit 0.3 nghĩa là 30%.” | Tính sigmoid, kết quả khoảng 0.574. Logit nằm trên trục điểm, p nằm trên trục xác suất ước lượng. |
| “Đạo hàm âm là phải giảm trọng số.” | Đạo hàm âm cho biết tăng nhẹ trọng số sẽ hạ loss tại điểm hiện tại. Quy tắc cập nhật có dấu trừ. |
| “Batch 4.096 làm số đầu ra của một giao dịch thành 4.096.” | Shape B×1 biểu thị B giao dịch, mỗi giao dịch một logit. Số cột phụ thuộc lớp cuối. |
| “Hạ loss trên ví dụ chứng minh mô hình tốt.” | C3 chỉ kiểm chứng một bước trên hàng đang fit. F3 dành riêng cho generalization. |

## H — Câu hỏi vấn đáp

| Mức | Câu hỏi | Câu trả lời trực tiếp | Giảng viên có thể hỏi tiếp |
|---|---|---|---|
| Cơ bản | Vì sao cần bias? | Bias dịch điểm chung. Khi các feature đều bằng 0, điểm của một lớp Linear là bias. | Nếu x₁=0, gradient theo w₁ ở hàng này bằng bao nhiêu? |
| Hiểu | Vì sao trừ gradient? | Gradient chỉ hướng loss tăng nhanh cục bộ. Bước nhỏ theo hướng ngược thường làm loss hạ. | Learning rate quá lớn làm gì với ví dụ C3? |
| Dự án | Hai lệnh backward và step làm gì? | Backward tính đạo hàm của loss theo tham số. Step dùng Adam để cập nhật tham số từ gradient. | Lệnh nào ngăn việc cộng dồn gradient giữa hai batch? |
| Phản biện | Nếu hai model cho cùng thứ tự logit, giá trị cụ thể có còn quan trọng? | Với một metric xếp hạng thì thứ tự là chính. Với loss hoặc quyết định theo ngưỡng, độ lớn score có thể đổi kết quả. | Dịch tất cả logit xuống, ngưỡng 0.5 sau sigmoid sẽ phân loại khác ra sao? |

## I — Bài tập tự kiểm tra

1. Dùng w=(0.3,−0.4), b=0.1 và x=(1,3). Tính z, tính gần đúng p và giải thích dấu của z.
2. Với hàng ở C3, tính z và loss mới khi η=0.4. Thử lại η=0.0. So với loss ban đầu và giải thích hai trường hợp.
3. Batch B=3, có d=2 feature, tầng ẩn k=4 đầu ra, tầng cuối một logit. Viết shape của X, W₁, ma trận ẩn, W₂ và logit. Nếu có bias cho mỗi đầu ra, tổng số tham số của hai lớp Linear là bao nhiêu?
4. Mở trainer và chỉ ra lệnh đọc score, lệnh sinh gradient và lệnh đổi tham số. Trình bày trong 45 giây. Bạn có thể dùng mũi tên trên giấy thay vì nhớ tên từng biến.

## J — Tổng kết

**Nhớ.** Một dòng feature là vector có thứ tự, batch là nhiều dòng, lớp Linear nhân theo chiều feature và trả số đầu ra đã cấu hình. Với lớp cuối của dự án, kết quả là một logit trên mỗi dòng. Gradient cho biết hướng và độ nhạy của loss theo các tham số.

**Hiểu.** Tự giải thích lý do một gradient âm lại cho bước tăng tham số, và lý do cần kiểm tra loss sau bước dài. Đủ điều kiện sang F2 khi có thể đánh dấu ba mục dưới đây mà không xem ví dụ.

- [ ] Tính được logit, xác suất sau sigmoid và giải thích sự khác nhau.
- [ ] Tự ghi đúng shape của hai lớp Linear liên tiếp trong một batch.
- [ ] Tính một gradient nhỏ, cập nhật và gọi đúng vai trò của backward và step.

## Lời giải phần I

1. z=0.3×1−0.4×3+0.1=−0.8. p=1/(1+e^0.8)≈0.3100, dưới 0.5 vì z âm.
2. Với η=0.4, w₁=0.86, w₂=−0.12, b=0.38, nên z=1.98 và L=0.5×0.98²=0.4802 > 0.245. Với η=0, tham số giữ nguyên và L=0.245. Hướng đúng cần đi kèm độ dài bước phù hợp.
3. X có shape 3×2, W₁ là 4×2, đầu ra tầng ẩn 3×4, W₂ là 1×4, logit 3×1. Số tham số là (4×2+4)+(1×4+1)=17.
4. `model(features)` tạo logit. `criterion(logits, target)` tạo loss. `loss.backward()` tính gradient, `optimizer.step()` dùng gradient để đổi tham số. `zero_grad` chuẩn bị gradient của batch hiện tại.

[Tiếp tục F2 · Xác suất, phân phối và loss](F2_PROBABILITY_AND_LOSS.md)
