# F2 · Xác suất, phân phối và hàm mất mát

[Mục lục](00_INDEX.md) · [Bài trước: F1](F1_VECTOR_MATRIX_LOGIT_GRADIENT.md) · [Bài tiếp theo: F3](F3_GENERALIZATION.md) · [Bản ôn nhanh](../01_FOUNDATIONS.md)

## A — Giới thiệu

Giả sử hai hệ thống đều đánh dấu một giao dịch là hợp lệ. Hệ thống thứ nhất cho khả năng gian lận 0.49, hệ thống thứ hai cho 0.01. Sau đó giao dịch được xác nhận là gian lận. Cả hai có cùng một lỗi nếu chỉ nhìn nhãn dự đoán, nhưng mức tự tin của chúng khác xa. Bài này giải thích cách BCE biến sự khác biệt đó thành tín hiệu học, và vì sao ROC-AUC vẫn có thể giống nhau khi hai mô hình cho các xác suất rất khác.

**Tiên quyết.** Từ [F1](F1_VECTOR_MATRIX_LOGIT_GRADIENT.md), bạn cần tính được logit, dùng sigmoid và biết quy tắc dây chuyền. Dành 75–90 phút. Đích đến là tự tính BCE cho nhãn 0 và 1, suy ra gradient ở đầu ra sigmoid, rồi nối từng đại lượng với `criterion`, `compute_metrics` và checkpoint trong project.

## B — Giải thích từ nền tảng

### Xác suất của một hàng và tỷ lệ của cả tập

Gọi Y là nhãn chưa biết của một giao dịch. Sau khi biết giao dịch thực sự gian lận hay hợp lệ, ta ghi nhận y bằng 1 hay 0. Trước đó, **xác suất** đo mức có khả năng xảy ra của một sự kiện. Tỷ lệ fraud trong tập đã quan sát là số nhãn 1 chia tổng số hàng. Nếu 8 trong 1.000 giao dịch đã biết nhãn là fraud, tỷ lệ quan sát được là 0.008. Khi chỉ xét 20 giao dịch thỏa điều kiện A, chẳng hạn có một cờ rủi ro, 3 fraud trong 20 cho tỷ lệ 0.15 **với điều kiện A**. Mẫu 20 hàng có thể dao động khá mạnh, và A mới là điều kiện lọc, chưa phải nguyên nhân gây gian lận. Các con số ở ví dụ này là giả lập.

**Phân phối** mô tả giá trị nào xuất hiện với mức độ nào. Với nhãn 0/1, phân phối chỉ có hai khả năng. Với feature như số tiền, hãy tưởng tượng một biểu đồ chia các giá trị thành khoảng và đếm số giao dịch trong từng khoảng. Muốn tóm tắt một feature số, **trung bình** lấy tổng chia số hàng, **median** là giá trị giữa sau khi sắp thứ tự (lấy trung bình hai giá trị giữa nếu có số hàng chẵn), còn **độ lệch chuẩn** cho thấy mức phân tán quanh trung bình. Một giao dịch có số tiền rất lớn có thể kéo trung bình lên đáng kể. Median thường thay đổi ít hơn nếu chỉ tăng tiếp giá trị lớn nhất.

### Học có giám sát và ba loại đầu ra

Trong **supervised learning**, mỗi hàng train có feature x và nhãn y. **Binary classification** là trường hợp chỉ có hai nhãn. Trong ví dụ fraud, mô hình thấy các cặp (x,y) khi train, sau đó dự đoán một hàng chưa biết nhãn dựa vào x. Có ba giá trị cần đọc đúng tên.

| Đại lượng | Ví dụ | Vai trò |
|---|---:|---|
| Logit z | 0.3 | Điểm thô mô hình tính bằng các lớp đã học. |
| Xác suất ước lượng p | 0.574443 | Sau sigmoid, mô hình diễn giải đây là mức tin cho lớp fraud. |
| Nhãn dự đoán ŷ | 1 nếu ngưỡng là 0.50 | Quyết định rời rạc dựa trên p hoặc trên một score thích hợp. |

Bạn còn có thể đọc logit như **log-odds**. Odds so xác suất fraud với xác suất hợp lệ, bằng p/(1−p). Nếu p=0.8, odds=0.8/0.2=4, tức mức tin model dành cho fraud gấp bốn mức tin dành cho hợp lệ. Với sigmoid, $1-p=e^{-z}/(1+e^{-z})$, nên $p/(1-p)=e^z$. Lấy ln hai vế cho $z=\ln(p/(1-p))$. Ví dụ odds=4 cho logit $\ln(4)\approx1.386$, còn p=0.5 cho odds=1 và logit=0. Đây là lý do tên Logistic Regression thường đi cùng cụm log-odds.

Một **score** là giá trị dùng để sắp thứ hạng. Xác suất ước lượng có thể dùng làm score. Một **rank score** cũng dùng để sắp hạng nhưng giá trị 0.8 không có nghĩa là fraud với xác suất 80%. **Calibration** hỏi mức tin có khớp tần suất thực tế hay không. Ví dụ, trong các hàng nhận giá trị gần 0.2, có khoảng 20% fraud hay không? Muốn trả lời, cần nhãn ở dữ liệu dành cho đánh giá.

### Từ một dự đoán sai tới một điểm loss

Mô hình cần được sửa mạnh hơn khi nó rất chắc chắn sai. Hãy nhìn vào **xác suất model dành cho nhãn thật**. Nếu y=1, model dành p cho nhãn này. Nếu y=0, xác suất dành cho nhãn thật là 1−p. Ta muốn loss nhỏ khi số ấy gần 1 và phạt mạnh khi nó gần 0. Hàm −ln(q) đáp ứng cả hai điều. Ký hiệu ln là log tự nhiên, phép ngược của e^x. Ví dụ ln(1)=0, ln(0.5)≈−0.693 và ln(0.01)≈−4.605. Đổi dấu cho các mức phạt tương ứng 0, 0.693 và 4.605.

## C — Cơ sở toán học

### C1. Tính tỷ lệ và độ phân tán

Với N hàng, yᵢ là nhãn hàng i và n₊ là tổng số nhãn 1. Vì yᵢ chỉ nhận 0 hoặc 1, trung bình của nhãn chính là tỷ lệ dương quan sát được.

$$
\widehat P(Y=1)=\frac{n_+}{N}=\frac{\sum_{i=1}^{N}y_i}{N},
\qquad
\widehat P(Y=1\mid A)=\frac{\text{số fraud thỏa A}}{\text{số hàng thỏa A}}.
$$

Dấu mũ trên P nhắc rằng đây là ước lượng từ mẫu. Quy tắc có điều kiện chỉ tính trên nhóm A. Với ví dụ B, 3/20=0.15 và 8/1.000=0.008 có mẫu số khác nhau. So sánh tỷ lệ luôn cần nhìn cả số lượng hàng.

Với bốn giá trị minh họa [1,2,3,10], trung bình là (1+2+3+10)/4=4 còn median là (2+3)/2=2.5. Để đo độ phân tán của chính bốn giá trị này, lấy các độ lệch (−3,−2,−1,6), bình phương thành (9,4,1,36), rồi lấy trung bình 50/4=12.5. Đại lượng đó là **phương sai mô tả** của bốn giá trị. Căn bậc hai √12.5≈3.536 là độ lệch chuẩn, cùng đơn vị với dữ liệu ban đầu. Khi học suy luận thống kê, bạn có thể thấy cách chia n−1 để ước lượng phương sai tổng thể từ mẫu. Ở đây mục tiêu chỉ là mô tả bốn hàng đang có.

### C2. Tính Binary Cross-Entropy (BCE)

Gộp hai trường hợp của nhãn vào cùng một công thức. Hệ số y bật hạng thứ nhất khi nhãn bằng 1. Hệ số (1−y) bật hạng thứ hai khi nhãn bằng 0.

$$
L(y,p)=-y\ln(p)-(1-y)\ln(1-p).
$$

| Nhãn | p fraud | Xác suất dành cho nhãn thật | BCE |
|---|---:|---:|---:|
| 1 | 0.8 | 0.8 | −ln(0.8)≈0.2231 |
| 1 | 0.2 | 0.2 | −ln(0.2)≈1.6094 |
| 0 | 0.8 | 0.2 | −ln(0.2)≈1.6094 |
| 0 | 0.2 | 0.8 | −ln(0.8)≈0.2231 |

Ví dụ y=0, p=0.8. Hạng y ln(p) biến mất. Model cho nhãn hợp lệ xác suất 1−0.8=0.2, nên loss là −ln(0.2)≈1.6094. Nếu batch gồm bốn hàng của bảng và mỗi hàng có trọng số bằng nhau, loss trung bình là (0.2231+1.6094+1.6094+0.2231)/4≈0.9163. Trainer dùng loss của batch làm tín hiệu cập nhật. Nếu nhãn dương hiếm, một biến thể thêm **positive class weight** q vào hạng của lớp 1.

$$
L_q(y,p)=-q\,y\ln(p)-(1-y)\ln(1-p).
$$

Ví dụ q=10, p=0.2 và y=1 làm loss tăng từ 1.6094 lên 16.0944. Nếu y=0, loss vẫn khoảng 0.2231, vì hạng dương bị tắt. Weight điều chỉnh tầm ảnh hưởng của các hàng dương trong loss. Số hàng và nhãn trong batch không đổi.

### C3. Từ BCE về gradient theo logit

Mạng tính z trước, trong khi BCE ở C2 viết theo p. Ta cần biết thay đổi z làm đổi loss thế nào. Với $p=\sigma(z)$ và $0<p<1$, đạo hàm được tách thành hai bước.

1. Lấy đạo hàm BCE theo p. Hạng −y ln(p) cho −y/p. Hạng −(1−y) ln(1−p) cho +(1−y)/(1−p), vì đạo hàm của 1−p là −1.
2. Lấy đạo hàm sigmoid theo z. Từ $p=(1+e^{-z})^{-1}$ ta có $dp/dz=e^{-z}/(1+e^{-z})^2$. Do $1-p=e^{-z}/(1+e^{-z})$, ta viết gọn thành $p(1-p)$.
3. Nhân hai đạo hàm theo quy tắc dây chuyền. Phần −y/p nhân p(1−p) cho −y(1−p). Phần còn lại cho (1−y)p. Cộng hai hạng được −y+yp+p−yp=p−y.

$$
\frac{dL}{dz}=\left(-\frac{y}{p}+\frac{1-y}{1-p}\right)p(1-p)=p-y.
$$

Dùng cùng hàng F1, x=(2,1), w=(0.3,−0.4), b=0.1, z=0.3 và p≈0.574443. Giả sử y=1. Loss BCE là −ln(0.574443)≈0.554355. Đạo hàm theo z là −0.425557, nên ba đạo hàm theo (w₁,w₂,b) lần lượt là (−0.851115,−0.425557,−0.425557). Một bước Gradient Descent minh họa với η=0.1 cho (0.385111,−0.357444,0.142556). Khi thay vào hàng cũ, z≈0.555334, p≈0.635372 và loss giảm xuống 0.453544. Cùng x, w, b như F1 nhưng gradient khác vì ta đã đổi loss. Công thức $p-y$ ở đây áp dụng cho BCE không trọng số; với hàng dương và positive class weight q, nhân gradient của hàng đó với q.

### C4. Vì sao đưa logit vào BCEWithLogitsLoss?

Từ $p=1/(1+e^{-z})$, ta có $-\ln(p)=\ln(1+e^{-z})$. Với y=0, $-\ln(1-p)=\ln(1+e^z)$. Gộp hai trường hợp cho $L=\ln(1+e^z)-yz$. Tính trực tiếp hàm mũ của một z rất lớn có thể vượt phạm vi biểu diễn số. Ví dụ, nếu một chương trình làm tròn sigmoid của z=100 thành đúng 1 thì tính loss trường hợp y=0 theo công thức xác suất sẽ gặp ln(0). Ta có thể đưa z vào công thức tương đương dùng hàm mũ với số mũ không dương.

$$
L(y,z)=\max(z,0)-yz+\ln(1+e^{-|z|}).
$$

Nếu z≥0, tách $1+e^z=e^z(1+e^{-z})$ rồi lấy ln, cho $z+\ln(1+e^{-z})$. Nếu z<0, trị tuyệt đối thỏa $-|z|=z$, giữ nguyên $\ln(1+e^z)$. Hai trường hợp gộp lại thành công thức trên. Với z=0.3, y=1, hạng 0.3−1×0.3 triệt tiêu, còn $\ln(1+e^{-0.3})\approx0.554355$. Với z=100, y=0, loss xấp xỉ 100. Đây là lỗi rất lớn nhưng vẫn hữu hạn. `BCEWithLogitsLoss` thực hiện phép tính kết hợp theo tinh thần này. Truyền σ(z) vào vị trí logit sẽ làm loss diễn giải sai đầu vào.

## D — Ví dụ thực hành

### D1. Kiểm tra gradient bằng thay đổi nhỏ

Dự đoán trước dấu của gradient tại z=0.3 khi y=1. Sau đó kiểm tra bằng cách tính độ dốc giữa hai điểm lân cận. Đoạn Python dưới đây dùng số minh họa và chỉ cần thư viện chuẩn.

```python
from math import exp, log1p

def bce_from_logit(logit, target):
    correction = log1p(exp(-abs(logit)))
    return max(logit, 0.0) - target * logit + correction

z, y = 0.3, 1
step = 1e-5
estimate = (bce_from_logit(z + step, y) - bce_from_logit(z - step, y)) / (2 * step)
p = 1 / (1 + exp(-z))

print(f"loss={bce_from_logit(z, y):.6f}")
print(f"numerical={estimate:.6f}, formula={p - y:.6f}")
print(f"stable_loss={bce_from_logit(100, 0):.1f}")
```

Kết quả là loss 0.554355, cả hai độ dốc xấp xỉ −0.425557 và loss với z=100, y=0 xấp xỉ 100. `log1p(t)` tính ln(1+t) chính xác hơn khi t nhỏ. Sai phân quanh z cộng và trừ cùng một bước là phép kiểm thử công thức. Trainer dùng đạo hàm do PyTorch tính từ phép toán trong mạng.

### D2. Loss, thứ hạng và ngưỡng có thể kể ba câu chuyện khác nhau

Dùng bốn hàng giả lập, nhãn [1,0,1,0] và p của model A là [0.8,0.6,0.4,0.2]. Model B chia mọi score của A cho 2, cho [0.4,0.3,0.2,0.1]. Tính riêng ba câu hỏi.

- **Thứ hạng.** ROC-AUC ở đây có thể tính bằng tỷ lệ cặp fraud–hợp lệ xếp đúng thứ tự, cặp hòa được nửa điểm. Hàng 1 thắng cả hai hàng hợp lệ (hàng 2 và 4). Hàng 3 chỉ thắng hàng 4. Tổng 3/4=0.75 cho cả hai model vì chia 2 giữ thứ tự.
- **Ngưỡng.** Với quy tắc p≥0.50, A đánh dấu hàng 1 và 2, nên tìm được 1 trong 2 fraud. Đây là **recall** 0.5, tỷ lệ ca fraud thật được phát hiện. B không đánh dấu hàng nào và recall là 0.
- **Loss.** A cấp xác suất [0.8,0.4,0.4,0.8] cho các nhãn thật, B cấp [0.4,0.7,0.2,0.9]. Tính −ln cho từng phần tử rồi lấy trung bình. A ≈0.5697 còn B ≈0.7469. Thu nhỏ score có thể có lợi cho một vài hàng âm, nhưng vẫn làm loss trung bình tăng trong ví dụ này. AUC giữ nguyên vì thứ hạng giữ nguyên.

## E — Liên hệ với project

Project có 11.689 fraud trên 699.960 hàng train, tỷ lệ khoảng 1,67%. **Accuracy** đo tỷ lệ dự đoán đúng khi đã áp ngưỡng. Một hệ thống luôn báo hợp lệ đạt accuracy khoảng 98,33% trên phân bố này nhưng recall bằng 0. ROC-AUC tập trung vào việc xếp ca fraud lên cao. Project báo thêm **Average Precision (AP)**, tóm tắt precision khi tăng recall. Precision là tỷ lệ cảnh báo thật sự là fraud. Báo cáo và một số field trong repo ghi `pr_auc`, implementation dùng `average_precision_score`. Các chỉ số theo nhãn dùng ngưỡng 0.50 để đối chiếu, còn Kaggle chấm score được nộp mà không chuyển thành nhãn 0/1 ở ngưỡng đó. [Phân tích dữ liệu](../../01_DATA_ANALYSIS.md) · [Protocol](../../02_VALIDATION_PROTOCOL.md)

**Train và chọn model.** MLP LR 0.0005 dùng `BCEWithLogitsLoss` thường để cập nhật bằng Adam. Trong quá trình đánh giá, sigmoid biến logit thành p, ROC-AUC trên holdout dùng chọn checkpoint. Run này đạt ROC-AUC khoảng 0.940281 và recall khoảng 0.278 ở ngưỡng 0.50 (650/2.338 fraud). Run bật positive class weight đặt trọng số theo số âm chia số dương ở train, khoảng 550.617/9.351≈58.88. Ở cùng ngưỡng nó phát hiện 1.999 fraud và tạo 17.173 cảnh báo sai. Các số đó cho thấy cách chọn ngưỡng và mục tiêu huấn luyện tác động đến báo cáo. Chúng chưa xác định chi phí vận hành hoặc kết luận rằng một lựa chọn threshold là tối ưu. [Cấu hình thường](../../../configs/dl_v2_lr0005.yaml) · [Cấu hình có trọng số](../../../configs/dl_v2_posweight.yaml) · [Bảng đã lưu](../../../experiments/evaluation/model_analysis/dl_validation_threshold_metrics.csv)

## F — Phân tích source code

**Chọn loss trong `make_criterion`.** Nếu tắt class weighting, hàm trả loss mặc định và trọng số `None`. Nếu bật, hàm đếm hai lớp từ `targets` được trainer truyền vào từ y_train, kiểm tra cả hai lớp tồn tại rồi gắn trọng số dương. Nhãn được đưa về vector một chiều để đếm. Input của loss trong loop vẫn là hai tensor logit và nhãn B×1. [`make_criterion` trong src/training/train_dl.py](../../../src/training/train_dl.py)

```python
if not class_weighting:
    return nn.BCEWithLogitsLoss(), None
```

```python
pos_weight = negative_count / positive_count
weight_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=device)
return nn.BCEWithLogitsLoss(pos_weight=weight_tensor), pos_weight
```

**Tách loss khỏi score trong `evaluate`.** Cùng một tensor B×1 được đưa thẳng vào criterion để lấy loss, rồi qua sigmoid để thu xác suất. Hàm chuyển sang CPU, NumPy, rồi `reshape(-1)` thành B phần tử trước khi ghép kết quả của các batch. Trong hàm đánh giá, `model.eval()` đổi hành vi của dropout và `torch.inference_mode()` phục vụ tính suy luận. [`evaluate` trong src/training/train_dl.py](../../../src/training/train_dl.py)

```python
logits = model(features)
loss = criterion(logits, target)
losses.append(float(loss.item()) * features.shape[0])
probabilities.append(torch.sigmoid(logits).cpu().numpy().reshape(-1))
```

**Đọc metric.** `compute_metrics` nhận hai dãy nhãn thật và score. AUC và AP lấy trực tiếp từ score. Chỉ sau đó code mới tạo `y_pred` theo ngưỡng để tính precision, recall và F1. Thay threshold không thay đổi hai dòng đầu nếu giữ nguyên scores và nhãn. [`compute_metrics` trong src/evaluation/metrics.py](../../../src/evaluation/metrics.py)

```python
roc_auc = float(roc_auc_score(y_true_arr, y_score_arr))
pr_auc = float(average_precision_score(y_true_arr, y_score_arr))

y_pred = (y_score_arr >= threshold).astype(int)
```

## G — Sai lầm thường gặp

| Hiểu nhầm | Cách hiểu đúng |
|---|---|
| “Xác suất 0.8 chắc chắn xấp xỉ 80% trên dữ liệu mới.” | Đó là xác suất ước lượng. Tần suất quan sát ở các nhóm score cần kiểm chứng calibration. |
| “BCE phạt p cao.” | Có lợi khi p cao nếu y=1. Nếu y=0, chỉ 1−p là xác suất dành cho nhãn đúng. |
| “Chạy sigmoid trước BCEWithLogitsLoss để ra xác suất.” | Loss này nhận z và đã xử lý phần sigmoid trong phép tính. Dùng sigmoid để xuất p sau khi có logit. |
| “AUC 0.94 nghĩa là bắt 94% fraud.” | AUC đo thứ hạng, recall mới là tỷ lệ fraud được phát hiện tại một ngưỡng. |
| “Positive class weight là nhân toàn bộ loss với 58.88.” | Trọng số chỉ tác động tới hạng dương. Train và validation vẫn gồm đúng các hàng đã chia. |

## H — Câu hỏi vấn đáp

| Mức | Câu hỏi | Câu trả lời trực tiếp | Hỏi tiếp |
|---|---|---|---|
| Cơ bản | Nhãn 0 mà model dự đoán p=0.8 thì tính loss bằng số nào? | Dùng 1−p=0.2 vì đó là xác suất model đặt cho nhãn thật. BCE bằng −ln(0.2). | Đổi nhãn thành 1, loss tăng hay giảm? |
| Hiểu | Tại sao BCEWithLogitsLoss ổn định hơn tính sigmoid rồi log? | Tính gộp từ logit giúp tránh việc p bị làm tròn thành 0 hoặc 1 trước khi lấy log. | z=100, y=0 cho loss lớn hay nhỏ? |
| Dự án | Trainer tối ưu ROC-AUC bằng backprop à? | Backprop tính gradient của BCE. Sau mỗi epoch, trainer dùng ROC-AUC holdout để chọn checkpoint. | Chỉ đúng chỗ sigmoid được gọi trong `evaluate`. |
| Phản biện | AUC tốt nhưng recall 0.50 thấp có mâu thuẫn không? | AUC kiểm tra thứ tự khi quét qua các mức score. Recall 0.50 chỉ đánh giá tại một mức cắt. Hai model có thể xếp hạng giống nhau mà khác số giao dịch vượt ngưỡng. | Thay weight có thể làm FP thay đổi thế nào? |

## I — Bài tập tự kiểm tra

1. Một tập giả lập có 40 hàng, 4 fraud. Nhóm A có 5 hàng, 2 fraud. Tính tỷ lệ chung, tỷ lệ có điều kiện và giải thích vì sao không coi 40% là một dự báo chắc chắn.
2. Một batch có hai hàng, p=(0.9,0.6), y=(1,0). Tính loss từng hàng, loss trung bình, rồi tính lại khi q=5.
3. Với hàng ở C3 nhưng đổi y=0, tính $dL/dz$, ba thành phần gradient và một bước Gradient Descent với η=0.1. Logit và xác suất mới đi theo hướng nào?
4. Ở bảng D2, giữ p của B nhưng hạ ngưỡng xuống 0.20, dùng quy tắc ≥. Tính recall và precision. AUC có đổi không? Kiểm chứng trên giấy trước khi nhìn code.

## J — Tổng kết

**Nhớ.** p là xác suất model dành cho nhãn 1. BCE tính điểm phạt từ xác suất model dành cho nhãn thật. Trainer dựa trên BCE để cập nhật tham số, AUC để chọn checkpoint và một threshold để báo cáo chỉ số theo nhãn.

**Hiểu.** Cần giải thích được vì sao thay loss làm thay gradient và vì sao giữ nguyên thứ tự score chưa đảm bảo giữ giá trị xác suất. Đủ điều kiện qua F3 khi tự thực hiện được các việc sau.

- [ ] Tính đúng BCE cho hai nhãn và chỉ ra hạng nào được nhân positive class weight.
- [ ] Suy ra $dL/dz=p-y$ hoặc trình bày lại bằng lời các bước của quy tắc dây chuyền.
- [ ] Chỉ vào code phân tách logit, sigmoid, metric xếp hạng và quyết định threshold.

## Lời giải phần I

1. Tỷ lệ chung 4/40=10%. Tỷ lệ với điều kiện A là 2/5=40%. Chỉ một hàng đổi nhãn trong nhóm A đã làm tỷ lệ đổi 20 điểm phần trăm. Tỷ lệ quan sát chưa xác định chính xác xác suất của nhóm tương lai hay lý do gian lận.
2. Hàng dương −ln(0.9)≈0.105361. Hàng âm −ln(0.4)≈0.916291. Trung bình ≈0.510826. Với q=5, loss hàng dương ≈0.526803 và hàng âm giữ khoảng 0.916291, trung bình ≈0.721547.
3. $dL/dz=p-0\approx0.574443$. Gradient xấp xỉ (1.148885,0.574443,0.574443). Tham số mới ≈(0.185111,−0.457444,0.042556). Điểm z mới ≈−0.044666, p≈0.488835. Giảm p là đúng hướng vì hàng này có nhãn 0.
4. B báo hàng 1, 2 và 3. Hai trong ba cảnh báo là fraud, precision=2/3. Cả hai fraud đều được phát hiện, recall=1. AUC giữ mức 0.75 vì score và nhãn thật vẫn như cũ.

[Tiếp tục F3 · Generalization và đọc kết quả](F3_GENERALIZATION.md)
