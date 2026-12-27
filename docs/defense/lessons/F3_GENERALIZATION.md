# F3 · Mô hình học được điều gì có ích trên dữ liệu mới?

[Mục lục](00_INDEX.md) · [Bài trước: F2](F2_PROBABILITY_AND_LOSS.md) · [Bản ôn nhanh của chủ đề tiếp theo: D1](../02_DATA_AND_EVALUATION.md#d1--bài-toán-kaggle-schema-và-eda)

## A — Giới thiệu

Một mô hình có thể rất giỏi trên các giao dịch nó đã thấy. Nhưng hãy hình dung hai ứng viên. Cây thứ nhất nhớ nhiều nhóm rất nhỏ và đạt điểm train gần 1. Cây thứ hai khớp dữ liệu train ít hơn, nhưng xếp đúng nhiều ca gian lận hơn trên dữ liệu giữ lại. Nếu bạn chọn cây chỉ dựa vào điểm train, bạn bỏ mất thông tin quan trọng nhất cho mục tiêu dự đoán giao dịch mới.

**Tiên quyết.** Biết tham số, gradient và loss ở [F1](F1_VECTOR_MATRIX_LOGIT_GRADIENT.md), cách đọc xác suất và ROC-AUC ở [F2](F2_PROBABILITY_AND_LOSS.md). Dành 75–90 phút. Qua bài này, bạn cần tự đọc train–validation gap, phân biệt underfitting và overfitting, giải thích các cách hạn chế độ phức tạp và chỉ đúng logic early stopping của trainer MLP.

## B — Giải thích từ nền tảng

### Bài kiểm tra cần khác các câu đã luyện

**Generalization**, hay khả năng tổng quát hóa, là mức mô hình phát huy được điều đã học trên dữ liệu chưa dùng để khớp tham số. Ví dụ, một quy tắc dựa vào vài dấu hiệu giao dịch có thể áp dụng lại cho nhiều hàng mới. Quy tắc dựa vào một tổ hợp ngẫu nhiên chỉ xuất hiện một lần lúc train có thể làm điểm train đẹp, nhưng ít ích lợi khi tổ hợp đó biến mất.

Trong thử nghiệm cơ sở, có ba vai trò dữ liệu.

1. **Train** cung cấp các hàng và nhãn để học tham số. Các thống kê tiền xử lý cần học, chẳng hạn giá trị trung bình để chuẩn hóa, cũng chỉ được ước lượng từ phần train tương ứng.
2. **Validation**, còn gọi là holdout khi được giữ lại theo một lần chia, cung cấp các hàng để chọn cấu hình hoặc chọn epoch. Các nhãn này có ảnh hưởng gián tiếp đến lựa chọn model thông qua metric. Dùng đi dùng lại cùng holdout cho rất nhiều quyết định có thể làm điểm cuối lạc quan.
3. **Test** dành cho đánh giá sau khi chọn phương án. Với Kaggle, nhãn test được giữ kín và nhóm nhận điểm do cuộc thi tính. Score trên các phần test của cuộc thi vẫn phản ánh dữ liệu cuộc thi. Muốn kết luận hiệu quả trong ngân hàng, còn cần dữ liệu phù hợp về thời gian, khách hàng và quy trình vận hành.

### Hai kiểu học chưa đạt

Hãy tưởng tượng bạn vẽ đường chia ca gian lận và ca hợp lệ trên hai trục đặc trưng. Đường quá đơn giản có thể bỏ qua một vùng rủi ro tồn tại thật. Đường uốn quanh từng chấm train có thể ôm những điểm tình cờ. **Underfitting** là mô hình chưa nắm được cấu trúc quan trọng, thường thấy khi cả train và validation đều yếu so với một mốc hợp lý. **Overfitting** là quá trình học bắt cả phần nhiễu hoặc chi tiết riêng của tập train đến mức chất lượng trên dữ liệu giữ lại suy giảm.

Hai mô hình có thể có gap giống nhau nhưng chất lượng khác nhau. Nếu cả hai cùng chênh 0.01 giữa train và validation, một model đạt 0.94 trên validation vẫn xếp hạng tốt hơn model đạt 0.75 trên cùng mẫu. Ngược lại, gap dương lớn là lý do kiểm tra cách đo, split và độ phức tạp. Một gap đơn lẻ chưa cho biết nguyên nhân. Khác biệt nhóm giao dịch hoặc cách tính score train và validation cũng ảnh hưởng. Đánh giá qua nhiều epoch hoặc nhiều split phù hợp cho thêm bằng chứng.

### Độ linh hoạt, bias và variance

**Bias** trong cụm bias–variance là sai lệch có hệ thống của quy trình học. Nếu huấn luyện lại nhiều lần trên những mẫu tương tự mà trung bình dự đoán của một giao dịch luôn thấp hơn mức đúng, quy trình có bias cho giao dịch đó. Từ “bias” ở đây khác tên b, hệ số chặn của một lớp Linear.

**Variance** là mức dự đoán của quy trình thay đổi khi mẫu dùng để train thay đổi. Bạn có thể hình dung ba cây fit trên ba mẫu hơi khác nhau. Nếu một giao dịch nhận scores rất khác giữa các cây, variance theo mẫu học có thể cao. Thêm độ linh hoạt thường giúp mô hình khớp cấu trúc phức tạp hơn, nhưng cũng có thể làm nó nhạy hơn với nhiễu trong mẫu. Khả năng tổng quát hóa phụ thuộc cả cấu trúc thật, dữ liệu sẵn có và cách huấn luyện.

### Nhóm thay đổi tham số nào và đặt cấu hình nào?

Tham số như trọng số, bias của MLP hay điểm ở lá của cây được học khi fit. **Hyperparameter** như độ sâu tối đa, cỡ batch và learning rate điều khiển lớp mô hình hoặc quá trình học. Chọn hyperparameter theo validation là một quyết định thực nghiệm. Để diễn giải công bằng, cần biết hai run có dùng cùng split, metric và tập feature hay không, và bao nhiêu lựa chọn đã được thử.

## C — Cơ sở toán học

### C1. Tính train–validation gap

Gọi $M_{\mathrm{train}}$ và $M_{\mathrm{val}}$ là cùng một metric càng lớn càng tốt, đo trên hai tập. Trong project, báo cáo gap cho ROC-AUC và AP theo phép trừ sau.

$$
\Delta_{\mathrm{gap}}=M_{\mathrm{train}}-M_{\mathrm{val}}.
$$

Ví dụ giả lập, model A đạt AUC train 0.99 và validation 0.91. Gap là 0.08. Model B đạt 0.95 và 0.93, gap 0.02. Nếu mục tiêu là xếp hạng validation trên cùng hàng và protocol, B đang dẫn 0.02. Gap đóng vai trò dấu hiệu để hỏi thêm. Với loss, đại lượng càng nhỏ càng tốt. Hãy đọc cả hai trị số hoặc ghi rõ thứ tự phép trừ để tránh áp cách diễn giải của AUC lên loss.

### C2. Tính bias² và variance qua ba lần học giả lập

Tại một điểm x cố định, giả sử xác suất fraud thật là $p_*=0.6$. Đây là thông tin giả định để làm toán. Ba mô hình được học từ ba mẫu khác nhau, mỗi mô hình có xác suất xảy ra như nhau trong thí nghiệm giả lập, trả p lần lượt 0.3, 0.5, 0.7. Trung bình dự đoán $\bar p=(0.3+0.5+0.7)/3=0.5$. **Bias** là $\bar p-p_*=0.5-0.6=-0.1$, nên bias²=0.01. **Variance** lấy độ lệch quanh trung bình dự đoán, không lấy quanh p*.

$$
\operatorname{Var}(p)=\frac{(0.3-0.5)^2+(0.5-0.5)^2+(0.7-0.5)^2}{3}
                     =\frac{0.04+0+0.04}{3}\approx0.026667.
$$

Thử đo mean squared error đối với p* bằng cách so từng dự đoán với 0.6. Ba sai số bình phương là 0.09, 0.01 và 0.01, trung bình ≈0.036667. Số này đúng bằng bias²+variance. Để hiểu vì sao, viết $p-p_*=(p-\bar p)+(\bar p-p_*)$ rồi bình phương. Trung bình của $(p-\bar p)$ bằng 0, nên hạng chéo biến mất. Nếu so dự đoán với **nhãn 0/1 ngẫu nhiên** tại x, phân rã squared error còn thêm phương sai của nhãn tại x, bằng $p_*(1-p_*)=0.24$ trong ví dụ, với giả định nhãn mới độc lập với mẫu huấn luyện khi đã biết x. Ngay cả biết đúng p*=0.6 vẫn có các hàng mang y=0. Đó là ý nghĩa của phần nhiễu không thể dự báo từ thông tin đang có. Phép phân rã này dành cho sai số bình phương. Repo không tính bias² và variance bằng cách lấy gap AUC.

### C3. Regularization đổi mục tiêu học ra sao?

Một cách giới hạn độ linh hoạt là thêm chi phí khi trọng số quá lớn. Hình thức **L2** minh họa bên dưới cộng một hạng vào loss dữ liệu. λ≥0 là cường độ phạt và $w_j$ là trọng số j. Với ví dụ đơn giản, không phạt bias.

$$
J(w)=L_{\mathrm{data}}(w)+\lambda\sum_j w_j^2,\qquad
\frac{\partial J}{\partial w_j}=\frac{\partial L_{\mathrm{data}}}{\partial w_j}+2\lambda w_j.
$$

Giả sử λ=0.1. Mô hình A có hai trọng số (2,1) và loss dữ liệu 0.20. Tiền phạt là 0.1×(4+1)=0.50, vậy J=0.70. Mô hình B có (1,1) và loss dữ liệu 0.25, tiền phạt 0.20 và J=0.45. Trong hai ứng viên, mục tiêu có phạt ưu tiên B. Đạo hàm của hạng phạt theo w₁ ở A là 2×0.1×2=0.4. Khi cập nhật, phần đóng góp riêng của nó kéo trọng số dương xuống. Với Logistic Regression trong project, `C` nhỏ hơn tương ứng phạt mạnh hơn, còn cách chuẩn hóa hàm mục tiêu thuộc về thư viện. Không lấy λ minh họa ở đây để suy ngược giá trị `C` của run.

Ba cách khác cùng nhắm vào khả năng tổng quát hóa nhưng tác động ở vị trí khác nhau.

- **Giới hạn độ sâu cây** đặt trần số lần chia dọc một đường đi, giảm khả năng tạo nhóm cực nhỏ. Đặt trần quá thấp có thể bỏ mất tương tác thật.
- **Dropout** trong mạng tạm tắt ngẫu nhiên một số kết quả của tầng ẩn lúc train. Nếu xác suất bỏ là r, activation a khi được giữ sẽ được chia cho (1−r). Với a=2 và r=0.2, nó bằng 0 ở 20% lượt và 2.5 ở 80% lượt, trung bình vẫn là 2. Khi đánh giá ở chế độ eval, lớp dropout truyền giá trị qua. Kỹ thuật này giảm phụ thuộc quá mạnh vào từng nút.
- **Early stopping** dừng học khi metric validation không cải thiện đủ trong một số epoch liên tiếp. Số lượt chờ là `patience`, mức tăng cần vượt là `min_delta` trong code hiện tại. **Checkpoint** là bản trạng thái được lưu để có thể dùng lại. Trainer MLP có một mốc riêng để lưu checkpoint tốt nhất và một mốc khác để dừng. Hãy kiểm tra hai điều kiện ở F trước khi giải thích một learning curve.

## D — Ví dụ thực hành

### D1. Đọc đường học thay vì nhìn epoch cuối

Bảng minh họa sau dùng số tự tạo. **Learning curve** là đường thay đổi của loss hoặc metric qua từng epoch. Hãy vẽ hai cột loss trên cùng hệ trục và đánh dấu lần bắt đầu tách nhau rõ hơn.

| Epoch | Train loss | Validation loss | Validation ROC-AUC |
|---:|---:|---:|---:|
| 1 | 0.60 | 0.62 | 0.70 |
| 2 | 0.44 | 0.50 | 0.78 |
| 3 | 0.30 | 0.47 | 0.81 |
| 4 | 0.21 | 0.49 | 0.79 |
| 5 | 0.14 | 0.55 | 0.76 |

Hai loss cùng giảm ở ba epoch đầu. Sau epoch 3, train loss tiếp tục giảm trong khi validation loss tăng và AUC giảm. Đây là dấu hiệu quá khớp trên phép chia minh họa. Chọn epoch 3 theo validation ROC-AUC. Nếu hai loss đều cao và AUC đứng thấp suốt quá trình, thử nghĩ tới underfitting, learning rate chưa phù hợp hoặc feature thiếu thông tin. Mẫu hình gợi câu hỏi chẩn đoán; nó không tự chứng minh một nguyên nhân.

### D2. Mô phỏng hai mốc ROC-AUC của trainer

Ví dụ dùng `min_delta=0.0001` và `patience=3` như cấu hình thực. Các điểm dưới đây là score giả lập. Dự đoán epoch nào được lưu, epoch nào dừng, rồi chạy Python thuần để kiểm tra.

```python
scores = [0.94000, 0.94005, 0.94003, 0.94007]
best_for_checkpoint = float("-inf")
best_for_stopping = float("-inf")
best_epoch = 0
waiting = 0
min_delta = 0.0001
patience = 3

for epoch, score in enumerate(scores, start=1):
    saved = score > best_for_checkpoint
    if saved:
        best_for_checkpoint = score
        best_epoch = epoch
    if score > best_for_stopping + min_delta:
        best_for_stopping = score
        waiting = 0
    else:
        waiting += 1
    print(epoch, "save" if saved else "-", waiting)
    if waiting >= patience:
        break

print("selected checkpoint:", best_epoch)
```

Epoch 1 tạo cả hai mốc và chờ 0. Epoch 2 lưu checkpoint mới ở 0.94005 vì điểm này cao hơn mọi điểm trước, nhưng vẫn tăng chờ lên 1 vì chưa vượt 0.94010. Epoch 3 chờ 2 và không lưu mới. Epoch 4 chờ 3, **vừa lưu checkpoint 0.94007 vừa dừng**. Nếu chỉ nhìn tên early stopping, bạn dễ nghĩ đây là mâu thuẫn. Hai phép kiểm tra có mục đích khác nhau. Một phép giữ trạng thái có metric tốt nhất đã thấy. Phép kia quyết định có nên bỏ thêm thời gian để train.

## E — Liên hệ với project

### Đọc hai loại bằng chứng thực nghiệm

**Gap của mô hình cây.** LightGBM feature mở rộng có train ROC-AUC 0.986389 và validation ROC-AUC 0.943060, gap 0.043329. Logistic có 0.943450/0.939222, gap 0.004228. LightGBM mở rộng có dấu hiệu khớp train mạnh hơn qua gap, còn điểm validation của nó vẫn cao hơn Logistic. Chọn model theo mục tiêu đánh giá, rồi dùng gap để chẩn đoán. Điểm train trong bảng được tính bằng estimator đã lưu trên dữ liệu train với biểu diễn được dựng theo protocol phân tích, trong đó có tạo encoding ngoài fold. Điều này hạn chế một đường rò nhãn của transformer, nhưng estimator đã fit trên các hàng đó. Vì vậy đây vẫn là điểm train để chẩn đoán, khác với metric từ việc mỗi hàng được dự đoán bởi một estimator chưa học nó. [Bảng gap gốc](../../../experiments/evaluation/model_analysis/ml_train_validation_gap.csv) · [Phương pháp tính](../../04_MODEL_EVALUATION.md)

**Learning curve của MLP LR 0.0005.** Đây là vài dòng đã làm tròn từ log thật. Đọc xuống từng cột trước khi so.

| Epoch | Train loss | Validation loss | Validation ROC-AUC |
|---:|---:|---:|---:|
| 1 | 0.202656 | 0.066540 | 0.879422 |
| 9 | 0.047684 | 0.047853 | 0.940197 |
| 11 | 0.047443 | 0.047741 | **0.940281** |
| 12 | 0.047343 | 0.047772 | 0.940212 |

Từ epoch 11 sang 12, train loss thấp hơn, nhưng validation loss tăng nhẹ và validation AUC giảm nhẹ. Epoch 11 là checkpoint có validation AUC cao nhất. Số liệu này không đủ để gọi chênh lệch một epoch là bằng chứng chắc chắn về quá khớp. Chú ý train loss được ghi trong khi dropout bật và trọng số thay đổi qua các batch; validation loss đo sau epoch ở chế độ eval. Do vậy validation loss thấp hơn train loss ở epoch đầu vẫn có thể hợp lý. Bảng không ghi train ROC-AUC theo epoch, nên không suy ra gap AUC từ hai cột loss. [Train log](../../../experiments/dl/dl_mlp_seed42_tune_lr0005_v2/train_log.csv) · [Metric checkpoint](../../../experiments/dl/dl_mlp_seed42_tune_lr0005_v2/metrics.json)

**Cấu hình và giới hạn.** Run LR 0.0005 đặt dropout 0.20, weight_decay 0.0, số epoch tối đa 12, patience 3 và min_delta 0.0001. Có thể chỉ ra dropout và early stopping là cách kiểm soát học, nhưng không quy kết model này tốt nhờ weight decay vì nó bằng 0. Kết quả trên holdout cũng đã tham gia chọn cấu hình. Ở V6/V7, các nhánh refit đã dùng dữ liệu của holdout cũ trong các fold train. Hai CSV cuối vì vậy không có đánh giá holdout độc lập trên tập cũ. Điểm Public/Private Kaggle trả lời câu hỏi khác. [Cấu hình](../../../configs/dl_v2_lr0005.yaml) · [Protocol](../../02_VALIDATION_PROTOCOL.md) · [Kết quả Kaggle](../../06_KAGGLE_RESULTS.md)

## F — Phân tích source code

**Tách quyền học của train và validation.** Trong `train_baseline`, preprocessor học từ X_train rồi tạo ma trận train. Sau đó preprocessor đã fit chỉ biến đổi X_validation. Với hai phần X dùng chung schema, sau biến đổi chúng có cùng số cột và có thể khác số hàng. Nếu gọi `fit_transform` lần nữa trên validation, thống kê đã học có thể thay đổi, làm phép so sánh sai quy trình. [`train_baseline` trong src/training/train_dl.py](../../../src/training/train_dl.py)

```python
preprocessor = make_split_preprocessor(excluded)
train_array = dense_float32(preprocessor.fit_transform(X_train))
validation_array = dense_float32(preprocessor.transform(X_validation))
```

**Tách mốc lưu và mốc chờ.** Dòng đầu của điều kiện lưu chỉ cần ROC-AUC hiện tại lớn hơn điểm tốt nhất từng thấy. Sau ba dòng sau đây, hàm còn gọi `torch.save(...)` để lưu trọng số và metadata. [`train_baseline` trong src/training/train_dl.py](../../../src/training/train_dl.py)

```python
if roc_auc > best_roc_auc:
    best_roc_auc = roc_auc
    best_epoch = epoch
```

Điều kiện dừng ở đoạn sau dùng biến khác. Dấu `>` nghĩa là cần vượt mốc đã cộng **min_delta**, không chỉ bằng mốc. Khi đạt điều kiện, mốc mới được ghi và bộ đếm trở về 0. Trường hợp còn lại tăng bộ đếm, và vòng lặp dừng khi đủ patience. Cuối trainer có bước nạp lại checkpoint từ đường dẫn đã lưu. [Điều kiện dừng và nạp checkpoint](../../../src/training/train_dl.py)

```python
if roc_auc > best_stopping_roc_auc + min_delta:
    best_stopping_roc_auc = roc_auc
    epochs_without_improvement = 0
else:
    epochs_without_improvement += 1
    if epochs_without_improvement >= patience:
        print(f"early_stopping at epoch={epoch}", flush=True)
        break
```

Khi mở source để vấn đáp, thử chỉ theo thứ tự: preprocessor fit ở đâu, loss train tính trên batch nào, validation AUC sinh từ score nào, biến nào lưu model và biến nào quyết định dừng. Cách đọc đó giúp bạn giải thích được một run mới mà không cần thuộc nội dung log.

## G — Sai lầm thường gặp

| Hiểu nhầm | Cách hiểu đúng |
|---|---|
| “Gap bé nhất là mô hình tốt nhất.” | Gap đo chênh giữa hai vùng điểm. Mức validation còn phải đủ tốt và được đo trên cùng protocol. |
| “Tập validation chưa backprop nên có thể dùng như phép kiểm tra cuối dù đã chọn hàng chục lần.” | Mỗi lần chọn mô hình đã dùng tín hiệu từ nhãn validation qua metric. Nhiều lần chọn có thể làm đánh giá lạc quan. |
| “Checkpoint luôn là epoch cuối hoặc epoch chạm min_delta.” | Trainer lưu theo `best_roc_auc`. Mốc chờ có `min_delta` dùng biến riêng. |
| “Dropout giải quyết mất cân bằng.” | Dropout tác động cách mạng sử dụng activation. Positive class weight thay đổi đóng góp của nhãn dương trong loss. |
| “Bias–variance là điểm train trừ điểm val.” | Bias và variance nói về hành vi qua nhiều mẫu train có thể có. Gap là quan sát từ protocol cụ thể. |

## H — Câu hỏi vấn đáp

| Mức | Câu hỏi | Câu trả lời trực tiếp | Hỏi tiếp |
|---|---|---|---|
| Cơ bản | Generalization nghĩa là gì? | Mô hình giữ được khả năng dự đoán trên dữ liệu mới, thay vì chỉ khớp tốt các hàng đã dùng để học. | Validation và test có vai trò khác nhau thế nào? |
| Hiểu | Một model train AUC cao hơn có đáng chọn hơn không? | Em so validation cùng split theo metric mục tiêu. Train AUC và gap giúp chẩn đoán, nhưng khả năng xếp hạng trên dữ liệu giữ lại mới là căn cứ chọn ở bước này. | Khi cả train và validation cùng thấp, em nghĩ tới điều gì? |
| Dự án | Vì sao run LR 0.0005 dùng checkpoint 11 dù còn epoch 12? | Epoch 11 có validation ROC-AUC cao nhất khoảng 0.940281. Train loss ở epoch 12 thấp hơn nhưng không phải tiêu chí chọn checkpoint. | Nếu AUC tăng dưới min_delta thì mô hình có được lưu không? |
| Phản biện | Có thể báo holdout của V6/V7 như một test độc lập không? | Holdout cũ đã được đưa vào dữ liệu của các fold refit. Vì thế điểm trên tập cũ không thể xem là holdout độc lập cho hai CSV cuối. Nhóm báo riêng điểm Kaggle theo hai phần test ẩn. | Nếu muốn kết luận độc lập hơn cho một phiên bản tương lai, em giữ lại dữ liệu nào trước khi tuning? |

## I — Bài tập tự kiểm tra

1. Một model đạt train AP 0.60 và validation AP 0.41. Model thứ hai đạt 0.49 và 0.44 trên cùng split. Tính hai gap, nói model nào cao hơn theo validation AP và chỉ ra một việc cần kiểm tra trước khi kết luận quá khớp.
2. Giả sử p*=0.6 như C2, đổi ba dự đoán thành (0.45,0.50,0.55). Tính bias² và variance. So với dãy (0.3,0.5,0.7), thành phần nào thay đổi?
3. Giữ logic D2 nhưng sửa AUC thành [0.80000,0.80005,0.80016,0.80015,0.80017,0.80014]. Tính mốc dừng, checkpoint và bộ đếm ở từng epoch. Có epoch nào vừa lưu vừa tăng bộ đếm không?
4. Mở log thật ở E, giải thích trong tối đa một phút vì sao train loss giảm chưa đủ làm lý do chọn epoch 12. Đọc thêm bảng gap ML và giải thích vì sao không so trực tiếp giá trị gap AUC của LightGBM với chênh lệch loss train–validation của MLP.

## J — Tổng kết

**Nhớ.** Train dùng để fit, validation phản hồi cho việc chọn, còn test phục vụ đánh giá sau khi chọn. Điểm validation và gap trả lời các câu hỏi khác nhau. MLP của project lưu checkpoint ở validation ROC-AUC tốt nhất, còn quyết định dừng dùng mức cải thiện và số epoch chờ.

**Hiểu.** Khi đọc kết quả mới, giải thích được sự khác nhau giữa khớp dữ liệu, độ ổn định và giới hạn của protocol. Có thể kết thúc ba bài thử khi tự hoàn thành các mục sau.

- [ ] Dùng bảng nhỏ chỉ ra dấu hiệu underfitting hoặc overfitting và nêu điều chưa biết.
- [ ] Tính được một gap, một bias²/variance minh họa và giải thích tác dụng của L2 hoặc dropout.
- [ ] Theo dấu một epoch qua hai điều kiện, gọi đúng checkpoint và logic dừng sớm.
- [ ] Bảo vệ kết luận bằng đúng tập đánh giá, metric, epoch và nguồn.

## Lời giải phần I

1. Gap lần lượt là 0.60−0.41=0.19 và 0.49−0.44=0.05. Model hai cao hơn validation AP trên phép đo này. Có thể kiểm tra hai tập có cùng cách tiền xử lý và protocol hay không, rồi nhìn thêm kết quả các seed hoặc fold đồng nhất trước khi quy gap cho độ phức tạp.
2. Trung bình vẫn 0.50, bias² vẫn (0.50−0.60)²=0.01. Variance là $(0.05^2+0+0.05^2)/3\approx0.001667$, giảm từ 0.026667. Độ dao động giảm nhưng dự đoán trung bình vẫn lệch như cũ.
3. Epoch 1 lưu và đặt mốc dừng 0.80000, chờ 0. Epoch 2 lưu vì có đỉnh mới, chờ 1 vì chưa vượt 0.80010. Epoch 3 lưu, đặt mốc dừng 0.80016 và đưa chờ về 0. Epoch 4 không lưu, chờ 1. Epoch 5 lưu, chờ 2. Epoch 6 không lưu, chờ 3, dừng. Checkpoint ở epoch 5. Epoch 2 và 5 vừa lưu vừa tăng bộ đếm.
4. Epoch 12 có train loss thấp hơn nhưng validation AUC 0.940212, thấp hơn 0.940281 ở epoch 11. Trainer chọn theo validation AUC nên dùng epoch 11. Gap ROC-AUC đo độ chênh xếp hạng của cùng metric giữa hai tập. BCE loss đo độ tin khi gán xác suất và ở train còn ghi qua các batch cập nhật. Hai chênh lệch không cùng đại lượng.

[Quay về mục lục](00_INDEX.md) · [Đọc trước D1 trong tài liệu ôn nhanh](../02_DATA_AND_EVALUATION.md#d1--bài-toán-kaggle-schema-và-eda)
