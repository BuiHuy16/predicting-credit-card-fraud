# L3 · Batch, dropout, checkpoint và learning curve

[Mục lục](00_INDEX.md) · [Bài trước · L2](L2_BACKPROPAGATION.md) · [Bài sau · L4](L4_MLP_EXPERIMENTS_AND_IMBALANCE.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Giảng viên mở trainer và hỏi: 559.968 giao dịch được đưa qua mạng bao nhiêu lượt? Ai chọn checkpoint? Ở bước test cần nạp đúng gì? Bài này theo đúng đường đi từ batch tới log để bạn trả lời bằng code và artifact.

**Tiên quyết.** [L2](L2_BACKPROPAGATION.md), [F3](F3_GENERALIZATION.md), [D2](D2_SPLITTING_CV_AND_LEAKAGE.md). **Thời lượng ước tính.** 105 phút bắt buộc và 40 phút mở rộng.

## B — Giải thích từ nền tảng

Một **Dataset** PyTorch cho phép lấy cặp (x,y) theo vị trí. **DataLoader** gom nhiều cặp thành batch. Shuffle đổi thứ tự hàng train theo generator, giữ số feature mỗi hàng. Một step cập nhật sau một batch; một epoch hết một lượt loader. Validation loader không cần shuffle cho khớp thứ tự ID khi ghi prediction.

Model có chế độ train và eval. Dropout đang train chọn ngẫu nhiên activation cần tắt. Eval trả activation theo quy tắc suy luận và không bốc mask. Cờ inference_mode đảm nhiệm việc tắt ghi đồ thị đạo hàm; eval đảm nhiệm hành vi lớp. Cần cả hai mục đích. Checkpoint là bộ tham số và metadata ở một trạng thái đã chọn. Preprocessor là artifact khác cần đi cùng vì cùng số cột nhưng khác mapping sẽ làm model đọc sai số.

## C — Cơ sở toán học

Số batch khi giữ hàng cuối là $\lceil N/B\rceil$. Với 559.968 và B=4.096, 136 batch đầy có 557.056 hàng, batch cuối còn 2.912, tổng 137. Với validation 139.992 dùng 34 batch đầy (139.264) và batch cuối 728, tổng 35. Khi loss mỗi batch lấy trung bình, trung bình toàn tập là $\sum_b B_b L_b/\sum_b B_b$, không lấy trung bình các trung bình nếu batch khác kích thước. Hai batch (3 hàng loss mean 0.6 và 1 hàng mean 0.2) cho (1.8+0.2)/4=0.5, không phải 0.4.

Dropout p=0.2 giữ một activation a ở 80% lượt và nhân $1/(1-p)=1.25$ khi giữ. Nếu a=4, train sample là 5 hoặc 0, kỳ vọng 4. Trong eval, activation là 4 trước tầng kế tiếp. Chọn checkpoint theo AUC lớn nhất đã thấy. Dừng sớm dùng một mốc AUC khác cộng min_delta, xem ví dụ F3.

### Chuyên sâu mở rộng

Train loss ghi khi trọng số đang đổi sau từng batch và dropout bật. Validation loss ghi sau epoch với tham số cố định và dropout tắt. Do đó hai số không đo hoàn toàn cùng điều kiện, nhất là đầu training. Quên eval có thể làm scores dao động dù không backprop.

## D — Ví dụ thực hành

Giả lập 7 hàng train, batch size 3. Shuffle cho thứ tự [4,1,6,0,3,5,2]. Batch [4,1,6] cập nhật một bước, [0,3,5] một bước và [2] một bước. Sau đó chạy validation độc lập, ví dụ [A,B], trả B×1 logit cho mỗi batch và nối về một dãy. Nếu hai mốc cùng 0.94000 và điểm mới 0.94005 với min_delta 0.0001, checkpoint được thay nhưng bộ đếm patience tăng. Bước dự đoán cuối dùng bản đã nạp lại.


```mermaid
flowchart LR
    D["Train rows"] --> P["Fit transformer"]
    P --> L["DataLoader train"]
    L --> S["zero_grad, forward, backward, step"]
    S --> V["eval trên validation đã transform"]
    V --> C["Lưu best_roc_auc"]
    V --> P2["Kiểm patience theo min_delta"]
    C --> R["Nạp lại checkpoint và preprocessor"]
```

## E — Liên hệ với project

Run LR 0.0005 chạy CPU, 12 epoch tối đa, patience 3 và dropout 0.20. Điểm validation AUC epoch 11 là 0.940281, epoch 12 là 0.940212 dù train loss giảm. Checkpoint chọn epoch 11. Metadata gồm kiến trúc, feature_order, split_id, trạng thái model và các thông tin run. Predict cần YAML đã lưu, checkpoint và joblib preprocessor. [configs/dl_v2_lr0005.yaml](../../../configs/dl_v2_lr0005.yaml) · [experiments/dl/dl_mlp_seed42_tune_lr0005_v2/train_log.csv](../../../experiments/dl/dl_mlp_seed42_tune_lr0005_v2/train_log.csv) · [src/prediction/predict_dl.py](../../../src/prediction/predict_dl.py)

## F — Phân tích source code

**train_baseline · loader.** Train dùng shuffle và generator, validation đặt shuffle=False. Dataset ghép X,y cùng vị trí. Kích thước batch đọc từ config. [src/training/train_dl.py](../../../src/training/train_dl.py)

```python
train_loader = DataLoader(
    TensorDataset(torch.from_numpy(train_array), torch.from_numpy(y_train)),
    batch_size=int(training["batch_size"]),
    shuffle=True,
    generator=generator,
    num_workers=int(training["num_workers"]),
)
validation_loader = DataLoader(
    TensorDataset(torch.from_numpy(validation_array), torch.from_numpy(y_validation)),
    batch_size=int(training["batch_size"]),
    shuffle=False,
    num_workers=int(training["num_workers"]),
)
```


**train_baseline · dừng sớm.** So với mốc chờ, tăng bộ đếm nếu không vượt đủ. Đọc cạnh khối best_roc_auc để phân biệt quy tắc ghi file. [src/training/train_dl.py](../../../src/training/train_dl.py)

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

## G — Sai lầm thường gặp

Không lấy epoch cuối thay checkpoint đã lưu. Không nhầm patience là số epoch tối đa. Không xem eval() là đủ để tắt mọi cơ chế autodiff. Không fit lại transformer khi dự đoán test.

## H — Câu hỏi vấn đáp

**Cơ bản · Batch và epoch khác nhau gì?**

Batch là một nhóm hàng, epoch duyệt tất cả batch train.

*Hỏi tiếp.* Batch cuối 2.912 có bị bỏ không theo loader?

**Hiểu · Tại sao nhân loss.item() với B?**

Để tổng hợp loss theo số hàng, tránh batch cuối nhỏ có trọng số quá lớn.

*Hỏi tiếp.* Nếu mọi batch bằng nhau thì hai phép trung bình thế nào?

**Dự án · Tại sao epoch 11 được chọn?**

Nó có AUC holdout cao nhất trong log run LR 0.0005.

*Hỏi tiếp.* Giá trị min_delta có trực tiếp gác ghi checkpoint không?

**Phản biện · Train loss cao hơn validation đầu epoch có sai không?**

Có thể hợp lý vì dropout và trọng số thay đổi trong train, eval dùng cuối epoch.

*Hỏi tiếp.* Em cần thêm thông tin gì để nói quá khớp?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Với batch size 4, N=10, có bao nhiêu lượt cập nhật?
2. Activation 2 với dropout p=0.3, giá trị khi giữ?
3. Dự đoán test có 299.984 dòng và 54 cột đã encode. Shape logits gộp?

## J — Tổng kết

Khi xem code, đọc theo vòng thời gian: fit transformer, loader, step, eval, checkpoint và nạp lại.

- [ ] Tính được số batch thật và phần dư.
- [ ] Giải thích loss trung bình có trọng số batch.
- [ ] Chỉ đúng hai mốc early stopping.

## Lời giải phần I

1. Ba, với 4+4+2 hàng.
2. 2/0.7≈2.857, kỳ vọng vẫn 2.
3. Tương đương 299.984×1 trước reshape, vector 299.984 score sau khi gộp.

[Tiếp tục L4](L4_MLP_EXPERIMENTS_AND_IMBALANCE.md)
