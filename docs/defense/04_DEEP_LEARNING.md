# Giai đoạn 4 · Deep Learning và phần nhóm trực tiếp phụ trách

[Quay lại lộ trình](00_STUDY_ROADMAP.md). Dùng ví dụ một neuron trước khi mở source. Các phép tính nhỏ là ví dụ học.

## L1 · Từ perceptron tới MLP thực tế

**Mục tiêu · 55 phút · P1 · Tiên quyết F1, D3.** Vẽ kiến trúc, tính forward và shape. Perceptron kết hợp wᵀx+b rồi ra quyết định bằng hàm bước. MLP trong repo dùng Linear → ReLU → Dropout ở cả hai tầng ẩn, đầu ra Linear một logit. ReLU(x)=max(0,x), cho phép các vùng phản hồi phi tuyến. Sigmoid chỉ dùng khi đổi logit sang xác suất để đánh giá/suy luận.

- H₁=Dropout(ReLU(XW₁ᵀ+b₁)), H₂=Dropout(ReLU(H₁W₂ᵀ+b₂)), Z=H₂W₃ᵀ+b₃. Với B hàng và input 54 chiều, shapes là B×54 → B×128 → B×64 → B×1. V1 có 52 chiều vì loại tạm `merchant_risk_score` và `is_ai_generated_scam_attempt`. V2 dùng đủ 24 feature raw, categorical one-hot làm chiều cuối lớn hơn 24. Với v2, số parameter: 54×128+128+128×64+64+64+1=15.361.
- **Ví dụ.** x=(2,1), h=ReLU(0.3×2−0.4×1+0.1)=0.3, lớp ra z=2h−0.2=0.4, p≈0.599. Khi eval, dropout tắt.

**Tự kiểm.** Tính lại với bias tầng ẩn −0.4, giải thích điều gì xảy ra khi ReLU về 0. **Qua bài** khi vẽ đúng vị trí activation/dropout, shapes và giải thích scalar logit. [FraudMLP](../../src/models/mlp.py) · [Trainer](../../src/training/train_dl.py)

## L2 · BCEWithLogitsLoss, backprop và một bước cập nhật

**Mục tiêu · 70 phút · P1 · Tiên quyết F1–F2, L1.** Tính gradient xuyên từ loss về tầng đầu. Với y∈{0,1}, BCE ổn định trên logit có dạng max(z,0)−yz+log(1+exp(−|z|)). Nó tương đương BCE trên σ(z) về mặt toán học. Đưa sigmoid trước `BCEWithLogitsLoss` áp dụng sigmoid hai lần trong phép diễn giải và làm mục tiêu sai.

- Với ví dụ L1, y=1, BCE≈0.513, ∂L/∂z≈−0.401. Đạo hàm theo trọng số lớp ra 2 là −0.401×0.3≈−0.1203, theo bias lớp ra là −0.401. Tầng ReLU đang dương, nên ∂L/∂a₁≈−0.802. ∂L/∂w₁≈(−1.604,−0.802). Bước SGD minh họa η=0.1 cho w₁≈(0.4604,−0.3198). Trainer thực tế dùng Adam.
- Adam tính moving averages mₜ=β₁mₜ₋₁+(1−β₁)gₜ, vₜ=β₂vₜ₋₁+(1−β₂)gₜ². Sau bias correction, θ ← θ−η·m̂ₜ/(√v̂ₜ+ε). `optimizer.zero_grad()` xóa gradient batch trước, `loss.backward()` tính theo chain rule, `optimizer.step()` cập nhật.

**Tự kiểm.** Tính dấu gradient nếu y=0 và trường hợp preactivation âm. Giải thích vì sao Adam cũng cần LR. **Qua bài** khi làm được bài tính không nhìn tài liệu và chỉ đúng nơi dùng sigmoid. [Loop huấn luyện](../../src/training/train_dl.py)

## L3 · Batch, dropout, checkpoint và learning curve

**Mục tiêu · 55 phút · P1 · Tiên quyết L1–L2, F3.** Trace một epoch từ fit preprocessor đến checkpoint. Trainer chạy CPU, fit preprocessor trên train, transform cả hai tập thành dense float32, tạo DataLoader với batch 4.096. Với 559.968 hàng train, khoảng 137 batch nếu giữ batch cuối. Một epoch duyệt một lần qua tập train. Dropout p=0.20 bỏ ngẫu nhiên activation trong lúc train và scale phần giữ lại bằng 1/(1−p), `model.eval()` tắt dropout. Khi đánh giá không cập nhật trọng số.

**Ví dụ.** Nếu cả hai mốc AUC đều là 0.94000 và epoch sau đạt 0.94005, code ghi checkpoint mới vì ROC-AUC tăng, đồng thời tăng bộ đếm early stopping vì chưa vượt mốc dừng cộng `min_delta=0.0001`. Trainer giữ riêng `best_roc_auc` để lưu checkpoint và `best_stopping_roc_auc` để đếm patience 3. Cấu hình v2 tối đa 12 epoch. Run LR 0.0005 chọn checkpoint epoch 11. Checkpoint lưu state và metadata kiến trúc/thứ tự feature. Lúc predict phải ghép config và preprocessor đúng run.

**Tự kiểm.** Vẽ validation AUC và train loss theo epoch rồi đánh dấu epoch chọn. Cho biết dropout đổi ra sao nếu quên gọi eval. **Qua bài** khi mở được `train_baseline`, `evaluate` và đọc được checkpoint qua code. [Trainer](../../src/training/train_dl.py) · [Predict DL](../../src/prediction/predict_dl.py) · [Learning curves](../../experiments/evaluation/model_analysis/dl_learning_curves.csv)

## L4 · Năm cấu hình, class imbalance và lý do chọn

**Mục tiêu · 65 phút · P1 · Tiên quyết L2–L3, D4.** Phân tích thay đổi của từng run trên cùng holdout, dùng AUC làm chỉ tiêu chọn.

| Run | Biến thay đổi | Epoch được chọn | AUC | AP | Precision @0.50 | Recall @0.50 |
|---|---|---:|---:|---:|---:|---:|
| Baseline v1 | 52 chiều, hai feature bị loại tạm, LR 0.001, dropout 0.20 | 8 | 0.922535 | 0.425522 | 0.751118 | 0.215569 |
| Baseline v2 | 54 chiều, dùng lại cả hai feature | 8 | 0.940256 | 0.478447 | 0.762797 | 0.261334 |
| Dropout v2 | 0.30 | 8 | 0.940269 | 0.478175 | 0.764103 | 0.254919 |
| LR v2 | 0.0005 | 11 | 0.940281 | 0.479217 | 0.735294 | 0.278015 |
| Weighted v2 | `pos_weight` ≈58.88 | 8 | 0.939942 | 0.476999 | 0.104267 | 0.855004 |

`make_criterion` chia n₋/n₊ trên train (550.617/9.351). Weight thay đổi loss và mức score. Run weighted tạo 17.173 FP ở ngưỡng tham chiếu. Không quy chênh lệch v1→v2 cho riêng một trong hai feature; chưa có ablation tách hai cột. LR 0.0005 cao nhất AUC trong năm lượt, chênh baseline v2 chỉ +0.000025 theo bảng làm tròn. Đây là cấu hình chọn cho submission MLP, độ ổn định qua seed chưa xác nhận.

**Tự kiểm.** So hai run v2 ở ngưỡng 0.50 và giải thích có thể cân nhắc threshold thay vì đổi loss tùy mục tiêu. **Qua bài** khi tái dựng được bảng thay đổi, tiêu chí chọn và trade-off pos_weight. [Configs](../../configs/) · [Metric và log từng run](../../experiments/dl/) · [Metric theo ngưỡng](../../experiments/evaluation/model_analysis/dl_validation_threshold_metrics.csv) · [Manifest MLP](../../experiments/comparison/dl_tuned_v2_trial_submission_manifest.json)

## L5 · Tại sao MLP đứng riêng thấp hơn boosting và vẫn được dùng

**Mục tiêu · 45 phút · P1 · Tiên quyết L4, M4.** Phân biệt quan sát, giả thuyết và kiểm chứng. MLP tốt nhất 0.940281, XGBoost mở rộng 0.943388 holdout AUC, chênh 0.003107. Cây dễ học ngưỡng và tương tác trên bảng với feature engineered. MLP ở đây là mạng nhỏ, nhận input tiền xử lý cơ sở, có ngân sách tuning giới hạn. Có thể đây là các yếu tố góp phần. Thực nghiệm không tách riêng kiến trúc, feature set và tuning nên chưa chứng minh nguyên nhân.

**Ví dụ.** Một model yếu hơn tổng thể vẫn có thể sửa thứ tự của vài cặp fraud/non-fraud mà model mạnh xếp sai. Giá trị đó phải đo bằng so sánh cùng hàng, cùng base streams và chọn trọng số công bằng. Trong search Phase 1, trọng số dương của MLP được yêu cầu, nên việc chọn 0.05 chưa chứng minh MLP cải thiện so với trọng số 0.

**Tự kiểm.** Trả lời trong 60 giây “Vì sao dùng DL?” rồi nêu thiết kế ablation ghép cặp có và không có MLP, gồm nơi chọn trọng số và nơi đánh giá. **Qua bài** khi phân biệt được kết quả thật, giả thuyết hợp lý và giới hạn của bằng chứng. [Lựa chọn ensemble](../../experiments/comparison/ensemble_selection.json) · [Phân tích ML/DL](../04_MODEL_EVALUATION.md)
