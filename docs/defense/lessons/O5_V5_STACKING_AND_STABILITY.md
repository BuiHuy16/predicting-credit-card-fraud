# O5 · V5 · Stacking, nhánh bị loại và độ ổn định

[Mục lục](00_INDEX.md) · [Bài trước · O4](O4_V4_EXPLAINABLE_BOOSTING_MACHINE.md) · [Bài sau · O6](O6_V6_FULL_DATA_REFIT.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Khi gain còn rất nhỏ, thêm mô hình có thể tạo diversity hoặc chỉ tăng độ linh hoạt của phép chọn. V5 là bài học về cả thiết kế stacking và cách báo cáo một chuỗi thử nghiệm có nhiều hướng bị dừng.

**Tiên quyết.** [O4](O4_V4_EXPLAINABLE_BOOSTING_MACHINE.md), [E3](E3_CV_ENSEMBLE_AND_STACKING.md), [F2](F2_PROBABILITY_AND_LOSS.md), [L5](L5_MLP_AND_MODEL_DIVERSITY.md). **Thời lượng ước tính.** 110 phút bắt buộc và 45 phút mở rộng.

## B — Giải thích từ nền tảng

Bốn stream đã đóng băng ở vòng 19 là V2, EBM V4, Logistic V4 và MLP V4. Thay tổng rank cố định bằng Logistic meta để học kết hợp. **Clip** cắt p vào một khoảng nhỏ cách 0 và 1, để logit không vô cực. Sau logit, scale từng cột theo thống kê của meta-train. Sau đó fit Logistic trên các hàng OOF của meta-train, dự đoán meta-validation. Dùng lại base OOF giúp tiết kiệm fit, nhưng gây khả năng phụ thuộc gián tiếp mà E3 đã vẽ.

Hướng khác tìm base diversity: RealMLP là mô hình neural dành cho bảng với preprocessing tự động theo fold. xRFM thử phương pháp kernel học lại cách biểu diễn, nhưng giới hạn runtime khiến kết quả không dùng được. LightGBM linear tree vẫn chia nút bằng điều kiện, song mỗi lá chứa một hàm tuyến tính, nên có thể phân thứ tự **bên trong lá**.

## C — Cơ sở toán học

Với stream p, $u=\ln(\operatorname{clip}(p)/(1-\operatorname{clip}(p)))$. Chuẩn hóa $v=(u-\mu)/s$ với $\mu,s$ fit riêng trong meta-train. Với p=0.8, u=ln4≈1.3863. Nếu μ=0.4, s=0.5, v≈1.9726. Logistic meta nhận bốn v và tính $\sigma(b+\sum_jw_jv_j)$ với C=0.1. Weight là kết quả fit, không bị bó vào simplex. Nếu fit scaler trên cả meta-validation, đã dùng thông tin ngoài vùng học của tầng meta dù chưa nhìn nhãn.

Với linear tree, nếu xₘ trong một lá, score lá có thể là a+b·xₘ. Ví dụ a=0.1, b=0.2 cho x=1 score 0.3 và x=2 score 0.5. Lá hằng của cây thường cho chung một score. Lợi ích giả thuyết là mượt hơn trong lá, nhưng sẽ thêm tham số.

### Chuyên sâu mở rộng

V5 thực hiện paired stratified bootstrap. Holdout gain khoảng 0.000079 và khoảng percentile 95% [−0.000134,0.000369] chứa 0. Điều này nói bằng chứng gain bền còn yếu, chưa khẳng định hai ứng viên có hiệu năng y hệt. Bootstrap điều kiện trên mô hình/ứng viên đã chọn; nhiều lượt xem holdout dẫn tới nguy cơ selection bias. C2 tính bootstrap nhỏ từng hàng.

## D — Ví dụ thực hành

Dùng lại ba cặp folds của E3. Meta-validation [A,B] nhận hai dòng v do base fits không nhìn A,B tạo ra. Meta-train [C,D,E,F] dùng scaler fit riêng bốn dòng logit đã clip; base fit tạo dự đoán C,D đã nhìn A,B. Vẽ đường nhãn A,B → base cho C,D → feature meta-train. Để đánh giá độc lập toàn quy trình, loại A,B trước khi fit mọi base trong vòng outer này, dựng inner OOF trong C,D,E,F và chỉ dùng model tạo từ vùng đó để suy luận A,B. Hãy nói lý do thứ hai phải huấn luyện lại base, kể cả khi giữ C=0.1.

## E — Liên hệ với project

| Vòng | Giả thuyết và thiết kế | Kết quả và quyết định |
|---|---|---|
| 18 | RealMLP 20 epoch, screen fold đầu | AUC 0.942090 so V4 0.949202 cùng fold. Blend 10% cho 0.949180. Dừng trước hai fold còn lại. |
| 19 | Meta Logistic cross-fit 5 fold, C=0.1 | OOF 0.950294/AP 0.528467, holdout 0.947018/AP 0.513555. Gain holdout nhỏ, CI chứa 0. |
| 20 | Đổi seed meta fold, giữ base outputs | OOF 0.950338, kiểm độ nhạy, chưa phải base refit độc lập. |
| 21 | Audit residual theo nhóm | Không có pattern đủ rộng và ổn định để biện minh thêm feature. |
| 22 | xRFM screen, giới hạn fit 300 giây | Không có prediction hợp lệ do runtime. Chưa kết luận chất lượng. |
| 23 | LightGBM linear tree raw, fold đầu | AUC 0.942670, blend 10% 0.949096 dưới V4 0.949202. Loại raw view. |
| 24 | Linear tree + digit, screen 3 fold | Blend 90/10 đạt OOF 0.950077 so V4 0.949976, thử confirm. |
| 25 | Confirm 5 fold chung | Blend OOF 0.950033, holdout 0.946900 dưới V4, không chọn refit. |

Log ban đầu ghi không tạo V5 vì chưa vượt guard, phần export ghi tiếp sau đó lưu R19 theo yêu cầu, không train lại. Bảng Kaggle hiện có V5 0.94976/0.94723. Hai mốc khác thời điểm. Kiến trúc refit V6/V7 giữ V4 do gain V5 chưa đủ thuyết phục, không phải vì V5 chưa có CSV. [Ledger 27 vòng](../../../experiments/comparison/final_results.csv) · [Research log V5](../../../experiments/deep_optimization/optimal_v5/research_and_log.md) · [Manifest V5](../../../experiments/deep_optimization/optimal_v5/final_manifest.json) · [experiments/deep_optimization/optimal_v5/round19_significance.json](../../../experiments/deep_optimization/optimal_v5/round19_significance.json)

## F — Phân tích source code

**main · logit stack.** Clip và ghép cột theo stream. Trong mỗi fold, scaler và Logistic fit trên tr, predict trên va. Sau đó refit meta trên toàn OOF và áp holdout/test. [src/training/optimal_v5_meta.py](../../../src/training/optimal_v5_meta.py)

```python
features = {key: np.column_stack([logit(np.clip(z, 1e-6, 1-1e-6)) for z in seq])
            for key, seq in raw.items()}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof = np.full(len(y), np.nan)
fold_rows = []
for fold, (tr, va) in enumerate(cv.split(features["oof"], y)):
    scaler = StandardScaler().fit(features["oof"][tr])
    model = LogisticRegression(C=0.1, max_iter=500)
    model.fit(scaler.transform(features["oof"][tr]), y[tr])
    oof[va] = model.predict_proba(scaler.transform(features["oof"][va]))[:, 1]
    fold_rows.append({"fold": fold, "baseline_roc_auc": float(roc_auc_score(y[va], base["oof"][va])),
                      "stack_roc_auc": float(roc_auc_score(y[va], oof[va])),
```

## G — Sai lầm thường gặp

Không dùng điểm 0.950338 như test mới. Không chấm xRFM bằng 0 khi chưa có prediction valid. Không trích câu 'không tạo submission' khỏi lịch sử export. Linear tree gain lúc screen không còn ở holdout confirm.

## H — Câu hỏi vấn đáp

**Cơ bản · Stack có mấy stream base?**

Bốn: V2, EBM V4, Logistic V4, MLP V4.

*Hỏi tiếp.* Meta dùng p thô hay logit?

**Hiểu · Clip p dùng vì sao?**

Tránh logit vô cực ở 0 hoặc 1.

*Hỏi tiếp.* Scaler học ở bước nào?

**Dự án · Tại sao export V5 mà refit V4?**

Export dùng prediction đã lưu để có submission riêng. CI và gain holdout chưa đủ để đổi kiến trúc refit.

*Hỏi tiếp.* Còn nhánh linear tree thế nào ở confirm?

**Phản biện · Cross-fit đã loại leakage gián tiếp chưa?**

Chưa. Nhãn meta-val có thể vào base fit tạo score meta-train.

*Hỏi tiếp.* Vẽ đường phụ thuộc theo ID.

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Tính logit p=0.2 trước scale.
2. Nêu ba kiểu thất bại khác nhau trong bảng.
3. Trích quyết định đúng từ hai thời điểm nghiên cứu.

## J — Tổng kết

Giải thích V5 bằng dòng thời gian, ranh giới train/meta-train và độ bất định. Các thử nghiệm không thành công cũng có mức bằng chứng khác nhau.

- [ ] Theo dấu logit, scaler và từng fold meta.
- [ ] Kể đủ vòng 18–25.
- [ ] Giải thích CI và lý do V4 giữ cho refit.

## Lời giải phần I

1. ln(.2/.8)=−ln4≈−1.3863.
2. RealMLP yếu cùng fold, xRFM thiếu kết quả do tài nguyên, linear tree screen nhẹ tăng nhưng confirm holdout giảm.
3. Ban đầu không phát hành vì guard chưa đạt; sau đó export R19 từ prediction cố định theo yêu cầu. Score Kaggle lưu ở bảng hiện tại.

[Tiếp tục O6](O6_V6_FULL_DATA_REFIT.md)
