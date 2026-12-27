# E3 · CV ensemble, stacking và model diversity

[Mục lục](00_INDEX.md) · [Bài trước · E2](E2_PROBABILITY_RANK_AND_SEARCH.md) · [Bài sau · O1](O1_V1_DIGIT_TARGET_ENCODING.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Blend cố định cộng theo trọng số đã chọn. Stacking huấn luyện một model nhỏ đọc prediction của các model khác. Nếu dùng score in-sample để học tầng sau, nó có thể học mức tự tin giả tạo. Bài này vẽ chính xác hàng nào tạo từng prediction và tầng nào được phép đọc nhãn nào.

**Tiên quyết.** [D2](D2_SPLITTING_CV_AND_LEAKAGE.md), [E2](E2_PROBABILITY_RANK_AND_SEARCH.md), [L5](L5_MLP_AND_MODEL_DIVERSITY.md), [M1](M1_LOGISTIC_REGRESSION.md). **Thời lượng ước tính.** 125 phút bắt buộc và 50 phút mở rộng.

## B — Giải thích từ nền tảng

**Base model** học feature gốc/đã transform. **Meta-learner** học trên các cột prediction. Một base tree có thể quá tự tin khi dự đoán lại train. Cho meta học trên OOF giúp nó thấy tình huống base chưa quen hàng đó. Khi dự đoán holdout/test, ta lấy các base prediction trung bình rồi đưa vào meta đã fit. Tách việc lấy trung bình theo fold và gộp theo model: trục fold liên quan cùng một thuật toán được fit nhiều lần; trục model là các stream khác nhau.

Tầng meta cũng cần vùng đánh giá riêng. Cross-fitting meta loại ID của meta-validation khỏi fit meta hiện tại. Nếu các base OOF cũ tạo từ fold chồng nhau, nhãn meta-validation vẫn có thể tác động gián tiếp tới các base predictions mà meta đang fit. Đọc ví dụ dưới đây và nhớ biện pháp kiểm trong C2.

## C — Cơ sở toán học

Với N hàng train, J stream, ma trận $P_\mathrm{OOF}$ có shape N×J. Holdout có H×J sau mean qua K fold, test có T×J. Logistic meta tính $s_i=\sigma(b+\sum_j w_j P_{ij})$. Trọng số do fit BCE, có thể âm và không cần tổng bằng 1, khác simplex blend. V5 lấy logit đã clip và scale của các stream trước meta, học trong O5. Trong rank CV ensemble cơ sở, mỗi cột được chuyển rank theo vùng OOF/holdout/test tương ứng rồi nhân weight fixed.

### Chuyên sâu mở rộng

Ngay cả base OOF chặt theo từng hàng, so mô hình hoặc tune weight nhiều lần dựa trên cùng ma trận OOF làm phép đánh giá của quy trình chọn lạc quan. Nested CV giữ outer labels ra khỏi cả việc tạo base OOF để fit meta bên trong. Điều này tăng số fit và cần recreate preprocessing cho từng tầng.

## D — Ví dụ thực hành

Outer F₁ A0/B1, F₂ C0/D1, F₃ E0/F1. Dùng hai base streams X và M.

| Hàng OOF | Base fit dùng | Ví dụ score (X,M) |
|---|---|---|
| A,B | C,D,E,F | A=(0.20,0.30), B=(0.70,0.60) |
| C,D | A,B,E,F | C=(0.30,0.20), D=(0.60,0.70) |
| E,F | A,B,C,D | E=(0.15,0.35), F=(0.80,0.65) |

Để dự đoán meta-OOF C,D, fit meta với OOF của A,B,E,F và nhãn A,B,E,F. Tuy nhiên OOF A,B đến từ base có học trên C,D, và OOF E,F cũng đọc nhãn C,D ở base fit. Đó là đường phụ thuộc gián tiếp. Muốn dự đoán H hoặc T cuối, có thể fit meta trên ma trận OOF đủ 6 hàng. Giả sử T nhận X qua 3 fold [0.2,0.4,0.6] →0.4 và M [0.3,0.5,0.7] →0.5. Với meta giả định b=−1,w=(1,2), z=−1+0.4+1=0.4, p≈0.5987. Nếu blend fixed 60/40 thay meta thì s=0.44.


```mermaid
flowchart LR
    B["Base fit C,D,E,F"] --> A["OOF A,B"]
    E["Base fit A,B,C,D"] --> F["OOF E,F"]
    A --> M["Meta fit A,B,E,F"]
    F --> M
    M --> V["Meta predicts C,D"]
    Y["Nhãn C,D"] --> B
    Y --> E
```

## E — Liên hệ với project

CV ensemble Phase 1 dùng năm stratified folds trong 559.968 hàng và 4 model: 20 lượt fit. Rank ensemble đạt OOF 0.946629 và holdout 0.943855. Probability CV holdout 0.943705, logistic stack CV 0.943498. CV Rank thắng nội nhóm CV, dưới Optimized Rank trước đó 0.944010. Summary của lượt chạy ghi chưa có Kaggle score tại thời điểm đó. Bảng Kaggle sau này có 0.94638 Public, 0.94242 Private cho CV. [experiments/comparison/final_cv_ensemble_seed42/manifest.json](../../../experiments/comparison/final_cv_ensemble_seed42/manifest.json) · [experiments/comparison/final_cv_ensemble_seed42/summary.md](../../../experiments/comparison/final_cv_ensemble_seed42/summary.md) · [docs/06_KAGGLE_RESULTS.md](../../../docs/06_KAGGLE_RESULTS.md)

## F — Phân tích source code

**main · ghép base predictions.** Prediction outer đi vào đúng các vị trí va. Holdout/test giữ riêng trục fold rồi mean qua axis=0 trước khi blend. [src/training/final_cv_ensemble.py](../../../src/training/final_cv_ensemble.py)

```python
oof[va, j], hold_folds[fold, :, j], test_folds[fold, :, j] = pred
```

Sau khi đi hết vòng lặp qua mọi fold, lấy mean theo trục fold:

```python
hold = hold_folds.mean(axis=0)
test_pred = test_folds.mean(axis=0)
```


**main · fit tầng meta.** Cross-fit tạo meta OOF, rồi xây meta cuối từ toàn OOF để dự đoán ngoài train. [src/training/final_cv_ensemble.py](../../../src/training/final_cv_ensemble.py)

```python
for tr, va in folds:
    meta = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    meta.fit(oof[tr], y[tr])
    meta_oof[va] = meta.predict_proba(oof[va])[:, 1]
meta = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
# Sau CV, fit meta model trên toàn bộ OOF để suy luận holdout/test.
meta.fit(oof, y)
```

## G — Sai lầm thường gặp

Bỏ ID trục hàng làm ma trận đúng shape nhưng nhãn lệch. Hàng T nhận mean qua fold trước khi gộp model theo implementation hiện tại. Cross-fit tầng meta không tự loại mọi đường phụ thuộc ở base. Nêu lợi ích của CV nhưng không suy rank CV thắng baseline cũ.

## H — Câu hỏi vấn đáp

**Cơ bản · Một hàng OOF là gì?**

Prediction từ bản base model không fit hàng đó.

*Hỏi tiếp.* Hàng test lấy mấy prediction?

**Hiểu · Linear meta khác probability blend ở điểm nào?**

Học hệ số và bias bằng loss, có thể âm. Probability blend dùng weight fixed không âm.

*Hỏi tiếp.* V5 khác meta cơ sở thế nào?

**Dự án · Tại sao có 20 base fit?**

5 fold nhân 4 stream trong CV Phase 1.

*Hỏi tiếp.* Ma trận N×4 và 5×T×4 dùng cho hai việc nào?

**Phản biện · Cross-fit meta C,D còn đọc nhãn C,D bằng cách nào?**

Nhãn qua base fit tạo OOF của A,B,E,F.

*Hỏi tiếp.* Cần thay thiết kế outer thế nào?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Nếu meta-validation A,B, liệt kê ai tạo OOF meta-train.
2. Holdout có 10 hàng, K=5, J=4. Viết shape.
3. So CV Rank và Probability CV theo AP holdout trong manifest.

## J — Tổng kết

Vẽ ID ở cả hai tầng trước khi gọi một phép đo là OOF. Tách mean fold, rank và meta để theo dấu chính xác code.

- [ ] Vẽ base fit cụ thể cho mọi hàng ví dụ.
- [ ] Tính prediction holdout qua mean và logistic meta.
- [ ] Giải thích được đường phụ thuộc gián tiếp bằng ID.

## Lời giải phần I

1. Meta-train C,D,E,F. OOF C,D tới từ base fit A,B,E,F; OOF E,F tới từ A,B,C,D.
2. Trước mean 5×10×4, sau mean 10×4. Sau combine H score là 10.
3. Probability AP 0.496107 nhỉnh hơn Rank 0.496070; AUC holdout thì Rank dẫn. Chọn theo tiêu chí AUC đã đặt.

[Tiếp tục O1](O1_V1_DIGIT_TARGET_ENCODING.md)
