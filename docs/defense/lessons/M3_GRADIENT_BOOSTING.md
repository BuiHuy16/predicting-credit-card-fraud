# M3 · Boosting và Gradient Boosting

[Mục lục](00_INDEX.md) · [Bài trước · M2](M2_DECISION_TREES_AND_RANDOM_FOREST.md) · [Bài sau · M4](M4_XGBOOST_AND_LIGHTGBM.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Nếu một cây hiện tại chấm fraud rất thấp, cây kế tiếp có thể bổ sung một mức đẩy điểm lên ở vùng đó. Boosting xây từng cây để cải thiện mục tiêu của ensemble hiện tại. Bạn sẽ tính lần cập nhật đầu tiên với binary log loss và theo dấu dự đoán sau hai cây.

**Tiên quyết.** [M2](M2_DECISION_TREES_AND_RANDOM_FOREST.md), [F2](F2_PROBABILITY_AND_LOSS.md). **Thời lượng ước tính.** 95 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

Thay vì fit nhiều cây độc lập, bắt đầu bằng một score chung. Ở mỗi lượt, tính mô hình sai theo hướng nào tại từng hàng. Một cây nhỏ sau đó được fit để đưa các hàng có hướng sửa tương tự vào cùng lá. Cộng một phần score của cây mới vào score cũ. **Learning rate** hay shrinkage làm mỗi cây đóng góp ít hơn. Các lượt lặp tiếp tục nhìn phiên bản mới của score.

Đại lượng để sửa không phải nhãn gốc. Khi p cao ở y=1, loss thay ít hơn nếu tăng thêm z. Khi p thấp ở y=1, cần lực đẩy mạnh hơn. Với y=0, lực sửa hướng ngược lại. Cây trong boosting có thể trả số âm, dương hoặc 0, vì nó đang điều chỉnh logit chứ chưa phải một classifier độc lập.

## C — Cơ sở toán học

Gọi $F_{m-1}(x)$ là logit trước lượt m và $h_m(x)$ là đầu ra của cây mới. $F_m=F_{m-1}+\eta h_m$. Từ F2, $\partial L/\partial F=p-y$. Hướng giảm loss là $r=y-p$. Lấy các r làm mục tiêu phụ (pseudo-residual) cho cây. Trong mô hình minh họa, mỗi lá lấy trung bình r của các hàng thuộc lá. Một số triển khai dùng bước tối ưu giá trị lá trực tiếp hoặc thống kê đạo hàm bậc hai, xem M4.

Với tỷ lệ dương 1/2, bắt đầu F₀=0, p=0.5. Nếu tỷ lệ 1/4, logit khởi tạo theo prior là ln(1/3)≈−1.099 trong minh họa BCE không trọng số. Từng thư viện có cơ chế khởi tạo riêng; đừng áp mặc định này cho mọi run.

### Chuyên sâu mở rộng

Negative gradient nằm trong không gian dự đoán của từng hàng. Cây là phép xấp xỉ hướng sửa bằng một hàm phù hợp cho nhiều hàng và dùng được cho hàng mới. Gradient Descent ở MLP tối ưu tham số đã có; boosting thêm một hàm mới vào tổng.

## D — Ví dụ thực hành

Dataset x=(1,2,3,4), y=(0,0,1,1), η=0.5. Bắt đầu F₀=0. Residuals lượt 1: [−0.5,−0.5,0.5,0.5]. Cây stump chọn ngưỡng 2.5 vì mỗi lá có residual như nhau. Lá trái −0.5, phải +0.5. Cộng η cho logit trái −0.25, phải +0.25. Sigmoid cho 0.4378 và 0.5622. Lượt 2 có residual trái −0.4378, phải +0.4378. Với cùng split, logit bên phải =0.25+0.5×0.4378≈0.4689. Với x mới=3.1 đi phải qua cả hai cây, p≈0.6151. Nếu x mới=1.4 đi trái cả hai, p≈0.3849. Mỗi cây học từ kết quả của lượt trước.

## E — Liên hệ với project

Phase 1 dùng ba triển khai GBDT. Giới hạn 1.000 cây hoặc lượt, LR 0.03 và early stopping 50 trên validation trong config cơ sở. XGBoost cơ sở ROC-AUC 0.942850 vượt Random Forest 0.924625 trên holdout cùng bảng run, không cô lập khác biệt do thuật toán vì cấu hình cũng khác. Mô hình nút ở D minh họa ý tưởng, code repo gọi thư viện để học và dùng logit nội bộ. [configs/ml.yaml](../../../configs/ml.yaml) · [docs/04_MODEL_EVALUATION.md](../../../docs/04_MODEL_EVALUATION.md)

## F — Phân tích source code

**MLPipeline.fit.** Truyền eval_set đã transform cho estimator. Tùy chọn early stopping dùng score validation qua nhiều cây để quyết định thời điểm dừng, khác với mục tiêu cập nhật từng cây. [src/models/ml.py](../../../src/models/ml.py)

```python
if self.model_name == "xgboost":
    self.estimator.set_params(early_stopping_rounds=early_stopping_rounds)
    self.estimator.fit(
        X_train_trans,
        y_train,
        eval_set=[(X_val_trans, y_val)],
        verbose=False,
    )
```

## G — Sai lầm thường gặp

Learning rate của boosting scale đóng góp cây, không phải bước Adam của MLP. Cộng xác suất cây con thường sai với mô hình cộng logit. AUC dùng đánh giá và có thể dừng; công thức y−p xuất phát từ log loss, không phải gradient của AUC.

## H — Câu hỏi vấn đáp

**Cơ bản · Một cây mới đọc mục tiêu gì?**

Hướng cần sửa từ dự đoán hiện tại, ví dụ y−p.

*Hỏi tiếp.* Nếu p=0.9, y=1 thì sửa bao nhiêu?

**Hiểu · Tại sao p phải tính lại sau mỗi cây?**

Vì logit tổng đổi, nên độ dốc loss cũng đổi.

*Hỏi tiếp.* Nếu giữ residual đầu qua mọi vòng thì sao?

**Dự án · Early stopping xem tập nào?**

Validation đã transform bằng train preprocessor trong run cơ sở.

*Hỏi tiếp.* Metric validation có được fit encoder không?

**Phản biện · η nhỏ có bảo đảm tốt hơn?**

Nó giảm đóng góp mỗi cây, có thể cần nhiều lượt và phải so trên cùng giao thức.

*Hỏi tiếp.* Giữ số cây cố định ảnh hưởng gì?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Nếu η=1 trong lượt 1, tính p bên phải.
2. Tại p=0.8, tính residual y=0 và y=1.
3. Cùng B=3 train rows, giá trị lá là −0.3,0.1,0.2 nếu đi chung một lá. Lấy trung bình r cho lá?

## J — Tổng kết

Học được hướng cập nhật từ loss rồi chia cây để xấp xỉ hướng đó; predict cộng mọi đóng góp trước sigmoid.

- [ ] Tính hai lượt boosting trên bảng.
- [ ] Phân biệt gradient loss và metric dừng.
- [ ] Tự kể bagging và boosting bằng thứ tự fit.

## Lời giải phần I

1. z=0.5, p≈0.6225.
2. −0.8 và 0.2.
3. Tổng 0 nên lá 0 trong xấp xỉ minh họa.

[Tiếp tục M4](M4_XGBOOST_AND_LIGHTGBM.md)
