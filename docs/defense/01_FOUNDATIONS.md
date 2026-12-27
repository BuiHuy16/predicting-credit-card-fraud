# Giai đoạn 0 · Nền tảng vừa đủ cho dự án

[Mục lục và lịch học](00_STUDY_ROADMAP.md). Các số trong bài tính tay là ví dụ tự tạo.

## F1 · Vector, ma trận, logit và gradient

**Mục tiêu · 40 phút · P1.** Dùng kiến thức lập trình và đại số phổ thông để đọc được phép tính của Logistic Regression và một Linear layer.

- Một hàng sau biến đổi là vector x, nhiều hàng xếp thành ma trận X. Với W có kích thước số đầu ra × số đầu vào, lớp tuyến tính tính Wx+b cho một hàng, hoặc XWᵀ+b cho batch. Logit z là giá trị thực. Sigmoid σ(z)=1/(1+exp(−z)) ánh xạ vào (0,1).
- Đạo hàm đo thay đổi cục bộ. Gradient gom các đạo hàm riêng theo từng tham số. Gradient descent cập nhật θ ← θ−η∇L(θ). η là learning rate. Batch gradient là trung bình gradient trên batch nếu loss lấy trung bình.
- **Ví dụ.** x=(2,1), w=(0.3,−0.4), b=0.1 cho z=0.3, p≈0.574. Với nhãn 1 và BCE, ∂L/∂z=p−1≈−0.426. Đạo hàm theo w=(−0.852,−0.426). Một bước với η=0.1 cho w≈(0.3852,−0.3574).

**Đọc code.** Xác định cách các lớp lấy kích thước vào/ra và kiểm tra shape khi forward. [FraudMLP](../../src/models/mlp.py)

**Tự kiểm.** Nếu y=0, dấu gradient đổi thế nào? Tính lại một bước, rồi giải thích vì sao dấu âm trong phép cập nhật có ý nghĩa. **Qua bài** khi tự tính đúng logit, gradient và shape cho batch 3 hàng × 2 feature, đầu ra 1 cột.

## F2 · Xác suất, phân phối, supervised learning và loss

**Mục tiêu · 35 phút · P1.** Từ F1, phân biệt nhãn, score, xác suất có điều kiện, tổn thất huấn luyện và metric đánh giá.

- Học có giám sát dùng cặp (x,y). Với binary classification, y∈{0,1}. Fraud rate là tỷ lệ dương, xấp xỉ E[Y]. P(Y=1∣X=x) phụ thuộc x. Standard deviation đo độ phân tán quanh mean, còn median ít nhạy hơn mean với giá trị cực lớn.
- BCE cho một hàng là −y·log(p)−(1−y)·log(1−p). Nó phạt mạnh dự đoán rất tự tin nhưng sai. Trong dự án, AUC đo xếp hạng và có thể dùng để chọn checkpoint, còn mạng tối ưu BCE bằng gradient.
- **Ví dụ.** Hai hàng có nhãn 1 nhận p=0.8 và 0.2, loss lần lượt ≈0.223 và 1.609. Trong 1.000 hàng có 17 fraud, dự đoán tất cả hợp lệ đạt accuracy 98,3% và recall 0.

**Đọc code.** Tìm `make_criterion` và `compute_metrics`, chỉ ra phần dùng logit và phần dùng score. [Loss](../../src/training/train_dl.py) · [Metric](../../src/evaluation/metrics.py)

**Tự kiểm.** Nếu hai model giữ cùng thứ tự score nhưng một model tự tin hơn, metric nào chắc chắn giữ nguyên? Hãy cho ví dụ BCE thay đổi. **Qua bài** khi phân biệt được tối ưu loss, chọn model và ra quyết định với threshold.

## F3 · Generalization và kiểm soát độ phức tạp

**Mục tiêu · 35 phút · P1.** Dùng F1–F2 để đọc learning curve và train–validation gap.

- Parameter được học, như trọng số w. Hyperparameter điều khiển quá trình, như depth, dropout, learning rate. Underfitting biểu hiện khi cả train lẫn validation đều yếu. Overfitting thường biểu hiện khi train tốt hơn nhiều hoặc tiếp tục tốt lên trong khi validation chững/giảm. Gap cũng có thể chịu ảnh hưởng bởi khác biệt dữ liệu và cách tính.
- Bias–variance là trực giác về sai lệch hệ thống và độ nhạy với mẫu fit. Trong minh họa squared error, kỳ vọng lỗi = bias² + variance + noise bất khả quy. Đây là mô hình tư duy, không phải công thức để tính độ lệch ROC-AUC từ một gap. L2 cộng λ‖w‖² vào mục tiêu. Depth limit, dropout và early stopping là các cách kiểm soát khác.
- **Ví dụ.** Một cây có AUC train/val 0.99/0.91, cây nông hơn 0.95/0.93. Nếu so cùng split, dữ liệu này ủng hộ cây nông hơn cho xếp hạng validation. Nó chưa cho biết kết quả trên khách hàng mới.

**Đọc nguồn.** Tìm chiều thay đổi của gap đối với LightGBM mở rộng và cách chọn epoch của MLP. [Gap ML](../04_MODEL_EVALUATION.md) · [Trainer](../../src/training/train_dl.py)

**Tự kiểm.** Nêu hai parameter, ba hyperparameter và vẽ một cặp learning curve có overfitting. **Qua bài** khi mô tả được early stopping và một giới hạn của kết luận từ holdout.
