# M5 · CatBoost và so sánh Phase 1

[Mục lục](00_INDEX.md) · [Bài trước · M4](M4_XGBOOST_AND_LIGHTGBM.md) · [Bài sau · L1](L1_MLP_ARCHITECTURE.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Một category rất ít giao dịch dễ khiến thống kê nhãn lộ đáp án. CatBoost nổi tiếng vì những kỹ thuật xử lý phụ thuộc nhãn theo thứ tự. Bạn cần giải thích nguyên lý đó, rồi đối chiếu thực tế: Phase 1 của repo đưa trước các chuỗi qua transformer.

**Tiên quyết.** [M4](M4_XGBOOST_AND_LIGHTGBM.md), [M1](M1_LOGISTIC_REGRESSION.md), [D3](D3_PREPROCESSING_AND_ENCODING.md). **Thời lượng ước tính.** 85 phút bắt buộc và 30 phút mở rộng.

## B — Giải thích từ nền tảng

Đặt các hàng theo một hoán vị ngẫu nhiên. Khi tạo thống kê category cho hàng thứ i, chỉ dùng các hàng cùng nhóm đứng trước nó. Đó là trực giác của **ordered target statistics**. Nếu thống kê nhìn chính nhãn hiện tại, model dễ học một lối tắt. Khi predict hàng mới, có thể dùng thống kê từ tập train đã biết nhãn.

**Ordered boosting** liên quan đến cách ước lượng residual bằng mô hình được huấn luyện trên dữ liệu trước hàng trong hoán vị, nhằm giảm prediction shift. Đây là ý tưởng khác với feature từ category. Cây đối xứng (oblivious tree) thường áp một điều kiện giống nhau cho mọi nút tại cùng độ sâu. Một đường đi qua hai điều kiện sinh một trong bốn lá. Cấu trúc này dễ đọc theo chuỗi các quyết định nhị phân.

## C — Cơ sở toán học

Minh họa ordered statistic $t_i=(s_{<i}+\alpha p)/(n_{<i}+\alpha)$. Các chỉ số $<i$ chỉ prefix cùng nhóm. Với nhóm A ở ba vị trí có y=[1,0,1], prior cố định p=0.25 và α=2: hàng đầu được 0.25; hàng thứ hai có 1 fraud, một hàng trước, nhận (1+0.5)/3=0.5; hàng thứ ba có 1 fraud và hai hàng trước, nhận 1.5/4=0.375. Hàng mới A nhận (2+0.5)/5=0.5 từ cả ba hàng. Ví dụ chỉ dùng một prior giả lập; thư viện có nhiều cấu hình thống kê và hoán vị.

### Chuyên sâu mở rộng

Một cây đối xứng depth 2 dùng điều kiện a ở tầng đầu cho mọi hàng, điều kiện b ở tầng sau cho cả hai nhánh. Hai bit a,b quyết định chỉ số lá. Cây tự do có thể chọn b khác ở từng nhánh. Cấu trúc đối xứng hạn chế không gian tìm kiếm, còn chất lượng phải đo theo dữ liệu.

## D — Ví dụ thực hành

Giả sử trong tập nhỏ, ba hàng A có nhãn 1,0,1 như C và một hàng B có nhãn 0. B chưa có lịch sử nên nhận prior 0.25. Chọn stump minh họa ngưỡng t=0.30 và residual từ p=0.5. Nhóm t≤0.30 gồm A đầu residual +0.5 và B −0.5, điểm lá 0. Nhóm phải gồm A hai (−0.5) và A ba (+0.5), trung bình 0. Stump này không cải thiện theo residual trung bình. Thử thêm feature retry với giá trị 2 cho hai fraud và 0 cho hai âm, ngưỡng 1 cho hai lá −0.5/+0.5. Nếu chọn stump retry và η=0.4, hàng mới retry=2 nhận logit 0.2, p≈0.55. Ví dụ mô phỏng cách ứng viên khác nhau hữu ích, không tái hiện toàn bộ CatBoost.

## E — Liên hệ với project

Builder Phase 1 gọi make_tree_preprocessor trước CatBoostClassifier. Category đã đổi sang số theo code hiện tại; không truyền cat_features để dùng trực tiếp ordered statistics native trong pipeline này. YAML không đặt boosting_type riêng. Cấu hình 1.000 iterations, depth 6, LR 0.03, early stopping 50. Run holdout ROC-AUC 0.942661, AP 0.492784. AP nhỉnh hơn XGBoost mở rộng 0.492438 ở bảng này, còn AUC thấp hơn. Vì vậy nêu cả tiêu chí và model so. Phase 2 có các screen riêng, cần truy đúng code từng nhánh. [configs/ml.yaml](../../../configs/ml.yaml) · [reports/main.tex](../../../reports/main.tex) · [experiments/evaluation/model_analysis/ml_train_validation_gap.csv](../../../experiments/evaluation/model_analysis/ml_train_validation_gap.csv)

## F — Phân tích source code

**build_model.** Nếu chọn CatBoost thì dựng preprocessor cây trước. Những dòng sau tạo estimator từ tham số config. Không mô tả pipeline này như nhận trực tiếp cột chuỗi. [src/models/ml.py](../../../src/models/ml.py)

```python
elif model_name == "catboost":
    if not HAS_CATBOOST or CatBoostClassifier is None:
        raise ImportError(
            "catboost is not installed. Please install it using 'pip install catboost'."
        )
    preprocessor = make_tree_preprocessor()
    default_params = {
```

## G — Sai lầm thường gặp

Không dùng tên ordered statistics để nói mọi lượt CatBoost trong repo đều xử lý category native. Không coi AP cao hơn làm AUC cao hơn. Chọn comparator cùng tập và nêu model nào đóng góp tốt khi đứng riêng, model nào là nguồn diversity trong ensemble.

## H — Câu hỏi vấn đáp

**Cơ bản · Ordered statistics học gì cho hàng đầu?**

Không có lịch sử nhóm nên dùng prior.

*Hỏi tiếp.* Khi nào nhãn hàng đầu được dùng?

**Hiểu · Ordered boosting khác ordered encoding ra sao?**

Một cái xử lý cách ước lượng hướng sửa, cái kia làm feature từ prefix nhãn.

*Hỏi tiếp.* Pseudo-residual ở boosting thường là gì?

**Dự án · Vì sao không quy AP CatBoost cho xử lý chuỗi native?**

Chuỗi đã qua tree preprocessor; không có cat_features ở pipeline cơ sở.

*Hỏi tiếp.* Em mở code nào để xác nhận?

**Phản biện · Nếu thử native, thiết kế so sánh ra sao?**

Cố định split, preprocessing các cột khác, ngân sách tuning và so AUC/AP.

*Hỏi tiếp.* Xác định ảnh hưởng của đổi encoder như thế nào?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Đổi nhãn A thứ hai từ 0 thành 1. Tính encoding hàng hai và ba.
2. Depth 2 đối xứng có tối đa mấy lá?
3. Nếu cần chọn theo AP giữa CatBoost và XGB mở rộng ở bảng Phase 1?

## J — Tổng kết

Đối chiếu khái niệm ordered với đường đi feature thực tế. Bảo vệ lựa chọn theo metric thay vì theo tên thuật toán.

- [ ] Tính đúng ordered encoding qua ba vị trí.
- [ ] Mô tả cây đối xứng, gradient và đầu vào thật.
- [ ] So kết quả CatBoost với XGB đúng metric.

## Lời giải phần I

1. Hàng hai không đổi 0.5 vì chưa thấy nhãn nó. Hàng ba nhận (2+0.5)/4=0.625.
2. Bốn lá từ hai quyết định nhị phân.
3. CatBoost 0.492784 nhỉnh hơn 0.492438 trên holdout. Chênh nhỏ và metric khác AUC.

[Tiếp tục L1](L1_MLP_ARCHITECTURE.md)
