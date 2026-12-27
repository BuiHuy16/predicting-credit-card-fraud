# M2 · Decision Tree, Bagging và Random Forest

[Mục lục](00_INDEX.md) · [Bài trước · M1](M1_LOGISTIC_REGRESSION.md) · [Bài sau · M3](M3_GRADIENT_BOOSTING.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Một lần thử CVV có thể vô hại, nhưng phản ứng có thể đổi khi giao dịch ở nước ngoài. Cây quyết định có thể chia dữ liệu thành các nhánh điều kiện. Bài này fit cây nhỏ bằng tay, rồi cho thấy random forest biến nhiều cây dễ dao động thành một dự đoán trung bình.

**Tiên quyết.** [M1](M1_LOGISTIC_REGRESSION.md), [D3](D3_PREPROCESSING_AND_ENCODING.md), [D4](D4_METRICS_AND_CALIBRATION.md). **Thời lượng ước tính.** 95 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

Ở một **nút**, cây giữ các hàng thoả những điều kiện đã đi qua. Một **split** như x≤2.5 chia hàng thành hai nhóm. Hai nhánh tiếp tục chia nếu tách thêm hữu ích và cấu hình cho phép. **Lá** là điểm dừng. P fraud ở lá có thể tính từ tỷ lệ lớp trong các hàng đi vào lá (có weight nếu dùng). Predict chỉ đi qua các điều kiện học sẵn.

Cây sâu có thể học quy tắc riêng cho vài hàng. **Bootstrap** là lấy mẫu có hoàn lại, nên một ID có thể lặp và ID khác có thể vắng. **Bagging** fit cây trên nhiều mẫu đó rồi gộp kết quả. Random Forest thêm lựa chọn ngẫu nhiên tập feature ứng viên tại mỗi nút để giảm việc mọi cây chọn đúng một feature mạnh như nhau. Mục tiêu là giảm độ dao động qua mẫu train.

## C — Cơ sở toán học

Nếu nút có tỷ lệ dương p, Gini $G=1-[p^2+(1-p)^2]$. Nút thuần p=0 hoặc 1 có G=0; p=0.5 có G=0.5. Gain=$G_\text{cha}-(n_LG_L+n_RG_R)/(n_L+n_R)$. Tỷ lệ $n_L/n$ khiến việc tạo một lá rất nhỏ thuần nhãn chưa chắc có gain lớn. Nếu mẫu có weights, dùng tổng weight để tính tỷ lệ/đóng góp thay vì số hàng thô.

Giả lập x=(1,2,3,4), y=(0,0,1,1). Nút gốc p=1/2. Ngưỡng 2.5 tạo hai nút thuần, gain 0.5. Ngưỡng 1.5 cho trái một âm G=0, phải [0,1,1] có G=4/9, gain 0.5−(3/4)(4/9)=1/6. Chọn 2.5 nếu cả hai ứng viên được xét và điều kiện min samples cho phép.

### Chuyên sâu mở rộng

Nếu T cây có cùng variance σ² và tương quan cặp ρ ở một hàng, variance của trung bình là σ²[ρ+(1−ρ)/T]. Có T hạng phương sai và T(T−1) hạng hiệp phương sai khi khai triển. Tăng T giảm phần 1/T, còn cây tương quan cao giữ một phần dao động lớn. Đây là trực giác cho việc ngẫu nhiên hóa feature.

## D — Ví dụ thực hành

Từ dữ liệu C, dựng cây A bằng ngưỡng 2.5. Cây A predict x=2.8 sang phải, p=1. Giả sử cây B nhận bootstrap các ID [1,2,4,4]. Nếu ứng viên ngưỡng là trung điểm giữa giá trị 2 và 4, cây chọn 3 và x=2.8 sang trái, p=0. Hai cây bỏ phiếu xác suất trung bình (1+0)/2=0.5. Nếu thêm cây C dự đoán 0.25 thì forest cho (1+0+0.25)/3≈0.4167. Dữ liệu nhỏ cố ý cho thấy việc thay mẫu làm đổi ngưỡng.

## E — Liên hệ với project

Run Random Forest trong Phase 1 dùng 100 cây, max_depth=12, min_samples_split=10, min_samples_leaf=5 và balanced_subsample. Train ROC-AUC 0.965167 và validation 0.924625, AP holdout 0.357432. Gap gợi ý xem độ phức tạp và hiệu quả trên split giữ lại. XGBoost đạt kết quả cao hơn trong bảng cùng holdout. Dữ liệu minh họa ở C không qua được min_samples thật. [configs/ml.yaml](../../../configs/ml.yaml) · [experiments/evaluation/model_analysis/ml_train_validation_gap.csv](../../../experiments/evaluation/model_analysis/ml_train_validation_gap.csv)

## F — Phân tích source code

**build_model.** Preprocessor của cây bỏ scaling số, encode chuỗi. Cấu hình mặc định và user_params ghép trước khi tạo estimator. balanced_subsample đặt trọng số lớp theo mẫu bootstrap. [src/models/ml.py](../../../src/models/ml.py)

```python
elif model_name == "random_forest":
    preprocessor = make_tree_preprocessor()
    default_params = {
        "n_estimators": 100,
        "max_depth": 12,
        "min_samples_split": 10,
        "min_samples_leaf": 5,
        "n_jobs": -1,
        "random_state": random_seed,
    }
    if handle_imbalance:
        default_params["class_weight"] = "balanced_subsample"
    default_params.update(user_params)
    estimator = RandomForestClassifier(**default_params)
    return MLPipeline(
```

## G — Sai lầm thường gặp

Một node thuần không bảo đảm quy tắc bền trên dữ liệu mới. Bagging fit cây song song hoặc độc lập, boosting fit nối tiếp. Với classifier forest, nói trung bình xác suất của cây sẽ sát với predict_proba hơn chỉ nói đa số nhãn.

## H — Câu hỏi vấn đáp

**Cơ bản · Nút và lá khác nhau ra sao?**

Nút chia bằng điều kiện. Lá chứa dự đoán và dừng đường đi.

*Hỏi tiếp.* Một hàng mới ghé mấy lá mỗi cây?

**Hiểu · Vì sao tách thuần có gain cao?**

Giảm lượng pha trộn nhãn từ nút cha tới hai nút con theo trọng số.

*Hỏi tiếp.* Nếu một lá rất nhỏ thì gain có thể thế nào?

**Dự án · max_depth và min_samples_leaf tác động khác nhau thế nào?**

Một cái giới hạn đường đi, cái kia giới hạn số hàng tối thiểu của lá.

*Hỏi tiếp.* Đổi cái nào có thể chặn nhóm quá nhỏ?

**Phản biện · Tăng số cây giải quyết mọi gap không?**

Giảm dao động có thể có lợi, còn cây tương quan và bias vẫn giới hạn.

*Hỏi tiếp.* Em đo gain cùng split và metric nào?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Thử ngưỡng 3.5 ở dữ liệu C.
2. Với x=2, cây A và B đi đâu?
3. Nếu min_samples_leaf=3, có thể chia bốn hàng thành hai lá không?

## J — Tổng kết

Đọc một forest bằng cách đọc cây, cách tạo mẫu và phép trung bình. So với boosting ở bài kế tiếp để hiểu thứ tự fit.

- [ ] Tính Gini và gain hai split.
- [ ] Tự đi qua cây và gộp xác suất.
- [ ] Giải thích bootstrap và ngẫu nhiên hóa feature.

## Lời giải phần I

1. Gain cũng 1/6 do trái [0,0,1], phải [1].
2. Cả hai sang trái, trung bình 0 theo cây hai lá thuần.
3. Không đủ ít nhất ba hàng ở cả hai phía.

[Tiếp tục M3](M3_GRADIENT_BOOSTING.md)
