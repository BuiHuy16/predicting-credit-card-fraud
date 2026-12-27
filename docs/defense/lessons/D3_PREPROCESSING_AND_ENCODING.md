# D3 · Tiền xử lý, target encoding và class weight

[Mục lục](00_INDEX.md) · [Bài trước · D2](D2_SPLITTING_CV_AND_LEAKAGE.md) · [Bài sau · D4](D4_METRICS_AND_CALIBRATION.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Một mô hình không thể nhân trực tiếp chữ Gift với trọng số. Điền ô thiếu hay mã hoá nhóm cũng tạo ra những con số được học từ dữ liệu. Mục tiêu là tính tay từng bước và biết cột nào nhận thông tin nhãn theo đúng fold.

**Tiên quyết.** [D2](D2_SPLITTING_CV_AND_LEAKAGE.md), [F2](F2_PROBABILITY_AND_LOSS.md). **Thời lượng ước tính.** 95 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

**Fit** là học quy tắc như median, danh sách category hoặc trung bình nhãn. **Transform** áp dụng quy tắc đã cố định lên hàng. Nếu train có amount [2,4,9], median 4. Ô thiếu ở validation được điền 4 ngay cả khi validation có một giao dịch 100. Với category, mode là giá trị thường gặp. Sau điền, one-hot tạo một cột chỉ báo cho từng nhóm. Ordinal dùng một mã nguyên. Nếu A=0, B=1, C=2 thì cây có thể chia ≤0.5, nhưng thứ tự mã chưa phải thứ tự mức rủi ro. Với encoder tree, category mới được đặt −1, với one-hot bỏ qua nhóm lạ thì nhóm cột đó là toàn 0.

Target encoding thử một ý khác: nếu một nhóm có nhiều fraud, cung cấp tỷ lệ nhãn làm feature. Nhóm một hàng y=1 nguy hiểm vì feature bằng chính y khi không tách fold. **Smoothing** kéo tỷ lệ về mức chung nhằm giảm cực trị ở nhóm ít hàng. OOF để bỏ nhãn hàng cần mã hoá, smoothing để giảm biến động, hai cơ chế xử lý hai vấn đề.

## C — Cơ sở toán học

**Scaling.** $z=(x-\mu)/s$, μ và s là mean và độ lệch chuẩn đã fit. Nếu μ=10, s=2, giá trị 14 cách mean hai độ lệch chuẩn nên z=2. Khi dự đoán, dùng lại μ,s để trọng số đã học gặp cùng hệ đơn vị. Cây phân ngưỡng dựa trên thứ tự nên thường không cần đổi thang này.

**Target encoding làm mượt.** $t_g=(S_g+\alpha p)/(n_g+\alpha)$ với $S_g$ là số dương nhóm, $n_g$ số hàng, p tỷ lệ dương ở phần fit mapping, α số quan sát giả định theo prior. Ví dụ nhóm có hai fraud trên bốn hàng, prior 0.02 và α=20. Tử số 2+0.4=2.4, mẫu 24 nên t=0.10. Nó nằm giữa 0.02 và 0.5. Nếu nhóm chưa thấy, giá trị dự phòng là prior.

Khi dùng positive class weight q trong BCE, hạng dương nhân q. Với p=0.5, q=10, hàng y=1 góp khoảng 6.931 còn hàng y=0 khoảng 0.693. Đây là thay đổi loss, không phải lấy mẫu thêm. Hai phương pháp có thể cho hiệu ứng xác suất và quyết định ngưỡng khác nhau.

### Chuyên sâu mở rộng

Weight cân bằng cho Logistic trong repo đặt theo tùy chọn balanced. Run MLP bật weighting dùng n âm/n dương từ train. Đừng dùng một công thức cho mọi estimator. Target encoding có thể có chênh phân phối vì OOF mapping học trên ít hàng hơn mapping dùng khi suy luận. Đo sự khác biệt thay vì đưa nhãn hàng vào mapping cho thuận tiện.

## D — Ví dụ thực hành

Dùng outer train từ bài D2, giờ C=(Gift,0), D=(Market,1), E=(Gift,1), F=(Market,0). Inner [C,D] học từ [E,F], và ngược lại. Cho α=2 để dễ tính.

| Hàng nhận encoding | Hàng dùng học | Prior | Giá trị |
|---|---|---:|---:|
| C Gift | E,F | 0.5 | (1+1)/3=2/3 |
| D Market | E,F | 0.5 | (0+1)/3=1/3 |
| E Gift | C,D | 0.5 | (0+1)/3=1/3 |
| F Market | C,D | 0.5 | (1+1)/3=2/3 |
| A Gift ở outer validation | C,D,E,F | 0.5 | (1+1)/4=1/2 |
| T nhóm chưa thấy | C,D,E,F | 0.5 | prior=1/2 |

Estimator nhận bốn encoding ở trên khi fit cùng y của C–F. Giá trị của C được học từ E,F, không phải từ nhãn 0 của C. Khi phục vụ A, mapping dành cho inference dùng toàn outer train. Đổi label A không được làm thay đổi encoding A.

## E — Liên hệ với project

Phase 1 fit thống kê feature trong MLFeatureEngineer. Smoothed encoding sử dụng α=20, OOF theo các inner fold, rồi full-train mapping cho validation/test. Digit Phase 2 dùng α=30. Logistic và MLP có median, scaling số và one-hot. Nhánh tree hiện dùng ordinal và unknown −1. Tài liệu triển khai cũ mô tả tree one-hot, trong khi source hiện tại và LaTeX ghi ordinal. Khi nói về một run, truy đúng transformer đã lưu. Cấu hình MLP weighted đạt recall 0.855 tại ngưỡng 0.50, có 17.173 FP. Kết quả chưa nói được calibration tối ưu. [docs/03_MODEL_IMPLEMENTATION.md](../../../docs/03_MODEL_IMPLEMENTATION.md) · [reports/main.tex](../../../reports/main.tex) · [experiments/evaluation/model_analysis/dl_validation_threshold_metrics.csv](../../../experiments/evaluation/model_analysis/dl_validation_threshold_metrics.csv)

## F — Phân tích source code

**make_tree_preprocessor.** Bộ mã hoá giữ số cột chuỗi theo dạng ordinal, có giá trị dự phòng −1. [src/models/ml.py](../../../src/models/ml.py)

```python
OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1,
),
```


**_smoothed_target_mapping.** Theo dõi priors, category và train target trong bảng group. Sau bước đếm, tử số có smoothing và mapping được tái sử dụng khi transform. [src/models/ml_features.py](../../../src/models/ml_features.py)

```python
def _smoothed_target_mapping(
    categories: pd.Series,
    target: np.ndarray,
    prior: float,
) -> dict[str, float]:
    grouped = pd.DataFrame(
        {
            "category": categories.astype(str).to_numpy(),
            "target": target,
        }
    ).groupby("category", sort=False)["target"].agg(["sum", "count"])
```

## G — Sai lầm thường gặp

Fit encoder trên toàn bộ dữ liệu để thống nhất cột làm lẫn phạm vi fit. Điền category số 0 không giống one-hot toàn 0. Cân bằng lớp trên validation làm thay đổi bài toán mà metric đang đo, dù mô hình giữ nguyên.

## H — Câu hỏi vấn đáp

**Cơ bản · Transform có học lại mean không?**

Transform dùng đúng mean của phần fit.

*Hỏi tiếp.* Validation có outlier lớn thì mean thay đổi không?

**Hiểu · Tại sao smoothing không thay OOF?**

Smoothing làm nhẹ ảnh hưởng nhãn nhưng vẫn có thể chứa y của chính hàng.

*Hỏi tiếp.* Singleton y=1 với α hữu hạn vẫn bị ảnh hưởng ra sao?

**Dự án · CatBoost Phase 1 có dùng category native không?**

Pipeline xử lý category trước estimator; source hiện tại dùng ordinal.

*Hỏi tiếp.* Nếu báo cáo cũ ghi one-hot em trích nguồn nào?

**Phản biện · Tại sao weighting không chắc tăng ROC-AUC?**

Nó đổi loss và phân phối score; AUC chỉ tăng nếu xếp nhiều cặp đúng hơn.

*Hỏi tiếp.* Đổi threshold thuần có thể đạt recall tương tự không?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Trong bảng D, thay α=0 và tính C, A.
2. Với μ=20, s=5, tính z của 10 và 25.
3. Nhóm mới phải được encode thành gì trong hai cách one-hot và TE?

## J — Tổng kết

Gắn mỗi thống kê với tập dùng để học. Encoder tạo ý nghĩa số, OOF bảo vệ ranh giới nhãn, weighting đổi mục tiêu.

- [ ] Tự vẽ hai inner folds và tính từng dòng encoding.
- [ ] Phân biệt one-hot, ordinal và smoothed target encoding.
- [ ] Tìm được sự khác nhau giữa lớp có weight và phép lấy mẫu.

## Lời giải phần I

1. C từ E,F có Gift dương 1/1=1; A dùng C–F có Gift 1/2=0.5.
2. −2 và 1.
3. One-hot nhóm đó toàn 0 theo handle_unknown ignore. TE về prior của phần fit mapping.

[Tiếp tục D4](D4_METRICS_AND_CALIBRATION.md)
