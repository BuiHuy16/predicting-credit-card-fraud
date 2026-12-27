# E2 · Probability, rank và tìm trọng số

[Mục lục](00_INDEX.md) · [Bài trước · E1](E1_PHASE1_FEATURE_ENGINEERING.md) · [Bài sau · E3](E3_CV_ENSEMBLE_AND_STACKING.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Hai stream có cùng điểm AUC riêng vẫn có thể tạo blend khác nhau nếu score khác thang. Bài này tính bình quân xác suất và percentile rank trên cùng ID, rồi dùng lưới trọng số kiểm tra tại sao hai công thức chọn có thể khác.

**Tiên quyết.** [L5](L5_MLP_AND_MODEL_DIVERSITY.md), [D4](D4_METRICS_AND_CALIBRATION.md), [D2](D2_SPLITTING_CV_AND_LEAKAGE.md). **Thời lượng ước tính.** 110 phút bắt buộc và 40 phút mở rộng.

## B — Giải thích từ nền tảng

**Stream** là một cột prediction của một model cho tập hàng đã xác định. Nếu model A gắn score với id 7 ở dòng đầu và model B đặt id 8 ở dòng đầu, cộng theo vị trí nhầm score của hai giao dịch. Kiểm cùng ID, thứ tự, nhãn và split trước khi xếp cột thành ma trận.

Probability blend giữ độ lớn và khoảng cách giữa score. Rank blend chỉ giữ thứ tự, nên đổi score đơn điệu của một stream không ảnh hưởng rank của nó. Nếu stream XGB dùng một thang rộng hơn, probability có thể bị XGB chi phối nhiều hơn trực giác từ weight. Rank giảm hiệu ứng thang ấy nhưng mất thông tin chênh hẹp/rộng.

## C — Cơ sở toán học

Với k stream, $s_i=\sum_m w_m p_{im}$ và $\sum_m w_m=1$, các weight không âm. Optimized Rank và helper to_percentile_rank ở Phase 1 thay $p_{im}$ bằng $r_{im}=(\operatorname{rank}(p_{im})-1)/(n-1)$. Rank tăng dần từ 1, nếu hòa nhận vị trí trung bình. Script CV ensemble của Phase 1 dùng rank/n qua pandas pct=True. V6/V7 cũng dùng rank/n. Với cùng n và tổng weight 1, hai phép chuẩn hóa chỉ khác một biến đổi affine tăng của score blend cuối, nên giữ AUC khi chỉ đổi công thức chuẩn hóa và giữ nguyên các nguồn prediction.

Grid có bước 0.05. Đặt w=a/20, b/20, c/20, d/20. Nếu cả bốn dương, a+b+c+d=20 với a,b,c,d≥1. Đặt ba vạch ngăn vào giữa 20 đơn vị, có $\binom{19}{3}=969$ cách. Tính AUC cho từng vector trên tập chọn rồi lấy kết quả cao nhất theo quy tắc run.

### Chuyên sâu mở rộng

Vector weight nằm trên simplex. Helper generate_simplex_grid của repo hỗ trợ phần tử 0 và optimizer rank còn thử Nelder-Mead/coordinate updates; đó là đường so sánh có cơ chế rộng hơn. Không đánh đồng với grid dương 969 tổ hợp ghi trong manifest của submission Phase 1. AUC là hàm bậc thang của thứ tự score, nên tối ưu cục bộ không bảo đảm nghiệm tổng thể.

## D — Ví dụ thực hành

| ID | Stream 1 | Stream 2 | Mean probability | Rank 1 | Rank 2 | Mean rank |
|---|---:|---:|---:|---:|---:|---:|
| 7 | 0.90 | 0.10 | 0.50 | 1 | 0 | 0.50 |
| 8 | 0.60 | 0.15 | 0.375 | 0 | 1 | 0.50 |

Mean probability đưa 7 lên cao, rank hòa. Nếu stream 2 bị đảo ID và bạn cộng theo vị trí, cả hai cách đều đổi ngữ nghĩa. Để tính thêm tie, scores [0.1,0.2,0.2,0.9] có ranks gốc [1,2.5,2.5,4], chuẩn hóa theo Optimized Rank thành [0,0.5,0.5,1].

```python
from itertools import product
vectors = [(a, b, c, 20-a-b-c) for a, b, c in product(range(1, 20), repeat=3)
           if 20-a-b-c >= 1]
assert len(vectors) == 969
assert all(sum(v) == 20 and min(v) >= 1 for v in vectors)
print(len(vectors))
```

## E — Liên hệ với project

Thứ tự XGB, CatBoost, LGB, MLP. Probability ensemble chọn 0.40/0.30/0.25/0.05, AUC holdout 0.943525. Optimized Rank dùng 0.30/0.30/0.35/0.05, AUC 0.944010. Base candidates và feature cũng có khác biệt nên chưa quy mức tăng riêng cho phép rank. Private Kaggle của hai phương án là 0.94290 và 0.94245. Điểm nội bộ không bảo đảm cùng thứ tự khi qua tập ẩn. [experiments/comparison/ensemble_selection.json](../../../experiments/comparison/ensemble_selection.json) · [experiments/comparison/optimized_submission_manifest.json](../../../experiments/comparison/optimized_submission_manifest.json) · [docs/06_KAGGLE_RESULTS.md](../../../docs/06_KAGGLE_RESULTS.md)

## F — Phân tích source code

**to_percentile_rank.** Xác nhận 1D, ít nhất hai dòng và hữu hạn. Rank trung bình khi hòa rồi chia theo n−1, phù hợp bài tính D. [src/prediction/ensemble.py](../../../src/prediction/ensemble.py)

```python
def to_percentile_rank(probabilities: np.ndarray) -> np.ndarray:
    """Đổi dự đoán xác suất 1D thành percentile rank trong [0, 1]."""
    arr = np.asarray(probabilities, dtype=float)
    if arr.ndim != 1 or len(arr) < 2:
        raise ValueError("probabilities must be a 1D array with at least 2 elements.")
    if not np.isfinite(arr).all():
        raise ValueError("probabilities contain NaN or infinite values.")
    return (rankdata(arr, method="average") - 1.0) / float(len(arr) - 1)
```

## G — Sai lầm thường gặp

Rank 0.9 không mang ý nghĩa 90% fraud. Tập hàng thay đổi có thể đổi giá trị rank chuẩn hóa. Weight dương bắt buộc có nghĩa grid không thử phương án loại hẳn một stream. Không lấy điểm trên tập tune làm kiểm chứng độc lập.

## H — Câu hỏi vấn đáp

**Cơ bản · Rank cần score đã hiệu chuẩn không?**

Chỉ dùng thứ tự nên không đòi score là xác suất đã hiệu chuẩn.

*Hỏi tiếp.* Nếu nhiều score bằng nhau thì sao?

**Hiểu · Đổi hàm đẩy stream 1 theo thứ tự làm blend thế nào?**

Rank không đổi, probability có thể đổi vì khoảng cách score đổi.

*Hỏi tiếp.* Thử nâng score lên bình phương thì sao?

**Dự án · Vì sao 969 khác all simplex vectors?**

Manifest dùng bốn thành phần đều dương và mẫu số 20; helper tổng quát cho 0.

*Hỏi tiếp.* Khi cho 0 thì số cách là phân hoạch nào?

**Phản biện · Optimized Rank cao hơn ở validation có nói rank tốt nhất không?**

Ứng viên và feature đổi, tập Kaggle cho thứ tự khác. Cần kiểm cùng streams.

*Hỏi tiếp.* Giữ train/test ranks theo quy trình nào?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Từ bảng, dùng weight 0.6/0.4 tính hai score rank.
2. Dùng 0.6/0.4 cho probability.
3. Nếu n=4, so rank trung bình 2.5 theo hai công thức.

## J — Tổng kết

Giữ ID làm invariant, đặt tên phép scale và weight trước khi so AUC, kiểm manifest để phân biệt các tìm kiếm.

- [ ] Tính rank tie và probability blend.
- [ ] Đếm chính xác 969 và giải thích ràng buộc.
- [ ] Đọc được điểm holdout và Kaggle đúng từng blend.

## Lời giải phần I

1. ID7 0.6, ID8 0.4.
2. ID7 0.58, ID8 0.42.
3. Optimized Rank (2.5−1)/3=0.5. CV ensemble và V6/V7 2.5/4=0.625. Dùng đúng công thức khi khôi phục CSV.

[Tiếp tục E3](E3_CV_ENSEMBLE_AND_STACKING.md)
