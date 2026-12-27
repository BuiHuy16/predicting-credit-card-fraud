# C3 · Ngoại suy, đối chiếu nguồn và phản biện

[Mục lục](00_INDEX.md) · [Bài trước · C2](C2_BOOTSTRAP_AND_SELECTION_BIAS.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Kết quả đủ để bảo vệ đóng góp của bài tập: xây pipeline, đánh giá các phiên bản và lý giải kỹ thuật. Để trả lời một phản biện về áp dụng ngân hàng hoặc nguồn mâu thuẫn, cần nêu đúng bằng chứng, giới hạn và phép kiểm tiếp theo.

**Tiên quyết.** [C1](C1_READING_AND_COMPARING_RESULTS.md), [C2](C2_BOOTSTRAP_AND_SELECTION_BIAS.md), [I3](I3_ARTIFACTS_AND_REPRODUCIBILITY.md), [D1](D1_DATA_AND_EDA.md). **Thời lượng ước tính.** 95 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

**External validity** hỏi kết luận có chuyển được sang bối cảnh khác không. Số liệu Kaggle thuộc cuộc thi. Dữ liệu vận hành có thể khác theo mùa, merchant, kênh hoặc hành vi kẻ gian. Khi feature như merchant_risk_score được tạo sau thời điểm cần quyết định, validation có thể trông tốt dù pipeline thật không dùng được feature đó. Cần thêm timestamp giao dịch, group ID đáng tin và provenance của feature.

**Ablation** là đo ảnh hưởng của một thành phần bằng cách so cùng pipeline khi giữ/bỏ thành phần đó theo thiết kế. Tách thay digit encoding khỏi thay mô hình để đo đúng cái muốn hỏi. Còn threshold vận hành phải dựa trên mục tiêu, calibration nếu dùng xác suất và giới hạn xử lý cảnh báo. Không tuyên bố ngưỡng 0.50 của bảng học phần là ngưỡng nghiệp vụ.

## C — Cơ sở toán học

Một hàm chi phí minh họa $C(t)=c_{FN}FN(t)+c_{FP}FP(t)$. $t$ là ngưỡng, c là chi phí giả định cho từng loại lỗi. Nếu FN=1.626 và FP=252, chi phí giả định $c_{FN}=100,c_{FP}=1$ cho $C=100\times1626+252=162852$. Hai chi phí không lấy từ ngân hàng thực tế. Thông tin dự án chỉ có số lỗi và threshold ở bảng, chưa biết cost thực.

Nếu p đã hiệu chuẩn và một quyết định chỉ có hai chi phí đó, chi phí kỳ vọng của báo fraud là $(1-p)c_{FP}$, còn không báo là $pc_{FN}$. Chọn báo khi $(1-p)c_{FP}<p c_{FN}$, hay $p>c_{FP}/(c_{FP}+c_{FN})$. Với 1 và 100, t≈0.0099. Công thức giả định xác suất đáng tin, chi phí cố định, không có công suất hữu hạn. Không cắm rank score vào công thức rồi dùng kết quả như ngưỡng đã kiểm chứng.

### Chuyên sâu mở rộng

Mô phỏng deployment tốt hơn cần một outer period giữ riêng, mô hình/encoder chỉ fit dữ liệu có sẵn trước đó. Nếu mục tiêu generalization theo khách hàng mới, có thể giữ toàn khách hàng ở cùng phía. Với dự án hiện tại chưa xác minh metadata. Từng giải pháp trả lời mục tiêu khác nhau, tránh tạo split giả định từ id tăng dần.

## D — Ví dụ thực hành

Ví dụ 10 hàng có 2 fraud và công suất xử lý 3 cảnh báo. Ngưỡng cao tạo TP=1, FP=0, FN=1. Ngưỡng thấp cho TP=2, FP=3, FN=0. Với cFN=10,cFP=2, chi phí lần lượt 10 và 6. Nhưng ngưỡng thấp tạo 5 cảnh báo, vượt công suất. Cần chọn một ngưỡng khác hoặc làm top-k/ràng buộc volume rồi đánh giá. Khi phản biện, bắt đầu bằng điều kiện cụ thể trước khi đưa công thức vào kết luận.

## E — Liên hệ với project

| Trường hợp | Phát biểu có căn cứ |
|---|---|
| Tree one-hot trong tài liệu cũ | Source và LaTeX hiện ghi ordinal cho tree Phase 1. Transformer của run quyết định hành vi run cụ thể. |
| Log predict ML ghi “OOF” | Mode config dùng split.X_validation, nên gọi prediction holdout cố định. |
| Optimized Rank AP | Manifest export 0.4961603336, manifest CV ghi lại mốc trước 0.4961579350. Chưa xác minh nguyên nhân chênh. |
| Summary CV/V5/V7 cũ ghi chưa nộp | Phản ánh thời điểm run/export. Bảng Kaggle hiện ghi điểm và ảnh tương ứng. |
| Tái lập | Saved predictions dựng lại checksum CSV đã kiểm, dữ liệu raw gốc không có trong checkout khảo sát. Không suy ra end-to-end training đã tái lập. |
| Phạm vi học phần | Đã có báo cáo và minh chứng Kaggle. Rubric, lịch, trạng thái nộp và kết quả chấm học phần chưa xác minh. |

Nếu được hỏi điều tốt nhất của nhóm, trả lời về giao thức chung và các điểm quan sát trên 12 submission. Sau đó nêu holdout dùng lại, public exposure, CI ở V5 và khả năng chuyển sang ngân hàng là các mức giới hạn khác nhau. [docs/03_MODEL_IMPLEMENTATION.md](../../../docs/03_MODEL_IMPLEMENTATION.md) · [src/models/ml.py](../../../src/models/ml.py) · [src/prediction/predict_ml.py](../../../src/prediction/predict_ml.py) · [experiments/comparison/optimized_submission_manifest.json](../../../experiments/comparison/optimized_submission_manifest.json) · [experiments/comparison/final_cv_ensemble_seed42/manifest.json](../../../experiments/comparison/final_cv_ensemble_seed42/manifest.json) · [reports/main.pdf](../../../reports/main.pdf) · [context.md](../../../context.md)

## F — Phân tích source code

**run_prediction_from_config · phạm vi đo.** Trong nguồn predict, chính tên dữ liệu truyền vào xác định phép đo holdout. So với mô tả log và tài liệu trước khi chọn từ để trình bày. [src/prediction/predict_ml.py](../../../src/prediction/predict_ml.py)

```python
val_probs = pipeline.predict_fraud_probability(split.X_validation)
if not np.isfinite(val_probs).all():
    raise ValueError("Validation probabilities contain NaN or infinite values.")
if (val_probs < 0.0).any() or (val_probs > 1.0).any():
    raise ValueError("Validation probabilities fall outside the [0, 1] range.")

val_metrics = compute_metrics(split.y_validation, val_probs, threshold=threshold)
```

## G — Sai lầm thường gặp

Hạn chế là ranh giới suy luận, không tự biến thành lỗi triển khai. Không khẳng định AUC 0.95 cho phép chặn tự động. Không né câu hỏi bằng cách chỉ nói 'thiếu dữ liệu'; hãy nêu dữ liệu cụ thể và phép kiểm tương ứng.

## H — Câu hỏi vấn đáp

**Cơ bản · Điểm Kaggle chứng minh gì?**

Khả năng xếp hạng trong dữ liệu cuộc thi theo metric Kaggle.

*Hỏi tiếp.* Có suy ra recall vận hành từ đó không?

**Hiểu · Tại sao ID không thay timestamp đáng tin?**

ID liên tục có thể là thứ tự file hoặc quy trình sinh dữ liệu, chưa chứng minh thời điểm.

*Hỏi tiếp.* Nếu có timestamp, chia như thế nào?

**Dự án · Nếu tài liệu ghi một encoder nhưng code khác thì sao?**

Đối chiếu factory, config, run artifact và báo cáo; nói rõ thời điểm nguồn.

*Hỏi tiếp.* Nguồn nào xác nhận tree ordinal?

**Phản biện · Nếu làm nghiên cứu lại, em ưu tiên cải thiện gì?**

Chọn một vùng đánh giá chưa dùng tuning, sau đó xác minh feature availability và ablation theo mục tiêu.

*Hỏi tiếp.* Nếu mục tiêu là vận hành thay vì nghiên cứu thì thêm gì?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Nếu cFP tăng từ 2 lên 5 ở D, so hai phương án.
2. Lập kế hoạch ablation cho digit features.
3. Viết đoạn bảo vệ 90 giây về kết quả.

## J — Tổng kết

Một câu trả lời vững có kết luận, phép đo, nguồn và ranh giới. Sau bài này hãy luyện tự trình bày và mở code theo yêu cầu.

- [ ] Nêu được ba điều kiện để suy rộng sang thực tế.
- [ ] Đối chiếu được hai ví dụ nguồn mâu thuẫn.
- [ ] Hoàn thành một câu phản biện bằng số liệu và giới hạn.

## Lời giải phần I

1. Ngưỡng cao chi phí 10, thấp 15 và vẫn vượt công suất. Theo giả định mới thì cao hợp hơn trong hai phương án.
2. Giữ cùng fold, cùng estimator, so raw và raw+digit với preprocessing fit trong fold, chọn trong train và chấm ngoài.
3. Nêu dự án ranking, holdout chung, trước refit V1–V5, V6/V7 thắng ở hai bảng khác, không có holdout độc lập sau refit, và một phép kiểm cần thiết để áp dụng thực tế.

[Quay về mục lục](00_INDEX.md)
