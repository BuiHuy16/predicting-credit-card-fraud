# I2 · Prediction, Integration và submission contract

[Mục lục](00_INDEX.md) · [Bài trước · I1](I1_DATA_TO_METRICS.md) · [Bài sau · I3](I3_ARTIFACTS_AND_REPRODUCIBILITY.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Submission sai ID có thể hoàn toàn đúng định dạng và vẫn cho điểm tệ. Integration là nơi phải bảo đảm mô hình, tiền xử lý và các cột prediction khớp cả feature lẫn hàng. Bài này cho bạn một kịch bản truy lỗi từng bước.

**Tiên quyết.** [I1](I1_DATA_TO_METRICS.md), [L3](L3_TRAINING_LOOP_AND_CHECKPOINTS.md), [E2](E2_PROBABILITY_RANK_AND_SEARCH.md), [E3](E3_CV_ENSEMBLE_AND_STACKING.md). **Thời lượng ước tính.** 105 phút bắt buộc và 40 phút mở rộng.

## B — Giải thích từ nền tảng

Predict DL cần ba hợp phần của cùng run: YAML runtime, checkpoint chứa kiến trúc và weight, preprocessor fit sẵn. Nếu model cần 54 features sau transform, đổi thứ tự category có thể giữ shape mà làm hỏng ngữ nghĩa. Code kiểm feature_order trong metadata và so với transformer. Test chỉ transform. Mỗi batch chạy model.eval, sigmoid cho vector score; build_submission ghép với IDs dự kiến và validate.

Predict ML theo cấu hình chọn run theo metric từ bảng kết quả, nạp joblib có pipeline đã fit và dự đoán. Mode này còn tính lại validation cố định để so kết quả, log có chỗ gọi “OOF”. Code dùng split.X_validation, nên gọi nó là dự đoán holdout. Integration đọc từng file val/test theo run, kiểm thứ tự ID, nhãn val, tính hữu hạn và miền score, rồi mới tạo các cột ensemble.

**Contract file nộp.** Hai cột id,is_fraud, đủ 299.984 hàng test, id duy nhất và đúng thứ tự sample, scores hữu hạn trong [0,1]. Submission xếp hạng giữ số liên tục, không áp ngưỡng 0.50 để cắt thành 0/1.

## C — Cơ sở toán học

Với J stream, ma trận P có N×J. Muốn tính $s_i=\sum_jw_jP_{ij}$, mỗi $P_{ij}$ phải là score của cùng idᵢ. Một permutation $\pi_j$ trong một stream biến phép tính thành $\sum_jw_j p^j_{\pi_j(i)}$, score còn trong [0,1] nhưng không gắn với đúng hàng. Vì vậy phải dùng cả kiểm miền và kiểm ID. Nếu merge chủ động theo key, kiểm one-to-one, đủ hàng và xuất lại đúng thứ tự mẫu. Nếu hợp đồng đòi thứ tự vốn đã đúng, reject input đảo thay vì sửa ngầm.

### Chuyên sâu mở rộng

Khi bất thường, khoanh vùng theo thứ tự: (1) đúng file và run_id, (2) đúng feature order và dimension, (3) đúng test IDs và theo hàng, (4) finite/range, (5) thứ tự model columns và đúng weight, (6) sau export đọc lại. Checksum phục vụ tương đồng byte, còn mô hình đúng chuẩn cần giữ thêm schema và provenance.

## D — Ví dụ thực hành

Test giả lập [7,8,9]. ML có score [0.9,0.1,0.4]. DL xuất thứ tự [8,7,9] với [0.8,0.2,0.5]. Hàng 7 thật nhận DL 0.2. Ghép theo vị trí cho mean 0.85 ở 7, giấu việc lấy score DL của 8; ghép đúng thì score 7 là 0.55, 8 là 0.45, 9 là 0.45. Pipeline theo hợp đồng hiện tại có thể từ chối đảo order. Chạy đoạn kiểm tự tạo để thấy set trùng đôi khi chưa đủ.

```python
sample = [7, 8, 9]
ml = [0.9, 0.1, 0.4]
dl_ids = [8, 7, 9]
dl = [0.8, 0.2, 0.5]
assert set(sample) == set(dl_ids) and sample != dl_ids
by_id = dict(zip(dl_ids, dl))
blend = [(score + by_id[row_id]) / 2 for row_id, score in zip(sample, ml)]
assert [round(v, 2) for v in blend] == [.55, .45, .45]
print(blend)
```

## E — Liên hệ với project

Trial DL dùng run LR 0.0005, X sau transform có 54 cột, predict B×1 rồi dẹt thành B. File trial có Kaggle Public 0.94320 và Private 0.93858; blend Phase 1 ML/DL 0.94678/0.94290. Mỗi submission là artifact khác dù đều có hai cột. Test prediction_contract có case kiểm sai ID và score không hợp lệ; test preprocessing kiểm category chưa thấy. [experiments/comparison/dl_tuned_v2_trial_submission_manifest.json](../../../experiments/comparison/dl_tuned_v2_trial_submission_manifest.json) · [docs/06_KAGGLE_RESULTS.md](../../../docs/06_KAGGLE_RESULTS.md) · [tests/test_prediction_contract.py](../../../tests/test_prediction_contract.py) · [tests/test_preprocessing.py](../../../tests/test_preprocessing.py)

## F — Phân tích source code

**_load_run · kiểm feature order.** Danh sách feature gốc theo schema và các cột loại tạm phải khớp checkpoint/config. Tiếp theo kiểm transformer và input dimension. [src/prediction/predict_dl.py](../../../src/prediction/predict_dl.py)

```python
expected_feature_order = [column for column in FEATURE_COLUMNS if column not in excluded]
feature_order = checkpoint.get("feature_order")
if feature_order != expected_feature_order:
    raise ValueError("Checkpoint feature order differs from the DL baseline policy.")
if config["runtime"]["feature_order"] != expected_feature_order:
    raise ValueError("Saved config feature order differs from the DL baseline policy.")

architecture = checkpoint["architecture"]
```


**load_and_validate_test_predictions.** So mảng ID theo đúng vị trí, bắt lỗi đảo hàng. Sau đó mới lấy score và kiểm finite/range. [src/prediction/ensemble.py](../../../src/prediction/ensemble.py)

```python
if not (df[ID_COLUMN].to_numpy() == expected_test_ids).all():
    raise ValueError(
        f"ID order mismatch between {pred_path} and sample_submission.csv!"
    )
```

## G — Sai lầm thường gặp

Không dựa vào cùng tập ID để khẳng định đúng thứ tự. Không trộn output ML mới với preprocessor MLP khác run. NaN, Inf hoặc duplicate đều cần reject. Rank đúng định dạng không đồng nghĩa xác suất hiệu chuẩn.

## H — Câu hỏi vấn đáp

**Cơ bản · Predict model cần nhãn test không?**

Không. Chỉ dùng feature đã transform và ID để ghép.

*Hỏi tiếp.* id có vào X không?

**Hiểu · Tại sao khớp dimension chưa đủ?**

Cột có thể đảo hoặc mapping category khác dù cùng số lượng.

*Hỏi tiếp.* Artifact nào cố định mapping?

**Dự án · Mở code kiểm thứ tự ID ở đâu?**

load_and_validate_test_predictions hoặc build/validate_submission.

*Hỏi tiếp.* Quy tắc nếu thứ tự khác?

**Phản biện · Hai file chỉ khác số chữ số in sau dấu thập phân có thể cùng AUC không?**

Có thể nếu thứ tự giữ, nhưng byte và checksum khác.

*Hỏi tiếp.* Khi nào thay làm tròn tạo tie và đổi AUC?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Nếu đúng IDs, nhưng score [0.1,-0.2,0.7], lỗi nào?
2. Ghép model ML weight 0.8 và DL 0.2 cho ID7 trong D.
3. Gọi đúng tên hai class artifact đầu ra cần truy.

## J — Tổng kết

Integration giữ các invariant qua nhiều model và batch. Khi giải thích code, nêu cả kiểu lỗi bị chặn và một ví dụ shape đúng mà hàng sai.

- [ ] Trace checkpoint→tensor→sigmoid→CSV.
- [ ] Tự tính ví dụ đảo ID và lý giải validator.
- [ ] Phân biệt score rank với outcome 0/1.

## Lời giải phần I

1. Ngoài [0,1].
2. 0.8×0.9+0.2×0.2=0.76.
3. Validation prediction có nhãn thật và score để tính metric. Submission test chỉ có id,is_fraud.

[Tiếp tục I3](I3_ARTIFACTS_AND_REPRODUCIBILITY.md)
