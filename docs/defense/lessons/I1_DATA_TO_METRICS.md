# I1 · Data → train → metrics

[Mục lục](00_INDEX.md) · [Bài trước · O7](O7_V7_EBM_AND_FINAL_FORMULA.md) · [Bài sau · I2](I2_PREDICTION_AND_SUBMISSION.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Khi giảng viên mở mã nguồn, hãy kể được một giao dịch đi qua hàm nào, nhãn được dùng ở đâu và file kết quả nào giúp kiểm chứng. Bài này đi qua pipeline theo đúng thứ tự, từ CSV đến artifact, để bạn không cần học thuộc số dòng.

**Tiên quyết.** [D1](D1_DATA_AND_EDA.md), [D2](D2_SPLITTING_CV_AND_LEAKAGE.md), [D3](D3_PREPROCESSING_AND_ENCODING.md), [D4](D4_METRICS_AND_CALIBRATION.md), [L3](L3_TRAINING_LOOP_AND_CHECKPOINTS.md). **Thời lượng ước tính.** 90 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

Phân vai rõ ba loại file. Code trong src/ định nghĩa hợp đồng và hành vi. YAML trong configs/ cung cấp tham số và đường dẫn cho một lần chạy. Artifact và manifest ghi dấu vết run đã thực hiện. Một config sửa sau run không tự thay model đã lưu. split_id chỉ tập chia; run_id chỉ một lượt huấn luyện/cấu hình xác định.

| Vị trí cần mở | Input → output | Điều phải giữ |
|---|---|---|
| src/data/loading.py | CSV → DataFrame đã validate | Schema, ID, nhãn hợp lệ |
| src/data/splitting.py | DataFrame + danh sách ID → DataSplit | Train/val rời nhau, X bỏ ID và nhãn |
| src/models/ml_features.py và src/models/ml.py | X,y train → pipeline fit | Encoding OOF cho hàng train, transform cho validation/test |
| src/training/train_ml.py | Config, train/test → estimator, score, metric, manifest | Đúng fold, đúng cột score dương |
| src/training/train_dl.py | Config, train/test protocol → checkpoint, preprocessor và log | X dense B×d, target và logits B×1 |
| src/evaluation/metrics.py | Dãy nhãn + score → AUC/AP, metric tại threshold | Dãy song song đúng ID, hai lớp có mặt |
| scripts/export_model_evaluation.py | Predictions nghiệm thu → bảng/biểu đồ | Match ID/nội dung trước khi tổng hợp |

Source chia thành các function để kiểm thử đường dẫn lỗi. Test không chứng minh toàn bộ mô hình đúng về nghiệp vụ; test kiểm từng invariant kỹ thuật, như feature contract hoặc chống lấy nhãn chính hàng trong OOF.

## C — Cơ sở toán học

Với $n$ hàng, $X\in\mathbb R^{n\times d}$ biểu diễn cột feature sau transform, y có n nhãn, IDs dài n. Khi giữ lệnh lọc đúng thứ tự, $(X_i,y_i,\text{id}_i)$ vẫn trỏ vào một giao dịch. Nếu hoán vị score một cách độc lập, cùng shape nhưng không còn cặp $(y_i,\hat p_i)$ đúng. Đo AUC/AP vô nghĩa cho việc thẩm định model đó. Khi train DL, dữ liệu X và y được gom đúng vị trí vào tensor pairs. Khi train ML, predict_fraud_probability lấy cột lớp dương từ đầu ra predict_proba của estimator.

### Chuyên sâu mở rộng

Phân biệt bug code và sai giao thức. Chạy test với DataFrame giả lập có thể chứng minh reject unknown ID và cho category lạ đi qua mà không lỗi; nó chưa xác minh score Kaggle. Manifest giúp đối chiếu cấu hình hiệu lực và run ID, nhưng các giá trị metric phải đi cùng phạm vi đánh giá.

## D — Ví dụ thực hành

Giả lập rows id=[10,11,12,13], labels=[0,1,1,0], validation IDs=[11,13]. Mask lần lượt [False,True,False,True]. Train nhận [10,12], validation [11,13], mỗi bên hai lớp. Nếu ID 99 có trong artifact, không được bỏ qua im lặng vì sẽ đổi split; load_split phải raise. Nếu predict val [0.8,0.2] đúng thứ tự, AUC=1. Nếu đảo score riêng thành [0.2,0.8] thì AUC=0 dù shape giống. Dùng ví dụ để mô tả mọi bước kiểm trong buổi vấn đáp.


```mermaid
flowchart LR
    R["CSV gốc"] --> V["validate schema/ID"]
    V --> S["load_split theo artifact IDs"]
    S --> T["Fit train: transformer + estimator"]
    S --> H["Validation: chỉ transform"]
    T --> P["Predict"]
    H --> P
    P --> M["compute_metrics"]
    M --> A["Log, predictions, model và manifest"]
```

## E — Liên hệ với project

Run ML tạo đường dẫn joblib, validation CSV (id,y_true,is_fraud), test CSV, manifest JSON và dòng results riêng theo run_id. Run DL ghi metric, train_log và prediction theo thư mục run, checkpoint dưới outputs/models. Split thực cho baseline là 559.968 train và 139.992 val, seed 42. Có script verify_eda_notebook để thực thi rà notebook trong môi trường có CSV, script export để có bảng phân tích. Khi ôn, mở artifact đã lưu để tránh train lại. Bảng ML gaps và DL metrics có cùng split_id làm đối chứng. [README.md](../../../README.md) · [docs/02_VALIDATION_PROTOCOL.md](../../../docs/02_VALIDATION_PROTOCOL.md) · [experiments/ml/results.csv](../../../experiments/ml/results.csv) · [experiments/dl](../../../experiments/dl) · [tests/test_data_schema.py](../../../tests/test_data_schema.py) · [tests/test_split.py](../../../tests/test_split.py)

## F — Phân tích source code

**load_split.** Tách feature, nhãn và ID riêng. reset_index không đổi quan hệ hàng vì áp cho các cột từ cùng dataframe. [src/data/splitting.py](../../../src/data/splitting.py)

```python
return DataSplit(
    X_train=train_part.loc[:, list(FEATURE_COLUMNS)].reset_index(drop=True),
    X_validation=validation_part.loc[:, list(FEATURE_COLUMNS)].reset_index(drop=True),
    y_train=train_part[TARGET_COLUMN].reset_index(drop=True),
    y_validation=validation_part[TARGET_COLUMN].reset_index(drop=True),
    train_ids=train_part[ID_COLUMN].reset_index(drop=True),
    validation_ids=validation_part[ID_COLUMN].reset_index(drop=True),
)
```


**train_single_model.** Đo score trên validation, rồi gọi compute_metrics với y của validation và ngưỡng config. [src/training/train_ml.py](../../../src/training/train_ml.py)

```python
val_probs = pipeline.predict_fraud_probability(split.X_validation)
metrics = compute_metrics(split.y_validation, val_probs, threshold=threshold)
logger.info(
```

## G — Sai lầm thường gặp

Không xem ID là cột feature. Không gọi score trong log 'OOF' khi code thực dự đoán X_validation cố định. Một test nhỏ chạy tốt không thay nghiệm thu toàn pipeline. Thuật ngữ train pipeline khác prediction pipeline, xem I2.

## H — Câu hỏi vấn đáp

**Cơ bản · run_id khác split_id ở đâu?**

Run nhận diện lần fit/cấu hình, split nhận diện tập chia.

*Hỏi tiếp.* Hai run khác nhau có cùng split_id không?

**Hiểu · Tại sao X,y,ID lấy từ cùng mask?**

Giữ hàng, nhãn và khóa tương ứng khi đưa qua fit và metric.

*Hỏi tiếp.* Nếu reset_index riêng sau khi sort y thì sao?

**Dự án · Pipeline ML lưu bằng gì?**

joblib lưu pipeline cùng phần biến đổi và estimator.

*Hỏi tiếp.* DL cần cặp artifact nào?

**Phản biện · Một đường log ghi OOF có đủ chứng minh OOF không?**

Phải truy tập rows đưa vào predict và tập fit của model.

*Hỏi tiếp.* Làm sao tìm được artifact split?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Giải thích một test lỗi trong test_split.py.
2. Từ bảng ví dụ, ID 12 thuộc tập nào và nhãn là gì?
3. Nêu cơ chế chống fitting validation trong MLP.

## J — Tổng kết

Đọc source theo input, output, vị trí fit, invariant và lỗi. Cách này hiệu quả hơn đọc từ trên xuống thiếu ngữ cảnh.

- [ ] Tự trace một ID từ schema đến metric.
- [ ] Giải thích run_id, split_id và đường lưu file.
- [ ] Mở được ba hàm quan trọng trong 90 giây.

## Lời giải phần I

1. test_load_split_rejects_unknown_validation_id kiểm load_split từ chối ID không có trong frame, giữ invariant của split.
2. Train, y=1.
3. fit_transform trên X_train, dùng transform trên X_validation, validation chỉ dùng loss/metric cho checkpoint.

[Tiếp tục I2](I2_PREDICTION_AND_SUBMISSION.md)
