# D2 · Holdout, cross-validation, OOF và leakage

[Mục lục](00_INDEX.md) · [Bài trước · D1](D1_DATA_AND_EDA.md) · [Bài sau · D3](D3_PREPROCESSING_AND_ENCODING.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Nếu bạn học thuộc cả đề kiểm tra, điểm cao chỉ chứng minh đã nhìn đề. Trong ML, đề có thể lọt vào qua phép chuẩn hóa, target encoding hoặc qua việc xem cùng kết quả hàng chục lần. Bài này dùng ID cụ thể để theo dấu ai được fit, ai chỉ được predict và ai chỉ dùng để tính metric.

**Tiên quyết.** [D1](D1_DATA_AND_EDA.md), [F3](F3_GENERALIZATION.md). **Thời lượng ước tính.** 100 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

**Stratify** là cố giữ tỷ lệ các lớp trong lúc chia. Với lớp fraud hiếm, chia ngẫu nhiên không phân tầng có thể làm một split nhỏ thiếu ca dương. **Seed** giúp chạy lại một quy tắc ngẫu nhiên, nhưng cần cùng thuật toán và dữ liệu. Lưu ID là căn cứ trực tiếp.

K-fold chia phần học thành K nhóm. Mỗi lượt lấy một nhóm làm tập kiểm và fit trên các nhóm còn lại. Ghép predictions về vị trí gốc tạo **out-of-fold (OOF)**. Một hàng chỉ có một prediction OOF cho một model và một cách chia. Test hoặc holdout ngoài có thể nhận K prediction vì tất cả K model đều chưa dùng các hàng ấy để fit, nếu giữ đúng protocol.

**Inner và outer.** Outer validation là nhóm đo kết quả model của fold. Inner split chạy bên trong outer train, chẳng hạn để tạo feature từ nhãn mà không dùng nhãn của chính hàng. Inner train thay đổi theo hàng đang transform. Outer validation luôn đứng ngoài mọi bước fit của outer fold tương ứng. Khi tuning cần một vùng đánh giá thật sự độc lập, tất cả các quyết định lựa chọn được lồng trong outer train, xem [C2](C2_BOOTSTRAP_AND_SELECTION_BIAS.md).

## C — Cơ sở toán học

Với mô hình outer fold k ký hiệu $f^{(-k)}$, bảng OOF lưu $\hat p_i=f^{(-k)}(x_i)$ cho i thuộc fold k. Với hàng mới T, prediction trung bình là $(\hat p_{T,1}+\cdots+\hat p_{T,K})/K$. Dấu $(-k)$ nghĩa là bỏ fold k ra lúc fit. Hai phép gán khác nhau: một hàng train lấy đúng một lần dự đoán, một hàng test lấy trung bình K lần.

Ví dụ có 4 fraud trên 20 hàng, nếu chia 80/20 thì 4 hàng validation lý tưởng gần 0.8 fraud, tức có thể lấy một fraud nếu quy tắc làm tròn cho phép. Không kỳ vọng tỷ lệ đúng 20% trong từng tập nhỏ. Với phân tầng, số nguyên từng lớp do quy tắc triển khai quyết định.

### Chuyên sâu mở rộng

Nếu nhiều dòng thuộc một khách hàng, chia theo hàng có thể học đặc điểm của khách hàng từ một phần giao dịch của họ, rồi gặp lại ở validation. Group split giữ cả nhóm cùng phía, time split giữ dữ liệu trước cho fit và chấm sau. Chúng đáp ứng câu hỏi khác với stratified random holdout. Mẫu dữ liệu của repo chưa đủ thông tin để làm kết luận tương đương.

## D — Ví dụ thực hành

Giả lập phần CV: F₁=[A0,B1], F₂=[C0,D1], F₃=[E0,F1]. Chữ là ID, số cuối là nhãn. Holdout H0/H1 có hai ID khác sáu ID này. Test T không có nhãn.

| Outer | Hàng fit estimator | Hàng nhận OOF | Với target encoding, học mapping cho outer validation từ |
|---|---|---|---|
| 1 | C,D,E,F | A,B | C,D,E,F |
| 2 | A,B,E,F | C,D | A,B,E,F |
| 3 | A,B,C,D | E,F | A,B,C,D |

Ở outer 1, tách inner [C,D] và [E,F]. Để encode C,D trong outer train, chỉ học mapping từ E,F. Để encode E,F, dùng C,D. Sau đó ghép bốn hàng theo đúng vị trí rồi fit estimator trên bốn nhãn. Khi transform A,B,H,T, học mapping trên toàn C,D,E,F. Nhãn A,B chỉ dùng tính metric của outer 1. Nếu T nhận 0.2,0.4,0.3 thì prediction trung bình là 0.3. Hãy khoanh các ID được phép fit ở mỗi mũi tên.

```mermaid
flowchart LR
    P["Train protocol"] --> O["Outer train C,D,E,F"]
    P --> V["Outer validation A,B"]
    O --> I["Inner: C,D nhận mapping E,F và ngược lại"]
    I --> M["Fit estimator trên C,D,E,F"]
    O --> T["Mapping outer train"]
    V --> S["Transform rồi predict A,B"]
    T --> S
    M --> S
    S --> K["Ghi OOF đúng ID"]
```

## E — Liên hệ với project

Holdout cơ sở giữ 139.992 dòng, 2.338 fraud. Phần train 559.968 dòng có 9.351 fraud. Seed 42, split ID kết thúc bằng 34abc885ee94. File ID là cách tái sử dụng đúng tập. Phase 1 CV và xác nhận Phase 2 trước refit đặt outer folds trong 559.968 dòng. V6/V7 dùng full-data folds và đã đưa ID holdout cũ vào tập học, vì vậy không báo điểm holdout độc lập cho hai CSV đó. [docs/02_VALIDATION_PROTOCOL.md](../../../docs/02_VALIDATION_PROTOCOL.md) · [experiments/validation/validation_ids_seed42.csv](../../../experiments/validation/validation_ids_seed42.csv) · [src/training/final_cv_ensemble.py](../../../src/training/final_cv_ensemble.py)

## F — Phân tích source code

**load_split.** Mask chọn hàng bằng ID trong artifact, rồi lấy hai tập bù nhau. Đọc tiếp những dòng trả X, y và ID thành các vùng riêng. [src/data/splitting.py](../../../src/data/splitting.py)

```python
mask = frame[ID_COLUMN].isin(validation_ids)
train_part = frame.loc[~mask]
validation_part = frame.loc[mask]
if train_part.empty or validation_part.empty:
    raise ValueError("Both training and validation partitions must be non-empty.")
if train_part[TARGET_COLUMN].nunique() != 2 or validation_part[TARGET_COLUMN].nunique() != 2:
    raise ValueError("Both partitions must contain both target classes.")
```

## G — Sai lầm thường gặp

Nói 'model chưa thấy hàng' phải xét cả transformer và nhãn dùng khi chọn. OOF sạch ở tầng base chưa bảo đảm đánh giá toàn bộ stack sạch ở tầng meta. Dùng nhãn A trước khi fit scaler là rò thông tin nếu bước học thống kê được làm trước split, mặc dù scaler không nhận y.

## H — Câu hỏi vấn đáp

**Cơ bản · Seed thay cho file ID được không?**

Seed cần đúng thuật toán và input. File ID xác nhận đúng hàng.

*Hỏi tiếp.* Em kiểm overlap ở đâu?

**Hiểu · Hàng B ở mô hình nào nhận OOF?**

Ở fold giữ B ngoài train, tức outer 1 trong bảng.

*Hỏi tiếp.* Các model outer 2,3 có được tính vào OOF B không?

**Dự án · 139.992 dòng đi đâu trong Phase 2?**

Giữ ngoài fit cho tới vòng full-data refit, vẫn có thể dùng so mô hình ở phase trước.

*Hỏi tiếp.* Điểm nào còn để nói về hai CSV cuối?

**Phản biện · Vì sao chọn nhiều model cùng holdout có vấn đề?**

Metric phản hồi nhãn gián tiếp, có thể chọn theo nhiễu của chính mẫu này.

*Hỏi tiếp.* Thiết kế nested CV sẽ cô lập bước chọn ở đâu?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Ở outer 2, chỉ ra tập nhãn được dùng tính mapping cho C và D.
2. Giả sử mỗi fold test [0.2,0.4,0.6], tính mean và nêu khác OOF.
3. Viết một invariant ID hữu ích.

## J — Tổng kết

Tốt nhất hãy mô tả train/validation bằng ID trước khi dùng tên train/val chung chung. Kiến thức này chuẩn bị cho encoding và stacking.

- [ ] Vẽ được ba outer fold và hai inner fold có ID cụ thể.
- [ ] Phân biệt OOF và mean test.
- [ ] Chỉ ra được hai đường rò thông tin khác nhau.

## Lời giải phần I

1. A,B,E,F. C,D vẫn ở outer validation.
2. 0.4, lấy cả ba model cho test. OOF mỗi hàng lấy đúng một model không thấy hàng.
3. Các ID holdout rời train, hợp hai tập bằng tập dữ liệu có nhãn. Thực hiện kiểm trước fit.

[Tiếp tục D3](D3_PREPROCESSING_AND_ENCODING.md)
