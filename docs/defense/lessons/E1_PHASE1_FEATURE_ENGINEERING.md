# E1 · Feature engineering Phase 1

[Mục lục](00_INDEX.md) · [Bài trước · L5](L5_MLP_AND_MODEL_DIVERSITY.md) · [Bài sau · E2](E2_PROBABILITY_RANK_AND_SEARCH.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Một số tiền 80 USD có thể bình thường ở nhóm merchant này nhưng cao ở nhóm khác. Feature engineering đổi cách biểu diễn một giao dịch để mô hình dễ thấy tín hiệu. Bài này phân loại phép tính theo thông tin được phép sử dụng và đi từ một bảng nhỏ tới các cột repo.

**Tiên quyết.** [D1](D1_DATA_AND_EDA.md), [D3](D3_PREPROCESSING_AND_ENCODING.md), [M4](M4_XGBOOST_AND_LIGHTGBM.md). **Thời lượng ước tính.** 95 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

Một **row-local feature** lấy các giá trị sẵn có ở chính hàng đó. Ví dụ số cờ rủi ro bật hoặc tỷ lệ amount/balance. **Feature thống kê** cần biết các hàng khác trong train, như mức tiền trung bình của nhóm merchant. Nó phải học mapping trong fit. **Feature theo target** cũng cần nhãn và đòi hỏi OOF cho hàng train như D3.

| Họ feature | Mục tiêu |
|---|---|
| Tỷ số và burst | Đặt số tiền trong bối cảnh số dư, hoặc tần suất trong bối cảnh thời gian. |
| Scale trong nhóm | So một giao dịch với nhóm merchant đã học. |
| Tần suất | Mức độ phổ biến của category hoặc cặp channel/device. |
| Chu kỳ | 23h gần 0h dù giá trị số lệch 23. |
| Log và tương tác | Nén các số lớn, hoặc làm nổi bật hai tín hiệu đồng thời. |
| Target encoding | Dùng tỷ lệ nhãn làm mượt theo nhóm, đo đúng fold. |

Nếu mô hình đã biểu diễn được tương tác, thêm cột vẫn có thể giúp nó cần ít split hơn. Cũng có thể tăng nhiễu. Chọn bằng đối chiếu thực nghiệm cùng split.

## C — Cơ sở toán học

Với amount a, balance b, hours t, velocity v, txn_count c, distance d, code dùng $a/(\max(b,0)+1)$, $vc/(\max(t,0)+0.1)$ và $d/(\max(t,0)+0.1)$. Các hằng số làm mẫu khác 0 cả khi b hoặc t bằng 0. Với a=80,b=39,t=0.9,v=2,c=5,d=20, ba kết quả là 2,10,20. Đây là biến dẫn xuất của schema, không tự xác nhận vận tốc thực giữa hai giao dịch.

Z-score theo nhóm lấy (a−μ_g)/(s_g+ε) với fallback thống kê chung cho nhóm lạ hoặc độ lệch quá nhỏ theo code. Với a=80, μ_g=50, s_g=15, z xấp xỉ 2. Tần suất channel/device là số lần xuất hiện cặp trong train chia số hàng train. Góc $\theta=2\pi h/24$, dùng sin θ và cos θ để đặt giờ trên vòng tròn. 0h cho (0,1), 12h cho (0,−1), 23h gần (−0.259,0.966).

### Chuyên sâu mở rộng

Nhân amount với merchant_risk_score hay CVV retry với risk đưa bối cảnh vào một trục mô hình. Log1p dùng log(1+x), cho log1p(0)=0. Code guard giá trị ở các feature log. Smoothing trong D3 giữ category hiếm gần prior; tần suất category độc lập với nhãn nhưng vẫn học từ đúng tập fit.

## D — Ví dụ thực hành

Giả lập 4 dòng train: merchant Gift có amounts 40 và 60, Market có 10 và 90. Cặp online/mobile xuất hiện ba lần, store/card một lần. Một Gift mới amount 80 với online/mobile nhận tần suất 3/4 và z≈(80−50)/√200≈2.121 nếu s được tính theo độ lệch chuẩn mẫu như pandas std. Hàng nhóm lạ không học mean từ chính nó. Hàng mới channel/device lạ nhận tần suất 0. Không gọi fit lại trên test. Với cờ IP mismatch=1 và distance=20, tương tác distance×mismatch=20. Khi cờ bằng 0, tương tác bằng 0.

## E — Liên hệ với project

MLFeatureEngineer có risk flags, amount/balance, z-score theo category, tốc độ/burst, sin/cos, tần suất, log1p và tương tác. Tính target encoding cho các cột danh mục với α=20, variant digit giai đoạn sau tách riêng. XGB theo bảng run cơ sở 0.942850 và feature mở rộng 0.943388 ROC-AUC holdout. Các run này không phải ablation từng feature. Không gán toàn bộ chênh cho riêng bất kỳ cột nào. [docs/04_MODEL_EVALUATION.md](../../../docs/04_MODEL_EVALUATION.md) · [configs/ml.yaml](../../../configs/ml.yaml) · [tests/test_ml_pipeline.py](../../../tests/test_ml_pipeline.py)

## F — Phân tích source code

**MLFeatureEngineer.transform.** Chặn balance âm, cộng 1 rồi chia amount. Đây là row-local feature, không đọc các hàng khác. [src/models/ml_features.py](../../../src/models/ml_features.py)

```python
safe_balance = (
    np.maximum(X_out["account_balance_usd"].to_numpy(dtype=float), 0.0) + 1.0
)
X_out["amount_to_balance_ratio"] = (
    X_out["amount_usd"].to_numpy(dtype=float) / safe_balance
)
```


**MLFeatureEngineer.transform.** Biến giờ thành hai toạ độ. Các nhóm như tần suất được lấy từ mapping đã học trong fit. [src/models/ml_features.py](../../../src/models/ml_features.py)

```python
X_out["time_sin"] = np.sin(2.0 * np.pi * hour_arr / 24.0)
X_out["time_cos"] = np.cos(2.0 * np.pi * hour_arr / 24.0)
```

## G — Sai lầm thường gặp

Tốc độ suy ra là proxy, không phải khoảng cách giữa hai tọa độ giao dịch thật. Tần suất trên test có thể làm feature ở test dùng thông tin ngoài quy trình của nghiên cứu. Fit target mean trên mọi dòng còn làm lộ nhãn. Tách hai kiểu rủi ro.

## H — Câu hỏi vấn đáp

**Cơ bản · Tại sao thêm 1 vào mẫu balance?**

Để phép chia xác định khi giá trị balance ≤0 sau khi chặn.

*Hỏi tiếp.* Tỷ số balance 0 sẽ thành gì?

**Hiểu · Giờ 23 và 0 gần trên sin/cos thế nào?**

Cả hai gần điểm cos=1, sin=0 trên vòng tròn.

*Hỏi tiếp.* Vì sao dùng cả sin lẫn cos?

**Dự án · Feature nào cần fit nhóm merchant?**

Z-score amount theo category và tần suất/TE ở nhóm liên quan.

*Hỏi tiếp.* Cái nào cần đọc nhãn?

**Phản biện · AUC tăng chứng minh tương tác CVV là nguyên nhân?**

Bảng trước/sau chưa cô lập một feature. Cần ablation trên cùng protocol.

*Hỏi tiếp.* Có cần các fold giống nhau không?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Với v=3,c=4,t=0, tính burst.
2. Lặp lại bài tập với nhóm Gift mới 40,60 nhưng test amount=500. Train μ đổi không?
3. Thêm một feature theo tỷ lệ nhãn của card_type. Lập kế hoạch fit.

## J — Tổng kết

Viết ra mỗi feature đọc gì trước khi viết công thức. Source và test xác nhận train-only, ledger cho thấy kết quả theo run.

- [ ] Tính tỷ số, z-score, tần suất và một tương tác.
- [ ] Phân loại row-local, theo nhóm và theo nhãn.
- [ ] Nói đúng giới hạn của so sánh feature mở rộng.

## Lời giải phần I

1. 12/0.1=120, giải thích vì sao gradient hoặc thống kê có thể nhạy ở vùng gần 0.
2. Không. μ vẫn 50 vì transform.
3. OOF trong outer train để giữ nhãn chính hàng ngoài mapping, mapping trên outer train cho validation/test, fallback prior.

[Tiếp tục E2](E2_PROBABILITY_RANK_AND_SEARCH.md)
