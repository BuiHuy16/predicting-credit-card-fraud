# O1 · V1 · Cây nông và digit target encoding

[Mục lục](00_INDEX.md) · [Bài trước · E3](E3_CV_ENSEMBLE_AND_STACKING.md) · [Bài sau · O2](O2_V2_NUMERIC_AND_COMBINED.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Mô hình cây sâu Phase 1 có gap rõ ở một số run. V1 hỏi hai câu: cây nông có đủ tín hiệu không, và chữ số trong các cột liên tục có chứa cấu trúc khó thấy bằng một ngưỡng cây không? Bạn sẽ tính một digit feature, theo đúng từng hàng và truy vì sao vòng 6 được chọn.

**Tiên quyết.** [D3](D3_PREPROCESSING_AND_ENCODING.md), [M4](M4_XGBOOST_AND_LIGHTGBM.md), [E3](E3_CV_ENSEMBLE_AND_STACKING.md). **Thời lượng ước tính.** 95 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

Screen 3 fold dùng để thử nhanh nhiều ứng viên. Confirm 5 fold dùng để so những phương án triển vọng trong giao thức train 80%, giữ holdout 20% để đối chiếu. Một cây nông ít khả năng chia rất nhỏ và có thể hưởng lợi từ feature đã gói sẵn tín hiệu. Chữ số cuối của số tiền nhiều khi phản ánh cách đặt giá, cách làm tròn hoặc cách dữ liệu được tạo. Đây là giả thuyết dự báo. Nghiên cứu chưa kiểm chứng một cơ chế nghiệp vụ cụ thể cho mẫu chữ số.

V1 tạo khóa thay vì dùng số thô để chia ngưỡng. Ví dụ 34.56 → round(abs(x)×100)=3456 → cent là 56, leading2 là 34. Trong source V1, last2 cũng dùng scaled%100 nên trùng cent. V2 bỏ bản sao khóa này. Gọi khóa theo đúng code, không đếm hai khóa trùng là hai nguồn tín hiệu độc lập.

## C — Cơ sở toán học

Cho outer train có nhiều hàng mang khóa k. Công thức làm mượt $TE(k)=(s_k+30p)/(n_k+30)$, với $s_k$ số fraud, $n_k$ số hàng và p là tỷ lệ dương trong phần train của lần dựng mapping. Tại inner validation của outer train, $s_k,n_k,p$ đều tính từ các inner fold còn lại. Đến outer validation hoặc holdout/test của outer fold, mapping học từ toàn outer train. Nếu nhóm n=5 có s=1, p=0.02, $TE=(1+0.6)/(5+30)=1.6/35=0.045714$. Giá trị kéo về tỷ lệ chung 0.02. Nếu không có khóa, dùng thẳng p.

### Chuyên sâu mở rộng

Mô tả 9 khóa từ ba cột ở mã V1 là 9 tên output, trong đó cent và last2 cùng cách tính cho từng cột. Một cột liên tục bị nhân/làm tròn có thể tạo pattern nhạy với tiền tệ hoặc quá trình sinh dữ liệu. Thiết kế ablation giữ cùng folds, bỏ cả nhóm digit và so cùng estimator để kiểm tra tín hiệu.

## D — Ví dụ thực hành

Giả lập outer train C,D,E,F. E có amount=14.56 và y=1, F=50.30 và y=0. C=34.56 với y=0, D=15.25 với y=1. Inner [C,D] chỉ thấy E,F; prior 1/2. C và E cùng cent=56, C nhận (1+15)/(1+30)=16/31≈0.5161. D có 25 chưa thấy nên được 0.5. Inner [E,F] lấy C,D, E cent 56 nhận (0+15)/31≈0.4839. Outer validation A=98.56 dùng C,D,E,F, có hai hàng khóa 56 và một fraud →16/32=0.5. Nếu lỡ fit C bằng cả bốn hàng, C nhận feature có chứa chính nhãn của mình. Các giá trị ví dụ cố ý cân bằng nhãn để dễ tính.

## E — Liên hệ với project

| Vòng | Giả thuyết và giao thức | Kết quả dùng để ra quyết định |
|---|---|---|
| 1 | LightGBM nông, raw/domain/cents/ratio, screen 3-fold | Raw depth 2 OOF AUC 0.945318, domain depth 3 0.945904. Dùng làm hướng đi tiếp. |
| 2 | LightGBM depth 3/4 và prior; thử cả ratio và CatBoost native ở screen | Blend depth 4 xác nhận OOF 0.946796, holdout 0.944001; ratio/native CatBoost không hỗ trợ blend đã chọn. |
| 3 | Thử XGB depth 3 + LightGBM + prior | Confirm 5 fold OOF 0.947560, holdout 0.944460. |
| 4 | XGB depth 2 unweighted, screen 3 fold | Blend 0.947497 dưới blend vòng 3 ở screen tương ứng 0.947585. Dừng nhánh. |
| 5 | 3 cột digit amount, velocity, merchant risk; smoothing 30 | Blend xác nhận 5 fold OOF 0.948300, holdout 0.945064. |
| 6 | Thêm hours, distance và balance → digit6; giữ digit3 | 0.50 digit6 +0.30 digit3 +0.20 prior. OOF 0.948943, holdout 0.945997. Kaggle 0.94951/0.94619. |

Các nhánh digit XGB chính đặt 1.300 cây, depth 3, LR 0.044, sample hàng/cột 0.85, scale_pos_weight 2.3 theo config. Prior lấy các streams CV Phase 1 đã lưu. Đây là hợp phần của các bản sau, không đồng nhất với V6 dù tên R6 chỉ **vòng 6**. [Ledger 27 vòng](../../../experiments/comparison/final_results.csv) · [Config V1](../../../experiments/deep_optimization/optimal_v1/config.yaml) · [Research log V1](../../../experiments/deep_optimization/optimal_v1/research_and_log.md) · [Manifest V1](../../../experiments/deep_optimization/optimal_v1/round6_final_manifest.json)

## F — Phân tích source code

**digit_keys.** Đọc trị tuyệt đối, làm tròn sau khi nhân 100, tách cent/leading2/last2. Đầu ra là bảng khóa theo hàng. [src/training/optimal_v1.py](../../../src/training/optimal_v1.py)

```python
def digit_keys(x,columns=("amount_usd","velocity_score","merchant_risk_score")):
    keys={}
    for col in columns:
        v=np.abs(x[col].to_numpy(dtype=float))
        scaled=np.rint(v*100).astype(np.int64)
        keys[f"{col}_cent"]=pd.Series(scaled%100,index=x.index).astype(str)
        keys[f"{col}_leading2"]=pd.Series(scaled,index=x.index).astype(str).str.lstrip("0").str[:2].replace("", "0")
        keys[f"{col}_last2"]=pd.Series(scaled%100,index=x.index).astype(str)
    return keys
```


**digit_target_features.** Mapping inner dùng y_train[tr] cho fold_prior và điền encoded[va]. Sau vòng lặp, code tính một mapping khác trên toàn outer train để biến đổi hàng ngoài fold. [src/training/optimal_v1.py](../../../src/training/optimal_v1.py)

```python
fold_prior=float(np.mean(y_train[tr]))
mapping=(stat["sum"]+30*fold_prior)/(stat["count"]+30)
encoded[va]=key.iloc[va].map(mapping).fillna(fold_prior).to_numpy()
```

## G — Sai lầm thường gặp

Screen 3 fold không là số của CSV đã nộp. Khóa cent và last2 trùng trong V1. R6 không là V6. Lý do đưa digit vào là kết quả so sánh nội bộ, chưa tách mechanism tạo tín hiệu.

## H — Câu hỏi vấn đáp

**Cơ bản · Digit encoding lấy chữ số nào?**

V1 tạo cent, leading2 và last2. Code tính cent và last2 bằng cùng phép lấy phần dư khi chia cho 100.

*Hỏi tiếp.* 34.56 cho cent gì?

**Hiểu · Vì sao smoothing cần prior inner?**

Nhằm không đưa nhãn của hàng đang encode vào thống kê nền.

*Hỏi tiếp.* Nếu nhóm chưa thấy thì lấy gì?

**Dự án · Vòng nào là V1 trên Kaggle?**

Vòng 6, V1 digit6/digit3/prior.

*Hỏi tiếp.* Tỉ trọng ba nhánh?

**Phản biện · Điểm tăng có chứng minh quy luật nghiệp vụ?**

Chỉ cho thấy tín hiệu dự báo theo split đã dùng.

*Hỏi tiếp.* Cần ablation hoặc dữ liệu độc lập nào?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Nếu D cũng có cent=56 ở inner [C,D], encoding D tính bằng gì?
2. Weight hiệu dụng của MLP trong R6 trước rank nếu prior có 0.05 MLP?
3. So screen vòng 4 và vòng 3. Có dùng số holdout vòng 3 để so OOF vòng 4 không?

## J — Tổng kết

V1 chuyển từ cây nông sang feature học trong fold. Kết quả vòng 6 trở thành một stream của V2.

- [ ] Tự tính cent và mapping inner/outer.
- [ ] Kể được sáu vòng và lý do bỏ depth 2 unweighted.
- [ ] Nhớ R6 và phạm vi điểm cuối.

## Lời giải phần I

1. Cả C,D dùng mapping E,F, nên cùng 16/31, không cần nhãn D.
2. 0.20×0.05=0.01.
3. So màn hình cùng fold 0.947497 và 0.947585. Holdout là vùng đánh giá khác.

[Tiếp tục O2](O2_V2_NUMERIC_AND_COMBINED.md)
