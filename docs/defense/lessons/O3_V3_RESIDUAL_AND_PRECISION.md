# O3 · V3 · Residual audit và Precision Encoding

[Mục lục](00_INDEX.md) · [Bài trước · O2](O2_V2_NUMERIC_AND_COMBINED.md) · [Bài sau · O4](O4_V4_EXPLAINABLE_BOOSTING_MACHINE.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Khi tổng điểm đã cao, cần nhìn mô hình sai ở nhóm nào để đặt giả thuyết mới. V3 dùng prediction OOF của V2 để xem phần sai còn lại, rồi xây nhánh digit có độ chi tiết khác và tương tác với phương thức xác thực.

**Tiên quyết.** [O2](O2_V2_NUMERIC_AND_COMBINED.md), [E2](E2_PROBABILITY_RANK_AND_SEARCH.md), [D4](D4_METRICS_AND_CALIBRATION.md). **Thời lượng ước tính.** 90 phút bắt buộc và 30 phút mở rộng.

## B — Giải thích từ nền tảng

**Residual audit** ở đây là xem nhãn thật chênh thế nào so với dự đoán đã lưu. Nếu nhiều giao dịch cùng auth method có nhãn dương nhưng score thấp, có lý do để thử feature bổ sung. Nếu xem nhiều nhóm rồi chọn nhóm có chênh lớn nhất, có thể đang chọn nhiễu. Kết quả screen 3 fold chỉ giúp sàng lọc, confirm 5 fold mới dùng so chung với baseline trong những lựa chọn cuối.

**Precision encoding** là tên mức chi tiết của chữ số, khác precision trong classification. Nhóm lấy chữ số phần mười, hàng đơn vị và ba chữ số đầu theo cách làm tròn trong source, rồi ghép prefix risk/velocity với auth_method. Không có nhãn trong bước tạo khóa; phần học từ y vẫn theo inner fold.

## C — Cơ sở toán học

Với merchant_risk_score 12.34, $r=\operatorname{round}(10\times12.34)=123$. Tenths digit là $r\bmod10=3$, integer last digit là $\lfloor r/10\rfloor\bmod10=2$, leading3 là "123". Nếu amount=48.76, round(100×48.76)=4.876, dollar last digit là $\lfloor4876/100\rfloor\bmod10=8$. Với p và s,n từ inner train, TE dùng công thức α=30 của O1. Rank blend V3 dùng 0.80 rank(V2)+0.20 rank(precision) trong từng vùng, nên chênh độ lớn p ở mỗi model không đi thẳng vào score.

### Chuyên sâu mở rộng

Chẩn đoán residual phụ thuộc calibration. Nhóm có nhiều y−p dương có thể bị model cho xác suất quá thấp dù thứ hạng trong nhóm còn tốt. Nói rõ đang xem residual, top rank hay AUC của nhóm. Khi thử nhiều key, kiểm soát so sánh theo cùng folds và tránh suy cơ chế sinh dữ liệu từ một pattern.

## D — Ví dụ thực hành

Nhóm A có score OOF [0.15,0.35,0.6], nhãn [1,0,1]. Residual y−p là [0.85,−0.35,0.4], mean 0.30. Nhóm B có [0.2,0.75,0.3] và nhãn [0,1,0], residual [−0.2,0.25,−0.3], mean khoảng −0.0833. Nhóm A gợi ý xem có dấu hiệu phụ thuộc auth method, chưa tự động kết luận nguyên nhân. Giả sử trên ba hàng rank chuẩn hóa từ 0 đến 1 của V2 [0,1,0.5], nhánh precision đảo hai hàng cuối [0,0.5,1]. Blend cho [0,0.90,0.60], thay đổi khoảng cách mà vẫn giữ thứ tự hai hàng này. Gains phải đo trên toàn bộ tập.

## E — Liên hệ với project

| Vòng | Thiết kế | Bằng chứng và quyết định |
|---|---|---|
| 10 | Residual audit OOF V2 | Gợi ý dùng khóa precision và auth_method. Đây là khám phá. |
| 11 | Screen 3-fold XGB precision, CatBoost, LightGBM | V2 + 30% nhánh precision đạt 0.949889 OOF screen. |
| 12 | Thử multi-seed XGB và probability blend | V2 + 30% stream seed 73 đạt 0.949967 ở screen. |
| 13 | Xác nhận 5-fold seed 42 | Rank blend 80/20 đạt 0.949737 OOF, 0.946788 holdout, 5/5 outer folds tăng so V2. |

Guard V3 đặt tăng OOF tối thiểu 0.0001, ít nhất 4 fold dương và holdout vượt V2. Tăng quan sát khoảng +0.000138 OOF và +0.000064 holdout. Kaggle 0.94957/0.94710. Không gọi màn hình 0.949967 là điểm V3 đã nộp. [Ledger 27 vòng](../../../experiments/comparison/final_results.csv) · [Config V3](../../../experiments/deep_optimization/optimal_v3/config.yaml) · [Research log V3](../../../experiments/deep_optimization/optimal_v3/research_and_log.md) · [Manifest V3](../../../experiments/deep_optimization/optimal_v3/final_manifest.json)

## F — Phân tích source code

**precision_keys.** Dùng numeric_extended của V2 làm nền, tạo các chữ số mới và ghép với auth_method. Đọc đúng phép nhân 10 và 100 để giải thích. [src/training/optimal_v3.py](../../../src/training/optimal_v3.py)

```python
def precision_keys(x):
    keys=keys_v2(x,"numeric_extended")
    for col in ("merchant_risk_score","velocity_score"):
        v=np.abs(x[col].to_numpy(dtype=float))
        scaled=np.rint(v*10).astype(np.int64)
        keys[f"{col}_tenths_digit"]=pd.Series(scaled%10,index=x.index).astype(str)
        keys[f"{col}_integer_last_digit"]=pd.Series((scaled//10)%10,index=x.index).astype(str)
        keys[f"{col}_leading3"]=pd.Series(scaled,index=x.index).astype(str).str.lstrip("0").str[:3].replace("","0")
    amount=np.rint(np.abs(x.amount_usd.to_numpy(dtype=float))*100).astype(np.int64)
    keys["amount_dollar_last_digit"]=pd.Series((amount//100)%10,index=x.index).astype(str)
    keys["risk_digit_x_auth"]=keys["merchant_risk_score_leading2"]+"|"+x.auth_method.astype(str)
    keys["velocity_digit_x_auth"]=keys["velocity_score_leading2"]+"|"+x.auth_method.astype(str)
```


**encode.** Nhánh precision giữ train/valid keys riêng rồi tạo inner 5-fold, không cần nhãn validation. [src/training/optimal_v3.py](../../../src/training/optimal_v3.py)

```python
if variant!="precision": return encode_v2(train,y,valid,variant)
kt=precision_keys(train); kv=precision_keys(valid)
a=train.copy(); b=valid.copy(); maps={}
inner=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
prior=float(y.mean())
for name,key in kt.items():
    key=key.reset_index(drop=True); enc=np.full(len(y),np.nan)
```

## G — Sai lầm thường gặp

Precision feature không phải metric precision. So hai số OOF khác fold assignment chưa đủ kết luận phương án nào hơn. Chênh nhỏ và 5/5 fold dương vẫn chịu ảnh hưởng từ việc chọn qua nhiều thử nghiệm.

## H — Câu hỏi vấn đáp

**Cơ bản · Residual audit dùng score nào?**

OOF base đã lưu theo đúng ID và y; xem y−p hoặc phân nhóm lỗi.

*Hỏi tiếp.* Vì sao tránh dùng dự đoán train in-sample?

**Hiểu · 12.34 cho tenths digit gì theo code?**

Round 123.4 thành 123, lấy 123 mod 10=3.

*Hỏi tiếp.* Integer last digit?

**Dự án · Vì sao không dùng seed 73 làm CSV cuối?**

Điểm dẫn ở màn hình đủ để đưa vào so tiếp; xác nhận chọn rank blend precision theo guards.

*Hỏi tiếp.* Nêu guard holdout.

**Phản biện · 5/5 fold tăng đã đủ chứng minh bền?**

Đó là hướng nhất quán ở folds đã dùng. Nhiều vòng tuning và tập chưa độc lập giới hạn kết luận.

*Hỏi tiếp.* Nếu cần bằng chứng mạnh hơn, làm gì?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Với velocity=4.86, tính scaled và tenths.
2. AUC V3 holdout trừ V2 theo bảng?
3. Một nhóm có 2 fraud trong 2 hàng và chênh residual lớn. Xử lý thế nào?

## J — Tổng kết

V3 biến dấu hiệu residual thành một ứng viên có thể xác nhận. Điểm screen chỉ dùng chọn hướng, quyết định dùng confirm và guard.

- [ ] Tính được precision keys theo từng phép.
- [ ] Kể được vòng 10–13 và hiểu guard.
- [ ] Giải thích sự khác nhau giữa residual audit, AUC và precision metric.

## Lời giải phần I

1. Round(48.6)=49, tenths 9.
2. 0.946788−0.946724=0.000064.
3. Nêu mẫu rất nhỏ, đặt giả thuyết, kiểm trong fold giữ riêng trước khi dùng kết luận.

[Tiếp tục O4](O4_V4_EXPLAINABLE_BOOSTING_MACHINE.md)
