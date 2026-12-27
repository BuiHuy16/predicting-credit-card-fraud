# D1 · Bài toán, schema và EDA

[Mục lục](00_INDEX.md) · [Bài trước · F3](F3_GENERALIZATION.md) · [Bài sau · D2](D2_SPLITTING_CV_AND_LEAKAGE.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Một giao dịch thanh toán đắt tiền có thể hợp lệ. Một giao dịch ít tiền có thể là lần thử thẻ bị đánh cắp. Ta cần chuyển từ trực giác nghiệp vụ sang câu hỏi có thể đo được: đối với các giao dịch đã biết nhãn, liệu các feature có giúp xếp fraud lên trước để xem xét? Sau bài, bạn sẽ đọc được schema, tự kiểm một bảng nhỏ và nói rõ kết quả EDA cho phép kết luận đến đâu.

**Tiên quyết.** [F2](F2_PROBABILITY_AND_LOSS.md), [F3](F3_GENERALIZATION.md). **Thời lượng ước tính.** 85 phút bắt buộc và 30 phút mở rộng.

## B — Giải thích từ nền tảng

### Một hàng là gì?

Một dòng ghi thông tin của một giao dịch, không phải hồ sơ đầy đủ của khách hàng. **Schema** là hợp đồng về tên, thứ tự và kiểu cột. ID dùng nối đúng dòng, nhãn dùng học, các cột còn lại diễn tả giao dịch. Ví dụ nếu ID 8 xuất hiện hai lần với hai score, hệ thống không biết gửi score nào. Nếu coi ID là số đo rủi ro, cây có thể học một vùng ID riêng của file mà không có cơ sở nghiệp vụ.

| Nhóm | Vai trò của các cột |
|---|---|
| Số tiền, vị trí và quan hệ | amount_usd là số tiền, account_balance_usd là số dư, distance_from_home_km là khoảng cách, card_age_months là tuổi thẻ, customer_age là tuổi khách hàng, prior_disputes là số tranh chấp trước đó. |
| Nhịp và thời điểm | hours_since_last_txn là thời gian kể từ lần trước, txn_count_last_24h là số lần gần đây, cvv_retry_count đếm lần thử lại, velocity_score là điểm nhịp giao dịch, time_of_day_hour và day_of_week là giờ và thứ, merchant_risk_score là điểm rủi ro merchant. Repo không sinh lại công thức gốc của hai điểm tổng hợp. |
| 5 biến danh mục | merchant_category, card_type, auth_method, channel, device_type. Tên nhóm biểu thị loại, không thể cộng trừ như số tiền. |
| 6 cờ | is_foreign_transaction, is_new_merchant, used_vpn, ip_country_mismatch, billing_shipping_mismatch và is_ai_generated_scam_attempt. Mỗi cờ ghi sự xuất hiện của một điều kiện. |

### EDA đi theo câu hỏi

EDA là khảo sát dữ liệu trước khi chọn model. Đầu tiên xác nhận schema, giá trị thiếu hoặc vô cực, ID trùng và giao ID giữa train/test. Một số tiền rất lớn là **outlier** chứ chưa phải ô lỗi. Sau đó đọc tỷ lệ lớp và kích thước nhóm, phân phối của từng feature, rồi so hai tập bằng cùng thang. Sự khác biệt phân phối có thể là **drift**, tức phân phối đổi khi chuyển tập hoặc thời kỳ. Nếu một feature chỉ có sau khi điều tra fraud, vấn đề là thời điểm có thông tin, kể cả train/test có hình phân phối giống nhau.

## C — Cơ sở toán học

**Tỷ lệ và khoảng tứ phân vị.** Với nhóm có $s$ fraud trong $n$ giao dịch, tỷ lệ là $s/n$. Q₁ và Q₃ gần các mốc 25% và 75% của dữ liệu đã sắp xếp. IQR=Q₃−Q₁. Với Q₁=10, Q₃=30, IQR=20. Hai rào là 10−1.5×20=−20 và 30+1.5×20=60. Giá trị 100 được gắn cờ để xem lý do; quy tắc IQR không xác định nhãn hay tự quyết định xoá.

**Liên hệ giữa feature.** Pearson dùng tích các độ lệch so với trung bình, rồi chuẩn hóa theo độ phân tán của cả hai biến. Hai biến cùng tăng tuyến tính cho tương quan dương. Spearman làm tương tự sau khi thay giá trị bằng thứ hạng. Ví dụ x=(1,2,3), z=(100,110,1000) có cùng thứ hạng, Spearman bằng 1 dù ba điểm không nằm đúng trên một đường thẳng. Khi một biến là hằng thì tương quan không xác định.

### Chuyên sâu mở rộng

CDF thực nghiệm tại t là tỷ lệ quan sát ≤t. Nếu tại t=30, train có 3/4 hàng ≤t và test có 1/4, chênh tại mốc là 0.5. KS lấy chênh lớn nhất trên mọi mốc theo trị tuyệt đối. Với tập lớn, khác biệt nhỏ cũng có thể có ý nghĩa thống kê; cần xem độ lớn chênh và tác động nghiệp vụ.

## D — Ví dụ thực hành

Giả lập bốn dòng sau. Đếm tỷ lệ chung và theo loại trước khi nhìn kết quả.

| ID | Loại merchant | Amount | Nhãn |
|---:|---|---:|---:|
| 1 | Gift | 10 | 0 |
| 2 | Gift | 100 | 1 |
| 3 | Grocery | 20 | 0 |
| 4 | Grocery | 30 | 0 |

Tỷ lệ chung =1/4=25%. Gift có 1/2=50%, Grocery 0/2=0%. Nếu thêm đúng một Gift hợp lệ thì tỷ lệ Gift xuống 1/3. Con số 50% chủ yếu minh họa sự nhạy của mẫu nhỏ. Amount 100 vượt rào trong bài tính C nếu dùng Q₁,Q₃ đã cho. Giữ hàng rồi hỏi giá trị có lỗi đơn vị hoặc thuộc giao dịch hiếm có thật.

## E — Liên hệ với project

Train của cuộc thi có 699.960 dòng, 11.689 fraud (≈1,67%), còn test có 299.984 dòng với nhãn ẩn. Cấu trúc 13 số, 5 danh mục, 6 bool đứng cạnh id và nhãn chỉ có ở train. Audit đã lưu không phát hiện missing, vô cực, dòng/ID trùng hay giao ID. Notebook có tỷ lệ Gift Cards 7,30% và ip_country_mismatch=True 16,50%. Đó là tỷ lệ quan sát theo nhóm, chưa cho biết lợi ích khi giữ các feature khác. Dự án thiếu timestamp đáng tin và mã khách hàng để lập time/group split. Khi nói về ứng dụng, hỏi khi nào merchant_risk_score và cờ AI có mặt. [docs/01_DATA_ANALYSIS.md](../../../docs/01_DATA_ANALYSIS.md) · [notebooks/01_eda.ipynb](../../../notebooks/01_eda.ipynb)

## F — Phân tích source code

**validate_test.** Validator nhận DataFrame test có đúng schema không kèm nhãn, kiểm cột và giá trị rồi trả bảng. Hàm kế tiếp đọc train từ CSV trước khi kiểm. [src/data/loading.py](../../../src/data/loading.py)

```python
def validate_test(frame: pd.DataFrame) -> pd.DataFrame:
    """Kiểm tra DataFrame test rồi trả về nguyên trạng."""
    _check_columns(frame, TEST_COLUMNS, "test")
    _check_features(frame, "test")
    return frame
```

## G — Sai lầm thường gặp

Số hàng trùng hoàn toàn, ID trùng và hai hàng khác ID có feature giống nhau là ba kiểm tra khác nhau. Một nhóm chưa thấy khi train không tự động là dữ liệu hỏng; encoder cần quy tắc cho category mới. Tương quan thấp cũng chưa loại khả năng có tương tác phi tuyến.

## H — Câu hỏi vấn đáp

**Cơ bản · ID dùng để làm gì?**

Dùng ghép hàng và giữ thứ tự submission.

*Hỏi tiếp.* Vì sao đổi ID có thể phá kết quả mà score vẫn hữu hạn?

**Hiểu · Outlier khác missing ra sao?**

Outlier có giá trị nhưng xa phần lớn mẫu. Missing thiếu giá trị để mô hình đọc.

*Hỏi tiếp.* Có nên xoá mọi hàng trên rào IQR?

**Dự án · Kể hai điểm bất định của schema nghiệp vụ.**

Repo không xác định thời điểm sinh merchant risk và cờ AI trong quy trình thực tế.

*Hỏi tiếp.* Làm gì nếu chúng chỉ có sau khi điều tra?

**Phản biện · Gift có fraud rate cao có chứng minh tác động nhân quả?**

Không đủ. Chỉ là tỷ lệ nhóm; khác kích thước và bối cảnh có thể giải thích chênh.

*Hỏi tiếp.* Cần đo điều gì khi đánh giá utility của feature?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Nếu 4 fraud trong 80 Gift và 15 trong 1.000 hàng toàn tập, tính hai tỷ lệ.
2. Vẽ header train/test/submission bằng nhóm cột.
3. Vì sao độ lệch train/test nhỏ theo một feature chưa bảo đảm mô hình tổng quát?

## J — Tổng kết

Giữ mối liên hệ giữa mỗi hàng, nhãn và ID. Dùng EDA đặt giả thuyết, và kiểm tra nguồn gốc feature khi suy rộng.

- [ ] Phân loại được 24 cột theo ba nhóm.
- [ ] Tính được tỷ lệ nhóm và rào IQR.
- [ ] Nêu hai giới hạn nghiệp vụ khi giải thích EDA.

## Lời giải phần I

1. 5% so với 1,5%. Ghi mẫu số trước khi diễn giải.
2. Train: id, 24 feature, is_fraud. Test: id, 24 feature. Submission: id, is_fraud score.
3. Có thể đổi tương quan giữa các feature, đổi liên hệ feature–label hoặc khác phân phối theo khách hàng và thời gian.

[Tiếp tục D2](D2_SPLITTING_CV_AND_LEAKAGE.md)
