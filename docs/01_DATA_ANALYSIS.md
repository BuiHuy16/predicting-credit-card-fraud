# Phân tích dữ liệu

## Dữ liệu và bài toán

Giai đoạn xây dựng mô hình cơ sở bắt đầu từ ba tệp `datasets/raw/train.csv`, `test.csv` và `sample_submission.csv` của Kaggle Playground Series S6E11. Bài toán là dự đoán xác suất giao dịch gian lận (`is_fraud`). Bản kiểm kê ban đầu ghi nhận 699.960 dòng train, 299.984 dòng test, 24 đặc trưng chung, một cột `id` và nhãn chỉ có trong train. Trong 24 đặc trưng có 13 biến số, 5 biến phân loại dạng chuỗi và 6 biến boolean. `id` dùng để đối chiếu dòng, không được đưa mặc định vào mô hình.

Lớp gian lận chiếm khoảng 1,67% train. Trên holdout cố định có 2.338 giao dịch gian lận trong 139.992 dòng. Vì lớp dương hiếm, accuracy đơn thuần không đủ để đánh giá mô hình; giao thức metric được trình bày tại [02_VALIDATION_PROTOCOL.md](02_VALIDATION_PROTOCOL.md).

Audit ban đầu ghi nhận **11.689 fraud / 699.960 giao dịch train (1,669953%)**. Ba CSV không có giá trị thiếu; không phát hiện `inf` ở biến số, dòng trùng hoàn toàn, ID trùng hoặc ID giao nhau giữa train và test. Train/test có cùng 24 feature và cùng tập category quan sát được. `sample_submission.csv` có đúng hai cột `id`, `is_fraud`; giá trị `is_fraud` hằng `0.0166995256871821` là placeholder, không phải dự đoán mô hình. Những kết quả này lấy từ bản audit gốc trong lịch sử Git và được notebook kiểm tra lại.

| Nhóm feature | Cột trong dữ liệu |
|---|---|
| Numerical (13) | `amount_usd`, `hours_since_last_txn`, `txn_count_last_24h`, `distance_from_home_km`, `card_age_months`, `customer_age`, `account_balance_usd`, `cvv_retry_count`, `velocity_score`, `time_of_day_hour`, `day_of_week`, `merchant_risk_score`, `prior_disputes` |
| Categorical (5) | `merchant_category`, `card_type`, `auth_method`, `channel`, `device_type` |
| Boolean (6) | `is_foreign_transaction`, `is_new_merchant`, `used_vpn`, `ip_country_mismatch`, `billing_shipping_mismatch`, `is_ai_generated_scam_attempt` |

## Khảo sát và EDA

Nhóm kiểm tra schema, kiểu dữ liệu, giá trị thiếu, giá trị trùng, tính duy nhất của ID, phân phối nhãn và khác biệt train/test. Các tệp gốc được đọc để phân tích, không sửa trực tiếp. Kiểm tra ban đầu cho thấy phân phối train/test khá gần nhau; chưa có timestamp giao dịch hoặc customer/group ID đủ tin cậy để xác lập time split hay group split. ID tuần tự không được xem là timestamp.

EDA phân biệt biến số, categorical và boolean trước khi chọn tiền xử lý. Các phép kiểm tra outlier và tương quan được dùng để đặt giả thuyết, không tự động loại đặc trưng. `merchant_risk_score` và `is_ai_generated_scam_attempt` cần xác minh khả năng có mặt tại thời điểm dự đoán nếu đem mô hình vào vận hành thực tế; dữ liệu hiện có chưa đủ để kết luận chúng gây leakage. Notebook trong `notebooks/` và mã đọc dữ liệu tại [`src/data/loading.py`](../src/data/loading.py) lưu phần triển khai. Các con số chi tiết hơn về từng cột có thể truy lại từ dữ liệu gốc và notebook EDA.

Notebook [`01_eda.ipynb`](../notebooks/01_eda.ipynb) báo cáo fraud rate cao ở `merchant_category=Gift Cards` (690/9.456; 7,30%), `Crypto Exchange` (345/5.285; 6,53%), `Gaming` (1.311/23.784; 5,51%) và `auth_method=No Authentication` (4.322/67.060; 6,44%). Một số cờ có tỷ lệ cao hơn tỷ lệ chung: `ip_country_mismatch=True` (1.866/11.312; 16,50%), `billing_shipping_mismatch=True` (1.176/9.054; 12,99%) và `is_foreign_transaction=True` (1.521/12.098; 12,57%). Đây là thống kê đơn biến trên train, không chứng minh quan hệ nhân quả hoặc hiệu quả của từng feature khi kết hợp trong mô hình.

Notebook dùng histogram, boxplot, tỷ lệ theo category, IQR, tương quan Pearson/Spearman và so sánh train/test bằng KS cho biến số. Biểu đồ fraud/non-fraud lấy mẫu tối đa 50.000 dòng để dễ đọc, còn các bảng thống kê dùng toàn bộ dữ liệu. Điểm nằm ngoài rào IQR không bị xóa tự động vì giao dịch hiếm có thể chứa tín hiệu gian lận. KS và chênh lệch category giúp tìm drift, nhưng không chứng minh test có cùng cơ chế sinh dữ liệu. Không có timestamp hoặc customer ID đáng tin cậy để kiểm tra drift theo thời gian hay theo khách hàng.

## Kết luận cho bước mô hình hóa

Nhóm giữ toàn bộ 24 đặc trưng ban đầu, tách `id` và target khỏi ma trận đầu vào, dùng stratified holdout cố định để so sánh ML/DL. Imputation, scaling và encoding phải được fit trên phần train của mỗi lần đánh giá. Các phép mã hóa dựa trên target ở giai đoạn tối ưu được fit theo fold. Đây là quyết định về giao thức nghiên cứu, không phải khẳng định dữ liệu không có rủi ro leakage trong mọi bối cảnh sử dụng.
