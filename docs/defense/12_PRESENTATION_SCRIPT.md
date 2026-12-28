# Kịch bản trình bày và bảo vệ · Predicting Credit Card Fraud

Dùng **phiên bản B** khi được chủ động trình bày. Chọn **A** nếu có 5 phút hoặc **C** nếu có khoảng 10 phút và giảng viên muốn nghe kỹ hơn. Chỉ đọc các đoạn văn dưới tiêu đề đánh số. Các mốc là ước tính theo độ dài lời thoại, có tính thêm nhịp đọc số và dừng ngắn để chỉ hình. Khi tập, bấm giờ từ câu chào đến câu mời vấn đáp. Nếu chậm nhịp, có thể gộp các ví dụ EDA còn một ví dụ và chỉ vào Bảng III khi nói chênh lệch điểm.

[Bản A · 5 phút](#ban-a) · [Bản B · 7–8 phút](#ban-b) · [Bản C · 10 phút](#ban-c) · [Ghi nhớ và vấn đáp](#van-dap)

<a id="ban-a"></a>

## Phiên bản A · 5 phút

### 1. Mở đầu và dữ liệu · 0:00–0:48

Em xin phép trình bày tổng quan về đề tài và quá trình nghiên cứu của nhóm em. Bài toán của nhóm là xếp những giao dịch thẻ tín dụng có khả năng gian lận lên cao để ưu tiên kiểm tra. Trong dự án, em trực tiếp phụ trách Deep Learning và Integration, gồm huấn luyện MLP, đọc đường học, tích hợp dự đoán và xuất tệp nộp.

Dữ liệu Kaggle có gần 700 nghìn giao dịch có nhãn, mỗi giao dịch có 24 đặc trưng. Chỉ khoảng 1,67% là gian lận. Nếu đoán tất cả đều hợp lệ, accuracy vẫn hơn 98% mà bỏ sót toàn bộ gian lận. Khi khảo sát dữ liệu, nhóm thấy tỷ lệ gian lận ở các giao dịch có quốc gia IP bất nhất là 16,5%. Đó là tín hiệu để khảo sát thêm, còn nguyên nhân thì dữ liệu này chưa cho biết.

### 2. Tiền xử lý và đánh giá · 0:48–1:34

Để so công bằng, nhóm dùng chung một holdout 20%, chia phân tầng để giữ tỷ lệ gian lận. Các bước tiền xử lý chỉ học trên phần train tương ứng. MLP và Logistic Regression chuẩn hóa biến số và one-hot biến danh mục. Nhánh cây giữ thang đo số và mã hóa danh mục bằng số nguyên. Khi xác nhận cải tiến bằng năm fold, mỗi hàng nhận dự đoán từ mô hình chưa học trên hàng đó. Đây là dự đoán ngoài fold, hay OOF. Với đặc trưng dùng nhãn, nhóm chia thêm fold bên trong để một hàng train được mã hóa từ nhãn của các hàng khác.

Nhóm chọn ROC-AUC vì Kaggle chấm khả năng xếp giao dịch gian lận cao hơn giao dịch hợp lệ qua các ngưỡng. Nhóm xem thêm Average Precision để đọc chất lượng xếp hạng ở lớp hiếm.

### 3. Phase 1, MLP và tích hợp · 1:34–2:35

Nhóm lấy Logistic Regression làm mốc tuyến tính, thử Random Forest rồi so ba mô hình boosting là XGBoost, LightGBM và CatBoost. Trên cùng holdout, XGBoost với đặc trưng mở rộng dẫn nhóm mô hình đơn Phase 1, đạt ROC-AUC khoảng 0,9434. MLP tốt nhất đạt khoảng 0,9403.

Phần em phụ trách là MLP có hai tầng ẩn 128 và 64 nút, dùng ReLU và dropout. Mạng trả một logit, tức điểm thô, rồi dùng sigmoid khi suy luận. Trong năm lần chạy, cấu hình giảm tốc độ học đạt ROC-AUC holdout cao nhất của MLP, dù chỉ nhỉnh hơn các cấu hình gần nhất.

Ở bước tích hợp, em ghép điểm theo ID. Nhóm thử cộng xác suất và cộng thứ hạng của ba mô hình boosting cùng MLP. Tổ hợp thứ hạng đạt khoảng 0,9440 trên holdout, cao hơn XGBoost đứng riêng. MLP nhận 5% trọng số trong tổ hợp này. Mức tăng còn nhỏ, nên nhóm chuyển sang tìm tín hiệu mới trong đặc trưng.

### 4. Phase 2, từ mã hóa chữ số đến refit · 2:35–4:11

Nhóm đặt câu hỏi liệu các chữ số của số tiền hay điểm rủi ro có chứa tín hiệu mà cây chưa khai thác hết. Ở V1, nhóm thử Digit Target Encoding. Chẳng hạn, lấy hai số cuối của số tiền tính theo xu làm khóa, rồi ước lượng tỷ lệ gian lận của nhóm có cùng khóa từ các fold được phép học. Nhóm kéo ước lượng của các nhóm ít mẫu về tỷ lệ chung để giảm dao động. Tổ hợp cây nông với đặc trưng này nâng ROC-AUC holdout lên khoảng 0,9460.

Vì kết quả đó, V2 mở rộng các khóa số và ghép với ngữ cảnh. V3 xem lại những ca V2 xếp thấp rồi thử ghép chữ số với phương thức xác thực. Mức tăng của V3 khá nhỏ, nên V4 thử EBM, một mô hình cộng đóng góp của từng đặc trưng và một số cặp tương tác. Nhóm giữ tổ hợp 80% thứ hạng V2 và 20% thứ hạng EBM vì nó cải thiện so với V2. V5 thử dùng Logistic Regression để học cách ghép dự đoán. Điểm holdout tăng rất ít và khoảng tin cậy của mức tăng chứa 0, nên nhóm giữ kiến trúc V4 cho bước huấn luyện lại.

Ở V6, nhóm chia lại toàn bộ dữ liệu có nhãn thành năm fold để huấn luyện lại bốn nhánh XGBoost, rồi lấy trung bình dự đoán test của từng nhánh. EBM chạm giới hạn RAM nên V6 dùng dự đoán EBM cũ. V7 giảm dữ liệu giữ trong bộ nhớ để huấn luyện xong EBM, rồi thay đúng nguồn dự đoán đó. Cả hai vẫn dùng lại tổ hợp ML/DL cũ. Khi holdout cũ đã tham gia huấn luyện lại, nhóm dùng điểm Kaggle để so hai tệp cuối.

### 5. Kết quả, giới hạn và mời vấn đáp · 4:11–5:00

Trong 12 lần nộp của nhóm, V6 cao nhất trên Private với 0,94746. V7 cao nhất trên Public với 0,95024. Thay EBM có thể đổi thứ tự một số giao dịch. Public và Private được chấm trên hai phần test khác nhau nên chênh lệch nhỏ có thể đi ngược chiều. Nhóm chưa biết nhóm giao dịch nào tạo ra chênh lệch đó vì nhãn test được giữ kín.

Kết quả cho thấy nhóm cải thiện được khả năng xếp hạng trên dữ liệu cuộc thi. Để đánh giá khả năng dùng thực tế, nhóm cần dữ liệu có mốc thời gian và mã khách hàng đáng tin cậy, kiểm tra các đặc trưng có sẵn lúc dự đoán và chọn ngưỡng theo chi phí bỏ sót, cảnh báo sai. Em xin dừng phần trình bày tại đây và xin phép trả lời câu hỏi của thầy cô ạ.

<a id="ban-b"></a>

## Phiên bản B · 7–8 phút · Bản ưu tiên

### 1. Giới thiệu đề tài và mục tiêu · 0:00–0:26

Em xin phép trình bày tổng quan về đề tài và quá trình nghiên cứu của nhóm em. Nhóm làm bài toán dự đoán gian lận giao dịch thẻ tín dụng trên Kaggle. Mục tiêu là cho mỗi giao dịch một điểm để xếp những giao dịch đáng kiểm tra lên trước. Nhóm xây dựng và so sánh các mô hình, rồi nghiên cứu cách cải thiện thứ hạng đó. Em trực tiếp phụ trách Deep Learning và Integration, gồm MLP, phân tích đường học, tích hợp dự đoán và xuất tệp nộp.

### 2. Dữ liệu, EDA và độ khó · 0:26–1:10

Dữ liệu huấn luyện có gần 700 nghìn giao dịch và 24 đặc trưng, gồm số tiền, thông tin xác thực và các cờ rủi ro. Tập test có gần 300 nghìn giao dịch với nhãn ẩn. Điểm khó nhất là chỉ khoảng 1,67% giao dịch có nhãn gian lận. Nếu dự đoán mọi giao dịch đều hợp lệ thì accuracy đã hơn 98%, dù bỏ sót toàn bộ gian lận.

Khi khảo sát dữ liệu, nhóm thấy tỷ lệ gian lận của nhóm Gift Cards khoảng 7,3% và của nhóm có quốc gia IP bất nhất khoảng 16,5%. Các tỷ lệ này gợi ý biến nào đáng xem kỹ hơn. Nhóm cũng giữ các giá trị bất thường vì giao dịch hiếm có thể chứa tín hiệu cần tìm. Từ đó, câu hỏi tiếp theo là làm sao kiểm tra các tín hiệu này trên những giao dịch mà mô hình chưa học.

### 3. Tiền xử lý và phương pháp đánh giá · 1:10–2:11

Nhóm cố định một phép chia phân tầng 80/20 theo ID để mọi mô hình được so trên cùng một holdout. Phân tầng giúp giữ tỷ lệ gian lận gần như nhau ở cả hai phần. Với Logistic Regression và MLP, nhóm chuẩn hóa biến số và dùng one-hot, tức chuyển danh mục thành các cột chỉ báo. Nhánh cây giữ thang đo số và mã hóa danh mục bằng số nguyên. Các bước điền giá trị, chuẩn hóa và mã hóa chỉ học trên phần train rồi áp dụng lại khi dự đoán.

Khi dùng năm fold, mỗi giao dịch trong phần train nhận điểm từ mô hình chưa fit trên giao dịch đó. Ghép các điểm này lại, nhóm có dự đoán ngoài fold, hay OOF. Với target encoding, tức mã hóa bằng thống kê nhãn, nhóm dùng thêm fold bên trong để nhãn của chính một hàng train không đi vào đặc trưng của hàng đó. Tập xác thực nhận thống kê học từ phần train tương ứng.

Nhóm lấy ROC-AUC làm thước đo chính vì Kaggle chấm khả năng xếp ca gian lận cao hơn giao dịch hợp lệ. Nhóm xem thêm Average Precision, viết tắt là AP, để biết độ chính xác của cảnh báo thay đổi thế nào khi cố tìm thêm các ca gian lận. Còn để quyết định có phát cảnh báo hay không, nhóm cần đánh giá ở một ngưỡng cụ thể.

### 4. Phase 1, từ mô hình cơ sở đến MLP · 2:11–3:30

Với cùng holdout, nhóm thử Logistic Regression làm mốc tuyến tính, Random Forest làm mốc phi tuyến, rồi thử XGBoost, LightGBM và CatBoost. Ba phương án boosting cơ sở đạt ROC-AUC quanh 0,943, cao hơn Logistic Regression khoảng 0,939 và Random Forest khoảng 0,925. Trong ba phương án boosting cơ sở, XGBoost dẫn về ROC-AUC, còn CatBoost dẫn về AP. Khi dùng đặc trưng mở rộng, XGBoost đạt khoảng 0,9434, cao nhất trong các mô hình đơn của Phase 1.

Ở phần Deep Learning, em triển khai một MLP cho dữ liệu bảng. Với cấu hình dùng đủ đặc trưng, mỗi giao dịch thành vector 54 chiều. Mạng có hai tầng ẩn 128 và 64 nút, dùng ReLU và dropout, rồi trả về một logit. Trong lúc huấn luyện, loss nhị phân nhận trực tiếp logit và Adam cập nhật trọng số. Lúc suy luận, em dùng sigmoid để đưa điểm về khoảng 0 đến 1.

Ở lần chạy đầu, em tạm bỏ hai biến rủi ro cần xem xét nguồn gốc. Khi đưa lại cả hai, ROC-AUC holdout tăng từ khoảng 0,923 lên 0,940, trong khi hai tầng ẩn giữ nguyên. Sau đó em thử giảm tốc độ học, tăng dropout và tăng trọng số lớp gian lận. Bản giảm tốc độ học nhỉnh nhất trong năm lần chạy, đạt khoảng 0,9403 tại epoch 11. Kết quả này đặt ra câu hỏi liệu MLP có bổ sung được cho các mô hình cây khi ghép dự đoán hay không.

### 5. Feature Engineering và Ensemble · 3:30–4:23

Ở nhánh ML, nhóm tạo thêm các biến như tổng số cờ rủi ro, tỷ lệ số tiền trên số dư và tần suất nhóm. Khi tích hợp, em đối chiếu ID và nhãn trên holdout trước khi ghép điểm. Nhóm thử trung bình xác suất của ba nhánh boosting và MLP, rồi thử chuyển điểm của từng mô hình thành thứ hạng trước khi cộng. Cách thứ hai giúp ghép các mô hình có thang điểm khác nhau.

Tổ hợp theo xác suất đạt khoảng 0,9435 trên holdout, còn tổ hợp thứ hạng tối ưu đạt 0,9440. MLP có 5% trọng số ở mỗi tổ hợp được chọn. Nhóm cũng tạo dự đoán OOF từ bốn mô hình qua năm fold. Bản CV theo thứ hạng thấp hơn mốc 0,9440 trên cùng holdout, nhưng dự đoán theo fold của bốn nhánh vẫn hữu ích cho Phase 2. Vì mức tăng từ việc ghép mô hình còn nhỏ và một số cây có khoảng cách train–holdout lớn, nhóm chuyển sang thử cây nông với đặc trưng mới.

### 6. Phase 2, từ giả thuyết chữ số đến Full-data Refit · 4:23–6:25

Câu hỏi đầu tiên là liệu chữ số trong số tiền, điểm rủi ro và tốc độ giao dịch có mang tín hiệu mà cây chưa khai thác hết. V1 thử Digit Target Encoding. Ví dụ, số tiền 123 đô la 45 xu cho khóa 45. Nhóm ước lượng tỷ lệ gian lận của các giao dịch cùng khóa từ các fold được phép học, rồi kéo tỷ lệ của nhóm ít mẫu về mức nền. XGBoost cây nông dùng các biến đó, kết hợp với dự đoán ML/DL đã có. Holdout tăng từ khoảng 0,9440 lên 0,9460, nên nhóm tiếp tục theo hướng chữ số.

Ở V2, nhóm mở rộng sang các biến số khác và thử khóa ghép, chẳng hạn chữ số của điểm rủi ro đi cùng số lần nhập lại CVV. Hai nhánh mới kết hợp với V1 đưa holdout lên khoảng 0,9467. Vẫn còn những giao dịch gian lận bị xếp thấp, nên V3 xem lại dự đoán OOF rồi thử Precision Encoding, lấy chữ số chi tiết hơn và ghép một số khóa với phương thức xác thực. Cả năm fold cùng tăng, nhưng mức tăng holdout rất nhỏ. Nhóm vì vậy thử một mô hình có cách học khác để bổ sung cho XGBoost.

Đó là EBM, hay Explainable Boosting Machine. EBM cộng các đóng góp học được từ từng đặc trưng và một số cặp tương tác. V4 ghép 80% thứ hạng V2 với 20% thứ hạng EBM. Tổ hợp cải thiện so với V2 trên cả năm fold và trên holdout. EBM đứng riêng vẫn có AP holdout nhỉnh hơn tổ hợp. Sang V5, nhóm thử stacking, tức dùng Logistic Regression học cách ghép bốn nguồn dự đoán. Điểm holdout tăng nhẹ, nhưng khoảng tin cậy của mức tăng chứa 0. Nhóm nộp V5 như một phương án riêng và giữ kiến trúc V4 để huấn luyện lại.

Sau khi chốt kiến trúc, nhóm muốn tận dụng thêm dữ liệu có nhãn. Với Full-data Refit, nhóm chia lại toàn bộ gần 700 nghìn giao dịch có nhãn thành năm fold. Mỗi mô hình dùng bốn fold để học, rồi nhóm lấy trung bình năm dự đoán test cho mỗi nhánh. V6 hoàn tất bốn nhánh XGBoost. Lượt huấn luyện lại EBM chạm giới hạn RAM, nên V6 dùng dự đoán EBM từ V4. V7 giảm dữ liệu giữ trong bộ nhớ và hoàn tất năm fold EBM. Nhóm chỉ thay nguồn dự đoán EBM, giữ bốn nhánh XGBoost của V6 và phần ML/DL cũ.

### 7. Kết quả nội bộ và Kaggle · 6:25–7:16

Từ V1 đến V5, nhóm đọc điểm OOF và holdout ở hai cột riêng. Với V6 và V7, holdout cũ đã tham gia huấn luyện lại, nên nhóm báo cáo điểm của hai tệp cuối trên test ẩn Kaggle. Các tệp nộp có một điểm cho mỗi ID test, theo đúng thứ tự mẫu. Kaggle chấm ROC-AUC trực tiếp từ các điểm xếp hạng đó.

Trong 12 lần nộp của nhóm, V6 cao nhất trên Private với 0,94746. V7 cao nhất trên Public với 0,95024. So với V6, V7 tăng 0,00007 ở Public và giảm 0,00008 ở Private. Khi thay dự đoán EBM, thứ tự một số giao dịch có thể đổi. Hai phần test gồm những giao dịch khác nhau, nên chiều thay đổi có thể khác nhau. Nhãn test được giữ kín và mức chênh rất nhỏ, nên nhóm chưa xác định được nguyên nhân của sự đảo chiều hay ưu thế ổn định của một phiên bản.

### 8. Hạn chế, hướng phát triển và kết luận · 7:16–7:50

Nhóm đã xem lại cùng OOF và holdout qua nhiều lần lựa chọn, nên điểm nội bộ có thể lạc quan. Dữ liệu cũng thiếu mốc thời gian và mã khách hàng đủ tin cậy để kiểm tra khả năng tổng quát hóa theo thời gian hoặc theo khách hàng. Nếu phát triển tiếp, nhóm sẽ ưu tiên đánh giá trên tập giữ riêng, kiểm tra thời điểm các đặc trưng thực sự có sẵn và chọn ngưỡng cảnh báo theo chi phí. Trong phạm vi cuộc thi, kết quả chính là nhóm đã cải thiện được khả năng xếp hạng bằng đặc trưng chữ số, EBM và huấn luyện lại từng phần. Em xin hết phần trình bày và xin phép trả lời câu hỏi của thầy cô ạ.

<a id="ban-c"></a>

## Phiên bản C · 10 phút

### 1. Mở đầu · 0:00–0:26

Em xin phép trình bày tổng quan về đề tài và quá trình nghiên cứu của nhóm em. Đề tài là dự đoán gian lận giao dịch thẻ tín dụng trên bộ dữ liệu Kaggle Playground Series. Nhóm muốn xếp các giao dịch có dấu hiệu gian lận lên trước để ưu tiên kiểm tra. Em phụ trách Deep Learning và Integration, cụ thể là xây dựng và đánh giá MLP, đọc đường học, tích hợp dự đoán và xuất tệp nộp. Em xin bắt đầu từ dữ liệu mà cả nhóm dùng chung.

### 2. Dữ liệu và phân tích khám phá · 0:26–1:18

Tập train có gần 700 nghìn giao dịch, trong đó khoảng 1,67% được gắn nhãn gian lận. Tập test có gần 300 nghìn giao dịch, nhãn do Kaggle giữ. Mỗi giao dịch có 24 đặc trưng, gồm 13 biến số, 5 biến danh mục và 6 cờ nhị phân. Nếu đoán tất cả đều hợp lệ, accuracy vẫn hơn 98%. Vì vậy, mục tiêu thực sự của phép đánh giá là xem các ca hiếm được xếp ở đâu.

Trong EDA, nhóm thấy nhóm Gift Cards có khoảng 7,3% gian lận, nhóm không xác thực khoảng 6,44%, còn nhóm có quốc gia IP bất nhất khoảng 16,5%. Một số nhóm có thể chồng lấp. Những con số ấy giúp nhóm đặt giả thuyết về tương tác và rủi ro. Nhóm giữ lại các giao dịch bị đánh dấu bất thường vì một giá trị hiếm có thể là tín hiệu. Để biết chúng có ích cho mô hình hay không, nhóm cần so sánh trên cùng một giao thức.

### 3. Tiền xử lý, holdout và metric · 1:18–2:21

Nhóm chia phân tầng 80/20, giữ cố định ID của holdout với seed 42. Phần train có khoảng 560 nghìn giao dịch và holdout khoảng 140 nghìn. Các bộ biến đổi được học trên phần train tương ứng. Logistic Regression và MLP chuẩn hóa biến số và one-hot biến danh mục. Nhánh cây giữ thang đo và dùng mã hóa số nguyên cho danh mục.

Nhóm dùng năm fold trên phần train để xác nhận các cải tiến. Mỗi hàng được chấm bởi mô hình học từ các fold khác, rồi ghép thành dự đoán OOF. Năm fold bên trong giúp mã hóa mỗi hàng train từ nhãn của những hàng khác. Fold xác thực, holdout và test dùng mapping học từ phần train ngoài. Các phép thử sàng lọc ba fold dùng để chọn hướng. Khi xác nhận, nhóm so trên cùng năm fold.

Nhóm chọn ROC-AUC vì đó là metric của Kaggle và phù hợp với đầu ra dạng thứ hạng. Có thể hiểu là mức độ mô hình xếp một ca gian lận ngẫu nhiên cao hơn một giao dịch hợp lệ ngẫu nhiên. AP bổ sung góc nhìn về precision khi tăng recall, hữu ích khi lớp dương hiếm. Hai chỉ số đều dựa trên dãy điểm, còn một quyết định cảnh báo cụ thể cần một ngưỡng.

### 4. Phase 1 và phần Deep Learning · 2:21–4:16

Nhóm dùng Logistic Regression để có mốc tuyến tính, Random Forest để thử lấy trung bình nhiều cây, rồi so ba họ boosting. Trên holdout, Logistic đạt khoảng 0,9392 và Random Forest đạt 0,9246. Trong ba bản boosting cơ sở, XGBoost dẫn về ROC-AUC, còn CatBoost dẫn về AP. Khi có thêm đặc trưng, XGBoost lên khoảng 0,9434 và LightGBM khoảng 0,9431. Một số mô hình, đặc biệt là LightGBM, có điểm train cách khá xa holdout. Điều đó khiến nhóm quan tâm đến độ phức tạp của cây ở Phase 2.

Phần em trực tiếp làm là MLP PyTorch. Sau tiền xử lý, bản dùng đủ đặc trưng nhận 54 giá trị cho mỗi giao dịch. Hai tầng ẩn 128 và 64 nút có ReLU để học quan hệ phi tuyến và dropout để hạn chế quá khớp. Tầng cuối trả một logit. Trong mỗi batch, em tính loss nhị phân trực tiếp từ logit, lan truyền ngược để tính gradient và dùng Adam cập nhật trọng số. Khi suy luận, em dùng sigmoid. Em đọc đường học và lưu checkpoint theo ROC-AUC holdout. Loss là mục tiêu cập nhật tham số, còn ROC-AUC giúp chọn epoch có thứ hạng tốt nhất.

Trong năm lần chạy, bản v1 của MLP tạm bỏ điểm rủi ro merchant và cờ nghi lừa đảo do AI tạo. Bản v2 đưa lại cả hai, giữ cấu trúc hai tầng ẩn và nâng ROC-AUC từ khoảng 0,923 lên 0,940. Nhóm chưa tách riêng hiệu ứng của từng biến. Khi so các biến thể v2, chạy với tốc độ học 0,0005 nhỉnh nhất, đạt khoảng 0,9403 ở epoch 11. Tăng dropout cho điểm rất gần. Bản tăng trọng số lớp gian lận đạt recall khoảng 85,5% tại ngưỡng 0,5, kèm hơn 17 nghìn cảnh báo sai và ROC-AUC thấp hơn. Với mục tiêu xếp hạng, em chọn bản giảm tốc độ học. Do MLP đứng riêng vẫn dưới XGBoost, bước tiếp theo là thử xem hai cách học có bổ sung được cho nhau hay không.

### 5. Feature Engineering và Integration · 4:16–5:25

Trong pipeline ML, nhóm tạo đặc trưng như số cờ rủi ro bật, tỷ lệ số tiền trên số dư và trung bình nhãn theo danh mục có làm mượt. Khi ghép các nguồn dự đoán, phần em phụ trách là kiểm tra cùng ID, cùng nhãn trên holdout và đúng thứ tự ID mẫu khi xuất test. Nếu ghép lệch hàng thì phép so và tệp nộp đều mất ý nghĩa.

Nhóm tìm trọng số trên holdout cho bốn nguồn là XGBoost, CatBoost, LightGBM và MLP. Tổ hợp xác suất được chọn đạt khoảng 0,9435. Sau khi mở rộng đặc trưng, tổ hợp theo thứ hạng đạt 0,9440, với trọng số theo thứ tự là 30%, 30%, 35% và 5%. Xếp hạng từng nguồn trước khi cộng giúp giảm ảnh hưởng của khác biệt thang điểm. Điểm cuối biểu diễn thứ tự ưu tiên. MLP là thành phần nhỏ, và mức tăng của cả tổ hợp còn đến từ cách chọn các nhánh và đặc trưng.

Nhóm cũng so trung bình xác suất, trung bình thứ hạng và stacking qua năm fold. Trung bình thứ hạng dẫn nhóm CV trên holdout với khoảng 0,9439, vẫn dưới mốc 0,9440. Bước này tạo dự đoán OOF và test của bốn nhánh để dùng lại khi nghiên cứu các đặc trưng mới.

### 6. Phase 2, những quyết định từ V1 đến V7 · 5:25–8:17

Nhóm quan sát thấy các đuôi số tiền có tỷ lệ gian lận khác nhau. Thêm phần xu trực tiếp vào cây chưa cho cải thiện ổn định. Vì vậy ở V1, nhóm thử Digit Target Encoding. Với số tiền 123 đô la 45 xu, nhóm lấy khóa 45 rồi học tỷ lệ gian lận của các hàng cùng khóa trong fold. Với khóa ít mẫu, ước lượng được kéo về tỷ lệ nền. Nhóm ghép hai nhánh XGBoost nông dùng chữ số với dự đoán ML/DL đã có. ROC-AUC holdout lên khoảng 0,9460, nên nhóm tiếp tục theo hướng này.

V2 mở rộng các biến số và thêm khóa ghép, ví dụ tiền tố điểm rủi ro đi cùng số lần nhập lại CVV. Nhóm ghép xác suất của hai nhánh mới, mỗi nhánh 40%, và 20% từ V1. Holdout tăng lên khoảng 0,9467. Từ các ca V2 xếp thấp trong OOF, nhóm phát triển Precision Encoding ở V3, thêm vị trí chữ số và ghép khóa với phương thức xác thực. Nhánh mới chiếm 20% trong tổ hợp thứ hạng với V2. Cả năm fold tăng, nhưng holdout chỉ nhích khoảng 0,00006. Từ đó nhóm tìm cách học khác để bổ sung cho XGBoost.

V4 thử EBM, Logistic Regression và MLP với các đặc trưng chữ số chi tiết. EBM, hay Explainable Boosting Machine, cộng đóng góp của từng biến và một số cặp tương tác vào logit. Đây là ứng viên mới có ROC-AUC tốt nhất. Nhóm giữ 80% thứ hạng V2 và 20% thứ hạng EBM vì cải thiện so với V2 ở cả năm fold và holdout. EBM đơn lẻ vẫn có AP holdout cao hơn tổ hợp.

Ở V5, Logistic Regression tầng hai học cách kết hợp V2 với ba luồng EBM, Logistic Regression và MLP đã thử ở V4. Nhóm xuất một bản nộp từ dự đoán stacking đã lưu. Điểm holdout nhỉnh hơn, nhưng khi lấy mẫu lại cùng các giao dịch cho cả hai phương án, khoảng tin cậy của chênh lệch chứa 0. Các dự đoán cơ sở dùng chung các fold cố định, nên phép thử chưa đánh giá độc lập toàn bộ quy trình lựa chọn. Nhánh LightGBM dùng hàm tuyến tính ở lá cũng thấp hơn V4 trên holdout khi xác nhận blend. Bước refit vì vậy quay về cấu trúc V4.

Nhóm muốn tận dụng thêm nhãn sau khi đã chốt kiến trúc. Ở V6, nhóm chia toàn bộ 699.960 hàng có nhãn thành năm fold, huấn luyện bốn nhánh XGBoost, mỗi nhánh có năm mô hình. Mỗi mô hình học trên bốn fold, tương đương 559.968 hàng. Nhóm lấy trung bình năm dự đoán test mỗi nhánh. EBM ở V6 chạm ngưỡng bộ nhớ, nên nhóm giữ dự đoán EBM V4. Sang V7, nhóm thử một cách mã hóa bỏ riêng từng hàng và vài cấu hình EBM nhỏ hơn. Các phép sàng lọc không ủng hộ việc đổi cấu hình. Nhóm giảm các bảng giữ trong RAM, chỉ giữ ma trận test cần cho dự đoán và chạy EBM với một worker. V7 hoàn tất năm fold EBM mới. Công thức cuối vẫn là 80% thứ hạng của khối XGBoost và prior ML/DL, cộng 20% thứ hạng EBM. Giữa V6 và V7, phần thay đổi là dự đoán EBM.

### 7. Kết quả và cách đọc hai bảng điểm · 8:17–9:11

Trên holdout, ROC-AUC đi từ khoảng 0,9440 ở tổ hợp thứ hạng Phase 1 lên 0,9469 ở V4 và 0,9470 ở stack V5. Cột OOF đánh giá trên các giao dịch khác. Holdout cũ đã tham gia refit, nên nhóm so hai tệp cuối trên test Kaggle. Hai tệp CSV cũng được dựng lại từ dự đoán đã lưu, với thứ tự ID và mã kiểm tra tệp khớp bản gốc.

Trong 12 lần nộp, V6 cao nhất trên Private với 0,94746, còn V7 cao nhất trên Public với 0,95024. Khi thay EBM, một số ca gian lận có thể đổi vị trí so với ca hợp lệ. Hai phần test gồm những giao dịch khác nhau, nên thay đổi ấy có thể làm điểm tăng ở một phần và giảm ở phần kia. Chênh lệch rất nhỏ và nhóm không có nhãn để xác định nguyên nhân cụ thể. Kết luận của nhóm giới hạn ở kết quả đo trên từng phần test.

### 8. Hạn chế và chuyển sang vấn đáp · 9:11–10:00

Giới hạn đầu tiên là nhóm đã dùng lại OOF và holdout để lựa chọn nhiều lần. Nếu làm tiếp, em sẽ dành một tập đánh giá cuối tách khỏi quá trình chọn mô hình. Giới hạn thứ hai là chưa có mốc thời gian hay mã khách hàng đủ tin cậy để đánh giá theo thời gian hoặc theo nhóm. Khi có dữ liệu phù hợp, nhóm cần kiểm tra thời điểm đặc trưng có sẵn, thử bỏ từng nhóm đặc trưng để đo đóng góp, rồi đánh giá ngưỡng theo chi phí cảnh báo sai và bỏ sót.

Tóm lại, qua hai phase, nhóm cải thiện khả năng xếp hạng trên dữ liệu cuộc thi bằng mã hóa chữ số theo fold, đưa EBM vào tổ hợp và huấn luyện lại từng phần. Phần em trực tiếp thực hiện là xây dựng nhánh MLP và đưa các nguồn dự đoán vào quy trình tích hợp. Em xin hết phần trình bày. Em xin phép trả lời câu hỏi của thầy cô ạ.

<a id="van-dap"></a>

## Ghi nhớ và chuyển sang vấn đáp

### Dàn ý để nói khi không nhìn văn bản

1. **Mục tiêu.** Ưu tiên giao dịch đáng kiểm tra bằng điểm xếp hạng. Em phụ trách MLP, đường học, tích hợp và xuất tệp.
2. **Dữ liệu.** 1,67% gian lận → accuracy gây hiểu nhầm → EDA tìm tín hiệu và giữ lại outlier.
3. **Đánh giá.** 80/20 phân tầng, seed 42 → một holdout chung → outer fold tạo OOF, inner fold tạo encoding → ROC-AUC chính, AP bổ sung.
4. **Phase 1.** Logistic và RF làm mốc → boosting tốt hơn về ROC-AUC trên split này → MLP `54 → 128 → 64 → 1 logit`, chọn epoch 11 cho run tốt nhất.
5. **Integration.** Đúng ID trước khi ghép → xác suất và thứ hạng → MLP có trọng số nhỏ → CV tạo các luồng dự đoán để nghiên cứu tiếp.
6. **Phase 2.** Cây nông và chữ số (V1) → thêm khóa và ngữ cảnh (V2) → xem ca bị xếp thấp (V3) → thêm EBM (V4) → stack tăng ít, chưa chắc chắn (V5) → refit XGBoost (V6) → refit thêm EBM (V7).
7. **Điểm cuối.** V6 dẫn Private, V7 dẫn Public trong 12 lần nộp của nhóm → thay EBM, hai phần test khác nhau, chênh lệch nhỏ → holdout cũ đã tham gia refit.
8. **Kết luận.** Kết quả về thứ hạng trên dữ liệu cuộc thi → kiểm tra theo thời gian/khách hàng, đặc trưng sẵn có lúc dự đoán, hiệu chuẩn và ngưỡng theo chi phí.

### Các số liệu quan trọng

- **24 đặc trưng**, gồm 13 số, 5 danh mục, 6 nhị phân. Train gốc **699.960** hàng, **11.689** gian lận (**1,67%**). Phần train dùng trước refit **559.968** hàng, **9.351** gian lận. Holdout **139.992** hàng, **2.338** gian lận. Test **299.984** hàng. Khi refit năm fold trên toàn bộ train có nhãn, mỗi mô hình fold học **559.968** hàng. Đây là cùng số hàng với phần train cũ, nhưng thành phần giao dịch khác theo fold. [Dữ liệu](../01_DATA_ANALYSIS.md) · [Giao thức](../02_VALIDATION_PROTOCOL.md)
- **MLP tốt nhất** có **54 → 128 → 64 → 1** logit, dropout **0,20**, tốc độ học **0,0005**, checkpoint **epoch 11**. Năm run ở holdout, theo thứ tự v1, v2 cơ sở, v2 tăng dropout, v2 giảm tốc độ học, v2 tăng trọng số dương, đạt ROC-AUC lần lượt **0,922535**, **0,940256**, **0,940269**, **0,940281**, **0,939942**. Run được chọn có AP **0,479217**. Với `pos_weight`, tại ngưỡng 0,50 có recall **85,50%**, precision **10,43%**, **17.173** cảnh báo sai. [Các run DL và số liệu theo ngưỡng](../../experiments/evaluation/model_analysis/dl_validation_threshold_metrics.csv) · [Cấu hình được chọn](../../configs/dl_v2_lr0005.yaml)
- **Thứ tự trọng số** là XGBoost, CatBoost, LightGBM, MLP. Probability ML/DL dùng **40/30/25/5**, Optimized Rank dùng **30/30/35/5**. CV Rank đạt **0,943855** holdout, thấp hơn **0,944010** của Optimized Rank. Phase 2 dùng lại dự đoán bốn nhánh từ CV để tạo prior theo xác suất. Khi nhắc đến **5%**, gọi đúng là trọng số của MLP trong các tổ hợp Phase 1 được chọn. [So sánh ensemble](../04_MODEL_EVALUATION.md) · [Manifest Optimized Rank](../../experiments/comparison/optimized_submission_manifest.json) · [Manifest CV](../../experiments/comparison/final_cv_ensemble_seed42/manifest.json)

| Mô hình đơn Phase 1 | ROC-AUC holdout | AP holdout |
| --- | ---: | ---: |
| Logistic Regression | 0,939222 | 0,473676 |
| Random Forest | 0,924625 | 0,357432 |
| XGBoost cơ sở | 0,942850 | 0,488621 |
| LightGBM cơ sở | 0,942481 | 0,487108 |
| CatBoost cơ sở | 0,942661 | 0,492784 |
| XGBoost đặc trưng mở rộng | **0,943388** | 0,492438 |
| LightGBM đặc trưng mở rộng | 0,943060 | 0,488550 |
| MLP tốt nhất | 0,940281 | 0,479217 |

Cột `pr_auc` trong artifact dùng `average_precision_score`. Khi nói, gọi là **AP**. [Bảng I của báo cáo](../../reports/main.pdf#page=5) · [Bảng II của báo cáo](../../reports/main.pdf#page=10) · [Sổ thực nghiệm](../../experiments/comparison/final_results.csv)

| Mốc ensemble | ROC-AUC OOF | ROC-AUC holdout | Public ROC-AUC | Private ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| ML/DL theo xác suất | — | 0,943525 | 0,94678 | 0,94290 |
| Optimized Rank | — | 0,944010 | 0,94658 | 0,94245 |
| CV Rank | 0,946629 | 0,943855 | 0,94638 | 0,94242 |
| V1, bản vòng 6 | 0,948943 | 0,945997 | 0,94951 | 0,94619 |
| V2 | 0,949599 | 0,946724 | 0,94970 | 0,94702 |
| V3 | 0,949737 | 0,946788 | 0,94957 | 0,94710 |
| V4 | 0,949976 | 0,946940 | 0,94978 | 0,94718 |
| V5, stack vòng 19 | 0,950294 | 0,947018 | 0,94976 | 0,94723 |
| V6 | — | — | 0,95017 | **0,94746** |
| V7 | — | — | **0,95024** | 0,94738 |

Cột OOF và cột holdout đo trên hai tập nội bộ riêng. Hai cột Kaggle lấy từ hai phần test ẩn. Ô trống của V6/V7 phản ánh phạm vi đánh giá của tệp nộp sau refit. Với V5, mức tăng holdout so với V4 là khoảng **0,000079** theo số chưa làm tròn. Khoảng tin cậy bootstrap cặp, phân tầng 95% trên holdout là **[−0,000134, +0,000369]**. Với V7 trừ V6, chênh **Public +0,00007**, **Private −0,00008**. [Bootstrap V5](../../experiments/deep_optimization/optimal_v5/round19_significance.json) · [Bảng điểm và ảnh 12 lần nộp](../06_KAGGLE_RESULTS.md)

### Hình, bảng và mã nguồn nên mở

Nếu chỉ mở vài trang, dùng **trang 3, 5 và 10** của PDF cho giao thức, MLP và kết quả. Số trang dưới đây tính từ trang đầu của file PDF hiện tại.

| Khi trình bày | Hình hoặc bảng để chỉ | Mở nếu được hỏi cách triển khai |
| --- | --- | --- |
| Dữ liệu, EDA | **Hình 1–2**, tỷ lệ theo nhóm và mất cân bằng. [PDF trang 2](../../reports/main.pdf#page=2) | Output đã lưu của các mục 3, 6 và 7. [Notebook EDA](../../notebooks/01_eda.ipynb) |
| Split, OOF và leakage | **Hình 3**, chỉ ba đường đi của holdout, outer fold và inner fold. [PDF trang 3](../../reports/main.pdf#page=3) | `load_split`, `make_preprocessor`, `make_tree_preprocessor`. [Chia tập](../../src/data/splitting.py) · [Tiền xử lý MLP](../../src/data/preprocessing.py) · [Nhánh cây](../../src/models/ml.py) |
| Mô hình cơ sở và Deep Learning | **Bảng I**, **Hình 4–5** cho điểm, chênh lệch train–holdout và shape MLP. **Hình 6** cho đường học và checkpoint. [PDF trang 5](../../reports/main.pdf#page=5) · [PDF trang 6](../../reports/main.pdf#page=6) | `FraudMLP`, vòng lặp epoch và suy luận. [Kiến trúc](../../src/models/mlp.py) · [Trainer](../../src/training/train_dl.py) · [Predict DL](../../src/prediction/predict_dl.py) |
| Feature Engineering và Integration | Mục III.F cho trung bình xác suất và thứ hạng. [PDF trang 5–6](../../reports/main.pdf#page=5) | `MLFeatureEngineer`, `load_and_validate_test_predictions`, `export_and_verify_submission`. [Đặc trưng ML](../../src/models/ml_features.py) · [Ghép dự đoán và xuất CSV](../../src/prediction/ensemble.py) |
| Digit Target Encoding, EBM, stacking | Mục IV.A–E. Dùng một khóa số minh họa và một dòng về 80/20. [PDF trang 6–9](../../reports/main.pdf#page=6) | `digit_keys`, `digit_target_features`, `precision_keys`, `_fit_candidate`. [V1](../../src/training/optimal_v1.py) · [V3](../../src/training/optimal_v3.py) · [V4](../../src/training/optimal_v4.py) · [Meta-model V5](../../src/training/optimal_v5_meta.py) |
| Full-data Refit và kết quả | **Hình 7**, chỉ nhánh EBM thay đổi. **Bảng II–III**, chỉ rõ ô nội bộ trống và hai điểm cao nhất. **Hình 8** nếu cần nhìn cả 12 lần nộp. [PDF trang 10](../../reports/main.pdf#page=10) · [PDF trang 11](../../reports/main.pdf#page=11) | Tìm `fit_one`, `fit_fold` và `rebuild` nếu được hỏi về ranh giới fit, bộ nhớ hoặc dựng lại tệp. [V6](../../src/training/optimal_v6.py) · [V7](../../src/training/optimal_v7.py) · [Dựng lại CSV](../../scripts/rebuild_final_submissions.py) · [Manifest V6](../../experiments/deep_optimization/optimal_v6/final_manifest.json) · [Manifest V7](../../experiments/deep_optimization/optimal_v7/final_manifest.json) |

### Các câu giảng viên có thể hỏi ngay sau từng phần

| Sau phần | Câu hỏi | Trả lời gọn trước khi giải thích thêm |
| --- | --- | --- |
| 1. Mục tiêu | “Bài toán là phân loại hay xếp hạng? Em làm phần nào?” | “Nhãn dùng để học là nhị phân, còn đầu ra nộp Kaggle là điểm để xếp hạng. Em phụ trách MLP, đọc đường học, tích hợp dự đoán và xuất tệp nộp. Các kết quả V1–V7 là kết quả nghiên cứu của nhóm.” |
| 2. Dữ liệu | “Vì sao giữ outlier? Tỷ lệ 16,5% nói lên điều gì?” | “Một số giao dịch hiếm có thể chính là tín hiệu nhóm cần giữ. 16,5% là tỷ lệ quan sát trong nhóm có quốc gia IP bất nhất. Các nhóm có thể chồng lấp, nên em dùng con số để đặt giả thuyết.” |
| 3. Đánh giá | “OOF khác holdout thế nào? Tại sao cần hai tầng fold?” | “Holdout 20% giữ riêng để so sánh trước refit. OOF sinh trên phần train 80% bằng cách để mỗi outer fold lần lượt làm tập xác thực. Inner fold chỉ nằm trong outer train và tạo encoding cho các hàng train từ nhãn của những hàng khác.” |
| 3. Metric | “AUC cao nhưng recall thấp có hợp lý không?” | “Có ạ. XGBoost mở rộng đạt ROC-AUC 0,943388 trên holdout. Tại ngưỡng 0,50 nó phát hiện 712 trong 2.338 ca gian lận, recall khoảng 30,45%. ROC-AUC đo thứ hạng qua nhiều ngưỡng, còn recall này chỉ đo ở một ngưỡng.” |
| 4. Phase 1 và MLP | “Vì sao giảm learning rate? Vì sao không dùng `pos_weight`?” | “Bản 0,0005 có ROC-AUC và AP holdout cao nhất trong năm run MLP, với chênh lệch rất nhỏ so với các run gần nhất. Tăng `pos_weight` bắt được nhiều ca hơn ở ngưỡng 0,50, kèm nhiều cảnh báo sai và ROC-AUC thấp hơn.” |
| 4. MLP | “Tại sao đầu ra chỉ có một logit và sigmoid ở đâu?” | “Một logit đủ biểu diễn điểm lớp gian lận. Khi train, loss nhận logit và xử lý sigmoid bên trong theo cách ổn định số. Khi suy luận, em áp sigmoid một lần để lấy xác suất ước lượng.” |
| 5. Integration | “Tại sao còn giữ MLP? Có thể diễn giải rank là xác suất không?” | “MLP là một nguồn dự đoán khác với trọng số nhỏ trong tổ hợp được chọn. Mức tăng cả tổ hợp chưa tách được phần đóng góp riêng của MLP. Rank cho vị trí tương đối của giao dịch. Cần một bước đánh giá hiệu chuẩn riêng để diễn giải theo xác suất.” |
| 6. Digit Target Encoding | “Khóa mới xử lý thế nào? Có thể dùng nhãn của hàng đó không?” | “Khóa chưa gặp nhận tỷ lệ nền của phần fit mapping. Làm mượt với hệ số 30 kéo nhóm ít mẫu về mức nền. Với cách mã hóa được giữ, hàng train dùng thống kê từ các inner fold còn lại, còn outer validation và test dùng mapping học từ outer train.” |
| 6. EBM và V5 | “EBM đơn có AP cao hơn, vì sao lấy V4? Sao không refit V5?” | “Mốc của quyết định V4 là V2. Tổ hợp với EBM cải thiện ROC-AUC ở cả năm fold và holdout so với V2. V5 nhích trên holdout, nhưng khoảng tin cậy của mức tăng chứa 0 và đánh giá stack còn phụ thuộc các fold đã dùng ở tầng cơ sở. Nhóm giữ cấu trúc V4 để refit và nộp stack V5 riêng.” |
| 6. Full-data Refit | “Có phải V7 đã train lại tất cả? Sao không chấm holdout cũ?” | “V7 dùng lại bốn nhánh XGBoost từ V6 và prior ML/DL cũ, chỉ thay EBM bằng dự đoán từ năm fold refit. Holdout cũ đã tham gia các lượt fit, nên không còn là tập đánh giá độc lập cho tệp cuối.” |
| 6. Nhánh bị loại | “Vì sao bỏ xRFM và Leave-One-Out Encoding?” | “xRFM chạm giới hạn tài nguyên trước khi có dự đoán hợp lệ, nên em chưa kết luận chất lượng. Leave-One-Out có kết quả đo ở giao thức cũ, ROC-AUC holdout 0,780965 so với 0,946455 của cách mã hóa đang dùng trong cùng phép thử. Nhóm loại phương án vì mức giảm đó. Hai số thuộc phép thử encoding trước refit.” |
| 7. Kaggle | “V7 Public cao hơn, vậy tại sao Private thấp hơn?” | “Việc thay EBM có thể đổi thứ tự một số giao dịch. AUC trên hai phần test được tính trên các cặp giao dịch khác nhau, nên mức đổi có thể khác chiều. Chênh lệch rất nhỏ và nhãn test ẩn, nên em chỉ kết luận bản nào dẫn từng phần trong các lần nộp của nhóm.” |
| 8. Hạn chế | “Nếu triển khai ở ngân hàng hoặc làm lại một bước, em chọn gì?” | “Em ưu tiên thu thập mốc thời gian, ID khách hàng và xác minh đặc trưng có sẵn khi chấm điểm. Sau đó đánh giá trên thời kỳ hoặc khách hàng giữ riêng, kiểm tra hiệu chuẩn và chọn ngưỡng theo chi phí, khả năng xử lý cảnh báo.” |

Luyện câu hỏi sâu hơn bằng [ngân hàng 50 câu](09_DEFENSE_QUESTION_BANK.md), [bài O1–O7](06_PHASE2_OPTIMIZATION.md) và [ba phiên vấn đáp mô phỏng](10_MOCK_DEFENSE.md).

### Phát biểu dễ bị phản biện và cách nói có căn cứ

| Tránh nói | Nói khi bảo vệ |
| --- | --- |
| “AUC gần 0,95 nghĩa là bắt được 95% gian lận.” | “ROC-AUC đo khả năng xếp hạng cặp gian lận–hợp lệ, tính nửa điểm khi hòa. Recall còn tùy ngưỡng và tập đo.” |
| “Holdout độc lập với mọi quyết định và nhóm đã loại hết leakage.” | “Pipeline học thống kê theo phần train để kiểm soát rò rỉ trực tiếp. Holdout được xem qua các vòng chọn, còn V5 có thể phụ thuộc nhãn gián tiếp ở tầng meta.” |
| “CatBoost dùng trực tiếp xử lý categorical native trong Phase 1.” | “Các cột danh mục qua `OrdinalEncoder` trong nhánh cây được trình bày. Báo cáo và `make_tree_preprocessor` ghi ordinal, dù mô tả cũ ở tài liệu triển khai có chỗ ghi one-hot.” [Báo cáo](../../reports/main.tex) · [Transformer](../../src/models/ml.py) · [Tài liệu triển khai](../03_MODEL_IMPLEMENTATION.md) |
| “MLP tăng mạnh nhờ thiết kế lại mạng” hoặc “MLP tạo ra toàn bộ mức tăng của ensemble.” | “V1 và v2 của MLP giữ hai tầng ẩn, v2 đưa lại hai feature. Các so sánh đã lưu đo kết quả của run hoặc của cả tổ hợp.” |
| “Chữ số này gây gian lận” hoặc “một mình Digit Target Encoding tạo ra toàn bộ mức tăng V1.” | “Khóa chữ số có tín hiệu dự đoán trong dữ liệu cuộc thi. Mức tăng đo được là của cấu hình gồm cây nông, encoding và blend. Muốn tách đóng góp cần phép thử bỏ từng thành phần.” |
| “EBM blend thắng EBM đơn ở mọi chỉ số” hoặc “V5 chắc chắn tốt hơn V4.” | “V4 cải thiện so với V2. EBM đơn có AP holdout 0,513976, cao hơn 0,511701 của blend V4. V5 có chênh holdout dương nhỏ, khoảng bootstrap của chênh lệch chứa 0.” |
| “V6/V7 train mọi nhánh trên toàn bộ hàng trong mỗi fold. V7 đã thắng V6.” | “Full-data chỉ nguồn dữ liệu để chia fold cho các nhánh được refit. Prior ML/DL được dùng lại ở cả hai bản. V7 dẫn Public, V6 dẫn Private trong các tệp nhóm đã nộp.” |
| “Đã chứng minh hiệu quả ở ngân hàng” hoặc “đã tái lập toàn bộ quá trình huấn luyện.” | “Điểm đo khả năng xếp hạng trên dữ liệu cuộc thi. Kiểm tra SHA-256 xác nhận dựng lại đúng hai CSV từ dự đoán đã lưu.” [Kiểm chứng tái tạo](../07_REPRODUCIBILITY.md) |

### Nếu giảng viên ngắt lời giữa chừng

1. **Dừng và trả lời thẳng.** Nếu được hỏi “V6 có refit EBM chưa?”, có thể đáp “Dạ, EBM ở V6 chạm giới hạn RAM nên nhóm dùng lại dự đoán EBM V4. V7 mới hoàn tất năm fold EBM. Bốn nhánh XGBoost của V6 được giữ để ghép với EBM mới.” Nếu được yêu cầu chỉ bằng chứng, mở Hình 7 hoặc manifest ngay tại đây.
2. **Đọc đúng tập trước khi đọc số.** Nếu đang nói đến kết quả mà giảng viên hỏi lại số, nêu “Dạ, đây là ROC-AUC trên holdout trước refit” hoặc “Dạ, đây là Private trên test ẩn Kaggle”. Nếu chưa nhớ đủ chữ số, nói “Dạ, em nhớ khoảng 0,9475 trên Private. Cho em đối chiếu Bảng III để đọc chính xác ạ.”
3. **Nối lại tại quyết định tiếp theo.** Sau câu trả lời, có thể nói “Dạ, từ kết quả đó nhóm chuyển sang thử EBM để bổ sung cho XGBoost. Em xin nối tiếp từ quyết định này ạ.” Nếu câu hỏi đã bao quát phần sắp nói, chuyển ngay đến ý kế tiếp.
4. **Nếu buổi trình bày đã chuyển sang hỏi đáp, chuyển theo.** Nếu giảng viên cho chốt trong một câu, dùng “Dạ, kết quả chính của nhóm là cải thiện thứ hạng trên dữ liệu cuộc thi bằng mã hóa chữ số, EBM và refit từng phần. V6 dẫn Private, V7 dẫn Public trong các bản nhóm nộp ạ.”

### Nguồn đối chiếu

- Phạm vi, phân công và mạch dự án. [Bàn giao dự án](../../context.md) · [README](../../README.md) · [Báo cáo PDF](../../reports/main.pdf) · [Nguồn LaTeX](../../reports/main.tex)
- Giao thức và các quyết định nghiên cứu. [Tối ưu mô hình](../05_MODEL_OPTIMIZATION.md) · [Sổ kết quả 27 vòng](../../experiments/comparison/final_results.csv) · [Kết quả Kaggle](../06_KAGGLE_RESULTS.md)
- Các ghi chú về ranh giới suy luận và cách giải thích. [Phân tích phản biện](08_CRITICAL_ANALYSIS.md) · [Mục lục 33 bài giảng](lessons/00_INDEX.md)
