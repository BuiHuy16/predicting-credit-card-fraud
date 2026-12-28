# Kịch bản trình bày và bảo vệ · Predicting Credit Card Fraud

Mỗi thành viên có thể dùng nguyên văn tài liệu này để trình bày toàn bộ bài tập lớn. Dùng **phiên bản B** khi được chủ động trình bày, **A** nếu có 5 phút hoặc **C** nếu có khoảng 10 phút. Lời thoại nằm dưới các tiêu đề đánh số. Thời lượng là ước tính theo độ dài lời thoại và có tính đến việc đọc số, dừng để chỉ hình. Khi tập, bấm giờ từ câu mở đầu đến câu mời vấn đáp. Nếu chậm nhịp, chọn một ví dụ EDA và chỉ vào Bảng III khi nói chênh lệch điểm.

[Bản A · 5 phút](#ban-a) · [Bản B · 7–8 phút](#ban-b) · [Bản C · 10 phút](#ban-c) · [Ghi nhớ và vấn đáp](#van-dap)

<a id="ban-a"></a>

## Phiên bản A · 5 phút

### 1. Mở đầu và dữ liệu · 0:00–0:51

Em xin phép trình bày bài tập lớn về dự đoán gian lận giao dịch thẻ tín dụng. Nhóm em cho mỗi giao dịch một điểm để ưu tiên kiểm tra các ca có dấu hiệu gian lận. Nhóm em khảo sát dữ liệu, so sánh các mô hình trên cùng một giao thức, rồi thử cải thiện cách xếp hạng.

Dữ liệu Kaggle có gần 700 nghìn giao dịch có nhãn, mỗi giao dịch có 24 đặc trưng. Chỉ khoảng 1,67% là gian lận. Nếu đoán tất cả đều hợp lệ, accuracy vẫn hơn 98% mà bỏ sót toàn bộ gian lận. Khi khảo sát, nhóm em thấy tỷ lệ gian lận ở các giao dịch có quốc gia IP bất nhất là 16,5%. Nhóm dùng quan sát này để đặt giả thuyết và giữ lại các giao dịch bất thường vì chúng có thể chứa tín hiệu rủi ro.

### 2. Tiền xử lý và đánh giá · 0:51–1:38

Để so sánh trên cùng dữ liệu, nhóm em giữ riêng một holdout 20% bằng cách chia phân tầng. Các bước tiền xử lý chỉ học trên phần train tương ứng. Logistic Regression và MLP chuẩn hóa biến số và one-hot biến danh mục. Nhánh cây giữ thang đo số và mã hóa danh mục bằng số nguyên. Khi kiểm tra cải tiến bằng năm fold, mỗi hàng được chấm bởi mô hình chưa học trên hàng đó. Đó là dự đoán ngoài fold, hay OOF. Nhóm còn chia fold bên trong để đặc trưng dùng nhãn của một hàng được tính từ các hàng khác.

Nhóm em chọn ROC-AUC vì Kaggle chấm khả năng xếp giao dịch gian lận cao hơn giao dịch hợp lệ. Nhóm xem thêm Average Precision để đánh giá thứ hạng của lớp hiếm.

### 3. Phase 1, Machine Learning và Deep Learning · 1:38–2:18

Nhóm em lấy Logistic Regression làm mốc tuyến tính và Random Forest làm mốc cây, rồi thử XGBoost, LightGBM và CatBoost. Trên cùng holdout, XGBoost với đặc trưng mở rộng như số cờ rủi ro dẫn các mô hình đơn Phase 1, đạt ROC-AUC khoảng 0,9434.

Nhóm em cũng thử MLP để kiểm tra một cách học khác trên cùng dữ liệu. Mạng có hai tầng ẩn 128 và 64 nút, dùng ReLU và dropout, rồi trả một điểm thô để đưa qua sigmoid. Cấu hình giảm tốc độ học nhỉnh nhất trong năm lần chạy MLP, đạt khoảng 0,9403 trên holdout.

### 4. Ensemble Learning · 2:18–2:42

Tiếp theo, nhóm em đối chiếu ID rồi thử cộng xác suất hoặc cộng thứ hạng của ba mô hình boosting và MLP. Cách dùng thứ hạng giúp ghép các mô hình có thang điểm khác nhau. Tổ hợp thứ hạng đạt khoảng 0,9440 trên holdout, nhỉnh hơn XGBoost đứng riêng. Mức tăng còn nhỏ, nên nhóm chuyển sang tìm thêm tín hiệu trong đặc trưng.

### 5. Phase 2, từ mã hóa chữ số đến refit · 2:42–4:09

Ở V1, nhóm em thử Digit Target Encoding. Chẳng hạn, lấy hai số cuối của số tiền tính theo xu làm khóa rồi ước lượng tỷ lệ gian lận của các giao dịch cùng khóa từ phần dữ liệu dùng để học. Với nhóm ít mẫu, ước lượng được kéo về tỷ lệ chung. Tổ hợp cây nông dùng đặc trưng này nâng ROC-AUC holdout lên khoảng 0,9460.

V2 mở rộng các khóa số và ghép với ngữ cảnh. Từ những ca V2 xếp thấp, V3 thử ghép chữ số với phương thức xác thực. Mức tăng nhỏ, nên ở V4 nhóm em thử EBM, một mô hình cộng đóng góp của từng đặc trưng và một số cặp tương tác. Tổ hợp 80% thứ hạng V2 và 20% thứ hạng EBM cải thiện so với V2. V5 thử học cách ghép dự đoán bằng Logistic Regression, nhưng khoảng tin cậy của mức tăng chứa 0. Nhóm giữ cấu trúc V4 để huấn luyện lại.

Ở V6, nhóm em chia toàn bộ dữ liệu có nhãn thành năm fold để huấn luyện lại bốn nhánh XGBoost và lấy trung bình dự đoán test của từng nhánh. EBM chạm giới hạn RAM, nên V6 dùng dự đoán EBM cũ. V7 giảm bộ nhớ sử dụng, hoàn tất việc huấn luyện lại EBM và chỉ thay nguồn dự đoán đó. Cả hai dùng lại tổ hợp ML/DL cũ. Holdout cũ đã tham gia huấn luyện lại, nên nhóm so hai tệp cuối bằng điểm Kaggle.

### 6. Kết quả, giới hạn và mời vấn đáp · 4:09–5:00

Trong 12 lần nộp của nhóm em, V6 cao nhất trên Private với 0,94746, còn V7 cao nhất trên Public với 0,95024. Thay EBM có thể đổi thứ tự một số giao dịch. Hai phần test có các giao dịch khác nhau, nên chênh lệch nhỏ có thể đi ngược chiều. Nhãn test được giữ kín nên nhóm chưa xác định được nguyên nhân cụ thể.

Nhóm em đã cải thiện khả năng xếp hạng trên dữ liệu cuộc thi. Việc chọn mô hình nhiều lần trên cùng holdout có thể làm điểm nội bộ lạc quan. Nếu đánh giá để sử dụng thực tế, nhóm cần kiểm tra theo thời gian hoặc khách hàng, rồi chọn ngưỡng theo chi phí bỏ sót và cảnh báo sai. Em xin hết phần trình bày và xin phép trả lời câu hỏi của thầy cô ạ.

<a id="ban-b"></a>

## Phiên bản B · 7–8 phút · Bản ưu tiên

### 1. Giới thiệu đề tài và mục tiêu · 0:00–0:26

Em xin phép trình bày bài tập lớn về dự đoán gian lận giao dịch thẻ tín dụng trên Kaggle. Mục tiêu của nhóm em là cho mỗi giao dịch một điểm để ưu tiên những ca đáng kiểm tra. Trước hết, nhóm khảo sát dữ liệu và so sánh các mô hình trên cùng một giao thức. Sau đó, nhóm thử cải thiện kết quả và kiểm tra xem mức cải thiện đáng tin đến đâu.

### 2. Dữ liệu, EDA và độ khó · 0:26–1:13

Dữ liệu huấn luyện có gần 700 nghìn giao dịch và 24 đặc trưng, gồm số tiền, thông tin xác thực và các cờ rủi ro. Tập test có gần 300 nghìn giao dịch với nhãn ẩn. Điểm khó nhất là chỉ khoảng 1,67% giao dịch có nhãn gian lận. Nếu dự đoán mọi giao dịch đều hợp lệ thì accuracy đã hơn 98%, dù bỏ sót toàn bộ gian lận.

Khi khảo sát, nhóm em thấy tỷ lệ gian lận của nhóm Gift Cards khoảng 7,3% và của nhóm có quốc gia IP bất nhất khoảng 16,5%. Một giao dịch có thể thuộc cả hai nhóm, nên đây là các quan sát để đặt giả thuyết. Nhóm em giữ các giá trị bất thường vì giao dịch hiếm có thể chứa tín hiệu cần tìm. Câu hỏi tiếp theo là các tín hiệu đó giúp ích thế nào trên những giao dịch mà mô hình chưa học.

### 3. Tiền xử lý và phương pháp đánh giá · 1:13–2:14

Nhóm em cố định phép chia phân tầng 80/20 theo ID để mọi mô hình được so trên cùng một holdout. Phân tầng giúp giữ tỷ lệ gian lận gần như nhau ở cả hai phần. Với Logistic Regression và MLP, nhóm chuẩn hóa biến số và dùng one-hot, tức chuyển danh mục thành các cột chỉ báo. Nhánh cây giữ thang đo số và mã hóa danh mục bằng số nguyên. Các bước điền giá trị, chuẩn hóa và mã hóa chỉ học trên phần train rồi áp dụng lại khi dự đoán.

Khi kiểm tra chéo, mỗi giao dịch trong phần train nhận điểm từ mô hình chưa học trên giao dịch đó. Ghép các điểm này lại, nhóm em có dự đoán ngoài fold, hay OOF. Với target encoding, tức mã hóa bằng thống kê nhãn, nhóm dùng thêm fold bên trong để mã hóa một hàng train từ nhãn của các hàng khác. Tập xác thực nhận thống kê học từ phần train tương ứng.

Nhóm em dùng ROC-AUC vì Kaggle chấm khả năng xếp ca gian lận cao hơn giao dịch hợp lệ. Nhóm xem thêm Average Precision, hay AP, để tóm tắt tỷ lệ cảnh báo đúng khi thay đổi ngưỡng và phát hiện được nhiều ca gian lận hơn. Muốn đánh giá một quy tắc cảnh báo cụ thể, nhóm cần xét precision và recall tại ngưỡng đã chọn.

### 4. Phase 1, Machine Learning và Deep Learning · 2:14–3:25

Trong Phase 1, nhóm em lấy Logistic Regression làm mốc tuyến tính và Random Forest làm mốc kết hợp nhiều cây. Tiếp theo, nhóm thử ba mô hình boosting, lần lượt thêm cây để cải thiện dự đoán. Trên cùng holdout, các bản boosting cơ sở đạt ROC-AUC quanh 0,943, so với khoảng 0,939 của Logistic Regression và 0,925 của Random Forest. XGBoost dẫn về ROC-AUC trong ba bản boosting cơ sở, còn CatBoost dẫn về AP. Khi dùng đặc trưng mở rộng, XGBoost đạt khoảng 0,9434, cao nhất trong các mô hình đơn Phase 1.

Nhóm em cũng thử MLP để xem mạng nơ-ron khai thác dữ liệu bảng ra sao. Bản dùng đủ đặc trưng nhận vector 54 chiều, qua hai tầng ẩn 128 và 64 nút với ReLU và dropout. Mạng trả một logit, rồi dùng sigmoid khi suy luận. Bản v2 đưa lại hai biến rủi ro đã tạm bỏ, giữ hai tầng ẩn và tăng ROC-AUC từ khoảng 0,923 lên 0,940. Trong năm lần chạy MLP, bản giảm tốc độ học nhỉnh nhất, đạt khoảng 0,9403 tại epoch 11. XGBoost vẫn dẫn khi đứng riêng, nên nhóm em kiểm tra tiếp khả năng ghép các nguồn dự đoán.

### 5. Feature Engineering và Ensemble Learning · 3:25–4:18

Các đặc trưng mở rộng ở Phase 1 gồm tổng số cờ rủi ro, tỷ lệ số tiền trên số dư và tần suất nhóm. Khi ghép dự đoán, nhóm em kiểm tra ID và nhãn trên holdout. Với ba nhánh boosting và MLP, nhóm thử trung bình xác suất rồi thử xếp hạng điểm của từng mô hình trước khi cộng. Cách xếp hạng giúp ghép các nguồn có thang điểm khác nhau.

Tổ hợp xác suất đạt khoảng 0,9435 trên holdout, còn tổ hợp thứ hạng đạt 0,9440. MLP có trọng số 5% trong cả hai tổ hợp được chọn. Bản kiểm tra chéo năm fold theo thứ hạng thấp hơn mốc 0,9440 trên cùng holdout, nhưng cung cấp các dự đoán theo fold cho Phase 2. Vì mức tăng từ ghép mô hình còn nhỏ và một số mô hình cây có điểm train cao hơn nhiều so với holdout, nhóm em chuyển sang thử cây nông với đặc trưng mới.

### 6. Phase 2, từ giả thuyết chữ số đến Full-data Refit · 4:18–6:24

Câu hỏi đầu tiên là liệu chữ số trong số tiền, điểm rủi ro và tốc độ giao dịch có mang tín hiệu mà cây chưa khai thác hết. Ở V1, nhóm em thử Digit Target Encoding. Ví dụ, số tiền 123 đô la 45 xu cho khóa 45. Nhóm ước lượng tỷ lệ gian lận của các giao dịch cùng khóa từ phần dữ liệu dùng để học, rồi kéo tỷ lệ của nhóm ít mẫu về mức nền. Tổ hợp XGBoost cây nông và dự đoán ML/DL đã có nâng ROC-AUC holdout từ khoảng 0,9440 lên 0,9460.

Ở V2, nhóm em mở rộng sang các biến số khác và thử khóa ghép, chẳng hạn chữ số của điểm rủi ro đi cùng số lần nhập lại CVV. Hai nhánh mới kết hợp với V1 đưa holdout lên khoảng 0,9467. Vẫn còn những giao dịch gian lận bị xếp thấp, nên V3 xem lại dự đoán OOF rồi thử Precision Encoding, lấy chữ số chi tiết hơn và ghép một số khóa với phương thức xác thực. Cả năm fold cùng tăng, nhưng mức tăng holdout rất nhỏ. Nhóm vì vậy thử một mô hình có cách học khác để bổ sung cho XGBoost.

Đó là EBM, hay Explainable Boosting Machine. EBM cộng đóng góp của từng đặc trưng và một số cặp tương tác. Ở V4, nhóm em ghép 80% thứ hạng V2 với 20% thứ hạng EBM. Tổ hợp cải thiện so với V2 trên cả năm fold và holdout. EBM đứng riêng vẫn có AP holdout nhỉnh hơn tổ hợp. Sang V5, nhóm thử stacking, tức dùng Logistic Regression học cách ghép bốn nguồn dự đoán. Điểm holdout tăng nhẹ, nhưng khoảng tin cậy của mức tăng chứa 0. Nhóm nộp V5 như một phương án riêng và giữ cấu trúc V4 để huấn luyện lại.

Sau khi chốt cấu trúc, nhóm em muốn tận dụng thêm dữ liệu có nhãn. Với Full-data Refit, nhóm chia toàn bộ gần 700 nghìn giao dịch có nhãn thành năm fold. Mỗi mô hình dùng bốn fold để học, rồi nhóm lấy trung bình năm dự đoán test cho mỗi nhánh. V6 hoàn tất bốn nhánh XGBoost. Lượt huấn luyện lại EBM chạm giới hạn RAM, nên V6 dùng dự đoán EBM từ V4. V7 giảm dữ liệu giữ trong bộ nhớ và hoàn tất năm fold EBM. Nhóm chỉ thay nguồn dự đoán EBM, giữ bốn nhánh XGBoost của V6 và phần ML/DL cũ.

### 7. Kết quả nội bộ và Kaggle · 6:24–7:14

Từ V1 đến V5, nhóm em đọc điểm OOF và holdout ở hai cột riêng. Với V6 và V7, holdout cũ đã tham gia huấn luyện lại, nên hai tệp cuối được so trên test ẩn Kaggle. Tệp nộp có một điểm cho mỗi ID test theo đúng thứ tự mẫu. Kaggle chấm ROC-AUC từ các điểm xếp hạng đó.

Trong 12 lần nộp của nhóm em, V6 cao nhất trên Private với 0,94746, còn V7 cao nhất trên Public với 0,95024. So với V6, V7 tăng 0,00007 ở Public và giảm 0,00008 ở Private. Thay dự đoán EBM có thể đổi thứ tự một số giao dịch. Hai phần test gồm những giao dịch khác nhau nên chiều thay đổi có thể khác nhau. Mức chênh rất nhỏ và nhãn test được giữ kín, nên nhóm chưa xác định được nguyên nhân cụ thể hay ưu thế ổn định của một phiên bản.

### 8. Hạn chế, hướng phát triển và kết luận · 7:14–7:50

Nhóm em dùng lại OOF và holdout qua nhiều vòng lựa chọn, nên điểm nội bộ có thể lạc quan. Dữ liệu cũng thiếu mốc thời gian và mã khách hàng đủ tin cậy để kiểm tra tổng quát hóa. Nếu phát triển tiếp, nhóm em sẽ ưu tiên tập đánh giá giữ riêng, kiểm tra thời điểm đặc trưng có sẵn và chọn ngưỡng cảnh báo theo chi phí. Trong phạm vi cuộc thi, nhóm đã cải thiện khả năng xếp hạng qua đặc trưng chữ số, ghép dự đoán với EBM và huấn luyện lại từng phần. Em xin hết phần trình bày và xin phép trả lời câu hỏi của thầy cô ạ.

<a id="ban-c"></a>

## Phiên bản C · 10 phút

### 1. Giới thiệu đề tài và mục tiêu · 0:00–0:26

Em xin phép trình bày bài tập lớn về dự đoán gian lận giao dịch thẻ tín dụng trên bộ dữ liệu Kaggle Playground Series. Nhóm em muốn xếp các giao dịch có dấu hiệu gian lận lên trước để ưu tiên kiểm tra. Để đánh giá khả năng đó, nhóm em xem dữ liệu có tín hiệu gì, so sánh các mô hình trên cùng một giao thức, rồi kiểm tra các cải tiến trước và sau khi huấn luyện lại. Em xin bắt đầu từ dữ liệu.

### 2. Dữ liệu và phân tích khám phá · 0:26–1:18

Tập train có gần 700 nghìn giao dịch, trong đó khoảng 1,67% được gắn nhãn gian lận. Tập test có gần 300 nghìn giao dịch, nhãn do Kaggle giữ. Mỗi giao dịch có 24 đặc trưng, gồm 13 biến số, 5 biến danh mục và 6 cờ nhị phân. Nếu đoán tất cả đều hợp lệ, accuracy vẫn hơn 98%. Vì vậy, mục tiêu thực sự của phép đánh giá là xem các ca hiếm được xếp ở đâu.

Trong EDA, nhóm em thấy nhóm Gift Cards có khoảng 7,3% gian lận, nhóm không xác thực khoảng 6,44%, còn nhóm có quốc gia IP bất nhất khoảng 16,5%. Một số nhóm có thể chồng lấp. Những con số ấy giúp đặt giả thuyết về tương tác và rủi ro. Nhóm em giữ lại các giao dịch bị đánh dấu bất thường vì một giá trị hiếm có thể là tín hiệu. Muốn biết các tín hiệu đó giúp mô hình đến đâu, nhóm cần một cách so sánh chung.

### 3. Tiền xử lý, holdout và thước đo · 1:18–2:27

Nhóm em chia phân tầng 80/20, giữ cố định ID của holdout với seed 42. Phần train có khoảng 560 nghìn giao dịch và holdout khoảng 140 nghìn. ID dùng để đối chiếu các giao dịch. Các bước điền giá trị và biến đổi chỉ học từ phần train tương ứng. Logistic Regression và MLP chuẩn hóa biến số và one-hot biến danh mục. Nhánh cây giữ thang đo và dùng mã hóa số nguyên cho danh mục.

Nhóm em dùng năm fold trên phần train để xác nhận các cải tiến. Mỗi hàng được chấm bởi mô hình học từ các fold khác, rồi ghép thành dự đoán OOF. Năm fold bên trong giúp mã hóa mỗi hàng train từ nhãn của những hàng khác. Fold xác thực, holdout và test dùng ánh xạ học từ phần train ngoài. Các phép thử sàng lọc ba fold dùng để chọn hướng. Khi xác nhận, nhóm so các phương án trên cùng năm fold.

Nhóm em chọn ROC-AUC vì đó là thước đo Kaggle dùng để chấm thứ hạng. Có thể hiểu là mức độ mô hình xếp một ca gian lận ngẫu nhiên cao hơn một giao dịch hợp lệ ngẫu nhiên. AP bổ sung góc nhìn về precision khi tăng recall, hữu ích khi lớp dương hiếm. Hai chỉ số đều dựa trên dãy điểm. Khi đánh giá một quy tắc cảnh báo cụ thể, nhóm cần xét thêm các lỗi tại ngưỡng đã chọn.

### 4. Phase 1, Machine Learning và Deep Learning · 2:27–4:06

Nhóm em bắt đầu với Logistic Regression để có một mốc tuyến tính. Random Forest học nhiều cây rồi lấy trung bình dự đoán. Ba phương án boosting là XGBoost, LightGBM và CatBoost lần lượt thêm cây để cải thiện dự đoán hiện tại. Trên holdout, Logistic Regression đạt ROC-AUC khoảng 0,9392, còn Random Forest đạt 0,9246. Trong ba bản boosting cơ sở, XGBoost dẫn về ROC-AUC và CatBoost dẫn về AP. Khi có thêm đặc trưng, XGBoost đạt khoảng 0,9434 và LightGBM đạt khoảng 0,9431 trên holdout. LightGBM mở rộng có điểm train cao hơn holdout khoảng 0,0433. Chênh lệch đó là một lý do để nhóm em thử giới hạn độ sâu cây ở Phase 2.

Để so với một cách học khác, nhóm em thử MLP. Bản dùng đủ đặc trưng nhận 54 giá trị, qua hai tầng ẩn 128 và 64 nút có ReLU và dropout. Hàm mất mát nhị phân nhận logit, Adam cập nhật trọng số. Khi suy luận, sigmoid đưa điểm về khoảng 0 đến 1. Bản v2 đưa lại hai biến rủi ro đã tạm bỏ, giữ hai tầng ẩn và đưa ROC-AUC holdout từ khoảng 0,923 lên 0,940. Nhóm chưa tách hiệu ứng của từng biến. Cấu hình tốc độ học 0,0005 đạt khoảng 0,9403 ở epoch 11, nhỉnh nhất trong năm lần chạy. Tăng trọng số lớp gian lận giúp recall tăng ở ngưỡng 0,5 nhưng kéo theo hơn 17 nghìn cảnh báo sai. Nhóm em chọn bản giảm tốc độ học theo mục tiêu xếp hạng và đem so trong tổ hợp với các mô hình cây.

### 5. Feature Engineering và Ensemble Learning · 4:06–5:18

Trong pipeline ML, nhóm em tạo đặc trưng như số cờ rủi ro bật, tỷ lệ số tiền trên số dư và trung bình nhãn theo danh mục có làm mượt. Chẳng hạn, số cờ bật gộp nhiều dấu hiệu rủi ro thành một biến đếm, đồng thời các cờ gốc vẫn có mặt trong dữ liệu. Khi ghép dự đoán, nhóm kiểm tra cùng ID, cùng nhãn trên holdout và đúng thứ tự ID mẫu khi xuất test.

Nhóm em tìm trọng số trên holdout cho bốn nguồn là XGBoost, CatBoost, LightGBM và MLP. Tổ hợp xác suất được chọn đạt khoảng 0,9435. Sau khi mở rộng đặc trưng, tổ hợp thứ hạng đạt 0,9440, với trọng số theo thứ tự là 30%, 30%, 35% và 5%. Xếp hạng từng nguồn trước khi cộng giúp giảm ảnh hưởng của khác biệt thang điểm. Kết quả đo được là của cả tổ hợp, gồm cách tạo đặc trưng, các mô hình được chọn và cách ghép điểm.

Nhóm em cũng so trung bình xác suất, trung bình thứ hạng và stacking qua năm fold. Trung bình thứ hạng dẫn các phương án kiểm tra chéo trên holdout với khoảng 0,9439, vẫn dưới mốc 0,9440. Bước này tạo dự đoán OOF và test của bốn nhánh để dùng lại khi nghiên cứu các đặc trưng mới.

### 6. Phase 2, những quyết định từ V1 đến V7 · 5:18–8:15

Nhóm em quan sát thấy các đuôi số tiền có tỷ lệ gian lận khác nhau. Thêm phần xu trực tiếp vào cây chưa cho cải thiện ổn định. Vì vậy ở V1, nhóm thử Digit Target Encoding. Với số tiền 123 đô la 45 xu, nhóm lấy khóa 45 rồi học tỷ lệ gian lận của các hàng cùng khóa trong fold. Với khóa ít mẫu, ước lượng được kéo về tỷ lệ nền. Nhóm ghép hai nhánh XGBoost nông dùng chữ số với dự đoán ML/DL đã có. ROC-AUC holdout lên khoảng 0,9460, nên nhóm tiếp tục theo hướng này.

V2 mở rộng các biến số và thêm khóa ghép, ví dụ tiền tố điểm rủi ro đi cùng số lần nhập lại CVV. Nhóm ghép xác suất của hai nhánh mới, mỗi nhánh 40%, và 20% từ V1. Holdout tăng lên khoảng 0,9467. Từ các ca V2 xếp thấp trong OOF, nhóm phát triển Precision Encoding ở V3, thêm vị trí chữ số và ghép khóa với phương thức xác thực. Nhánh mới chiếm 20% trong tổ hợp thứ hạng với V2. Cả năm fold tăng, nhưng holdout chỉ nhích khoảng 0,00006. Từ đó nhóm tìm cách học khác để bổ sung cho XGBoost.

V4 thử EBM, Logistic Regression và MLP với các đặc trưng chữ số chi tiết. EBM, hay Explainable Boosting Machine, cộng đóng góp của từng biến và một số cặp tương tác vào logit. Đây là ứng viên mới có ROC-AUC tốt nhất. Nhóm giữ 80% thứ hạng V2 và 20% thứ hạng EBM vì cải thiện so với V2 ở cả năm fold và holdout. EBM đơn lẻ vẫn có AP holdout cao hơn tổ hợp.

Ở V5, Logistic Regression tầng hai học cách kết hợp V2 với ba luồng EBM, Logistic Regression và MLP đã thử ở V4. Nhóm em xuất một bản nộp từ dự đoán stacking đã lưu. Điểm holdout nhỉnh hơn, nhưng khi lấy mẫu lại cùng các giao dịch cho cả hai phương án, khoảng tin cậy của chênh lệch chứa 0. Các dự đoán cơ sở dùng chung các fold cố định, nên phép thử chưa đánh giá độc lập toàn bộ quy trình lựa chọn. Tổ hợp có nhánh LightGBM dùng hàm tuyến tính ở lá cũng thấp hơn V4 trên holdout khi xác nhận. Nhóm giữ cấu trúc V4 để huấn luyện lại.

Nhóm em muốn tận dụng thêm nhãn sau khi đã chốt cấu trúc. Ở V6, nhóm chia toàn bộ 699.960 hàng có nhãn thành năm fold và huấn luyện bốn nhánh XGBoost, mỗi nhánh có năm mô hình. Mỗi mô hình học trên bốn fold, tương đương 559.968 hàng. Nhóm lấy trung bình năm dự đoán test mỗi nhánh. EBM ở V6 chạm ngưỡng bộ nhớ, nên nhóm giữ dự đoán EBM V4. Sang V7, nhóm thử mã hóa bỏ riêng từng hàng và sàng lọc các cấu hình EBM khác, rồi giữ cấu hình V4. Nhóm giảm số bảng giữ trong RAM và chạy EBM với một worker để hoàn tất năm fold. Công thức cuối vẫn là 80% thứ hạng của khối XGBoost và dự đoán ML/DL cũ, cộng 20% thứ hạng EBM. Giữa V6 và V7, phần thay đổi là dự đoán EBM.

### 7. Kết quả và cách đọc hai bảng điểm · 8:15–9:09

Trên holdout, ROC-AUC đi từ khoảng 0,9440 ở tổ hợp thứ hạng Phase 1 lên 0,9469 ở V4 và 0,9470 ở stack V5. Cột OOF đánh giá trên các giao dịch khác. Holdout cũ đã tham gia refit, nên nhóm em so hai tệp cuối trên test Kaggle. Hai tệp CSV cũng được dựng lại từ dự đoán đã lưu, với thứ tự ID và mã kiểm tra tệp khớp bản gốc.

Trong 12 lần nộp của nhóm em, V6 cao nhất trên Private với 0,94746, còn V7 cao nhất trên Public với 0,95024. Khi thay EBM, một số ca gian lận có thể đổi vị trí so với ca hợp lệ. Hai phần test gồm những giao dịch khác nhau, nên thay đổi ấy có thể làm điểm tăng ở một phần và giảm ở phần kia. Chênh lệch rất nhỏ và nhãn test được giữ kín, nên nhóm em chỉ kết luận bản nào dẫn ở từng phần test.

### 8. Hạn chế và chuyển sang vấn đáp · 9:09–10:00

Giới hạn đầu tiên là nhóm em đã dùng lại OOF và holdout để lựa chọn nhiều lần. Nếu làm tiếp, nhóm sẽ dành một tập đánh giá cuối tách khỏi quá trình chọn mô hình và thử bỏ từng nhóm đặc trưng để đo đóng góp của chúng. Giới hạn thứ hai là thiếu mốc thời gian hay mã khách hàng đủ tin cậy để đánh giá theo thời gian hoặc theo nhóm. Khi có dữ liệu phù hợp, nhóm em cần kiểm tra thời điểm đặc trưng có sẵn, đánh giá hiệu chuẩn và chọn ngưỡng theo chi phí cảnh báo sai và bỏ sót.

Qua hai phase, nhóm em cải thiện khả năng xếp hạng trên dữ liệu cuộc thi bằng mã hóa chữ số theo fold, ghép dự đoán với EBM và huấn luyện lại từng phần. Phạm vi kết luận là khả năng xếp hạng trên dữ liệu đã đánh giá. Hiệu quả cảnh báo trong thực tế cần một phép kiểm riêng. Em xin hết phần trình bày và xin phép trả lời câu hỏi của thầy cô ạ.

<a id="van-dap"></a>

## Ghi nhớ và chuyển sang vấn đáp

### Dàn ý để nói khi không nhìn văn bản

1. **Mục tiêu.** Nhóm em học từ nhãn gian lận và cho mỗi giao dịch một điểm để xếp thứ tự ưu tiên kiểm tra.
2. **Dữ liệu.** 1,67% gian lận → accuracy gây hiểu nhầm → dùng tỷ lệ theo nhóm để đặt giả thuyết → giữ outlier có thể mang tín hiệu.
3. **Tiền xử lý và đánh giá.** 80/20 phân tầng, seed 42 → chỉ học phép biến đổi từ train → outer fold tạo OOF, inner fold tạo target encoding → ROC-AUC chính, AP bổ sung.
4. **Phase 1.** Logistic Regression và Random Forest làm mốc → boosting cho ROC-AUC tốt hơn trên holdout này → XGBoost mở rộng dẫn các mô hình đơn → MLP `54 → 128 → 64 → 1 logit` là ứng viên học quan hệ phi tuyến theo cách khác.
5. **Feature Engineering và Ensemble Learning.** Tạo đặc trưng giao dịch → đúng ID trước khi ghép → so trung bình xác suất và thứ hạng → dùng lại dự đoán theo fold cho Phase 2.
6. **Phase 2.** Cây nông và chữ số (V1) → thêm khóa và ngữ cảnh (V2) → xem ca bị xếp thấp (V3) → thêm EBM (V4) → stack tăng ít, chưa chắc chắn (V5) → refit XGBoost (V6) → refit thêm EBM (V7).
7. **Điểm cuối.** Holdout cũ đã tham gia refit → so hai tệp cuối trên test ẩn → V6 dẫn Private, V7 dẫn Public trong 12 lần nộp của nhóm, chênh lệch nhỏ.
8. **Phản biện.** Dùng lại holdout có thể làm điểm nội bộ lạc quan → cần tập đánh giá giữ riêng, kiểm tra theo thời gian hoặc khách hàng, đặc trưng sẵn có lúc dự đoán, hiệu chuẩn và ngưỡng theo chi phí.

### Các số liệu quan trọng

- **24 đặc trưng**, gồm 13 số, 5 danh mục, 6 nhị phân. Train gốc **699.960** hàng, **11.689** gian lận (**1,67%**). Phần train dùng trước refit **559.968** hàng, **9.351** gian lận. Holdout **139.992** hàng, **2.338** gian lận. Test **299.984** hàng. Khi refit năm fold trên toàn bộ train có nhãn, mỗi mô hình fold học **559.968** hàng. Đây là cùng số hàng với phần train cũ, nhưng thành phần giao dịch khác theo fold. [Dữ liệu](../01_DATA_ANALYSIS.md) · [Giao thức](../02_VALIDATION_PROTOCOL.md)
- **Mốc ML** là XGBoost mở rộng với ROC-AUC holdout **0,943388**. Ở ngưỡng **0,50**, mô hình này tìm được **712/2.338** ca gian lận trên holdout, recall khoảng **30,45%**. LightGBM mở rộng có khoảng cách ROC-AUC train–holdout **0,043329**. [Đánh giá mô hình cơ sở](../04_MODEL_EVALUATION.md)
- **MLP tốt nhất** có **54 → 128 → 64 → 1** logit, dropout **0,20**, tốc độ học **0,0005**, checkpoint **epoch 11**. Năm run ở holdout, theo thứ tự v1, v2 cơ sở, v2 tăng dropout, v2 giảm tốc độ học, v2 tăng trọng số dương, đạt ROC-AUC lần lượt **0,922535**, **0,940256**, **0,940269**, **0,940281**, **0,939942**. Run được chọn có AP **0,479217**. Với `pos_weight`, tại ngưỡng 0,50 có recall **85,50%**, precision **10,43%**, **17.173** cảnh báo sai. [Các run DL và số liệu theo ngưỡng](../../experiments/evaluation/model_analysis/dl_validation_threshold_metrics.csv) · [Cấu hình được chọn](../../configs/dl_v2_lr0005.yaml)
- **Trọng số ensemble** theo thứ tự XGBoost, CatBoost, LightGBM, MLP là **40/30/25/5** cho tổ hợp xác suất và **30/30/35/5** cho Optimized Rank. CV Rank đạt **0,943855** holdout, thấp hơn **0,944010** của Optimized Rank. Phase 2 dùng lại dự đoán bốn nhánh từ CV để tạo tổ hợp ML/DL theo xác suất. [So sánh ensemble](../04_MODEL_EVALUATION.md) · [Manifest Optimized Rank](../../experiments/comparison/optimized_submission_manifest.json) · [Manifest CV](../../experiments/comparison/final_cv_ensemble_seed42/manifest.json)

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

Để theo mạch trình bày, mở **trang 2–3** cho dữ liệu và giao thức, **trang 5** cho so sánh mô hình, **trang 10** cho refit và kết quả. Số trang tính từ trang đầu của tệp PDF hiện tại.

| Khi trình bày | Hình hoặc bảng để chỉ | Mở nếu được hỏi cách triển khai |
| --- | --- | --- |
| Dữ liệu, EDA | **Hình 1–2**, tỷ lệ theo nhóm và mất cân bằng. [PDF trang 2](../../reports/main.pdf#page=2) | Output đã lưu của các mục 3, 6 và 7. [Notebook EDA](../../notebooks/01_eda.ipynb) |
| Split, OOF và leakage | **Hình 3**, chỉ ba đường đi của holdout, outer fold và inner fold. [PDF trang 3](../../reports/main.pdf#page=3) | `load_split`, `make_preprocessor`, `make_tree_preprocessor`. [Chia tập](../../src/data/splitting.py) · [Tiền xử lý MLP](../../src/data/preprocessing.py) · [Nhánh cây](../../src/models/ml.py) |
| Mô hình cơ sở và Deep Learning | **Bảng I**, **Hình 4–5** cho điểm, chênh lệch train–holdout và shape MLP. **Hình 6** cho đường học và checkpoint. [PDF trang 5](../../reports/main.pdf#page=5) · [PDF trang 6](../../reports/main.pdf#page=6) | `FraudMLP`, vòng lặp epoch và suy luận. [Kiến trúc](../../src/models/mlp.py) · [Trainer](../../src/training/train_dl.py) · [Predict DL](../../src/prediction/predict_dl.py) |
| Feature Engineering và Ensemble Learning | Mục III.F cho trung bình xác suất và thứ hạng. [PDF trang 5–6](../../reports/main.pdf#page=5) | `MLFeatureEngineer`, `load_and_validate_test_predictions`, `export_and_verify_submission`. [Đặc trưng ML](../../src/models/ml_features.py) · [Ghép dự đoán và xuất CSV](../../src/prediction/ensemble.py) |
| Digit Target Encoding, EBM, stacking | Mục IV.A–E. Dùng một khóa số minh họa và một dòng về 80/20. [PDF trang 6–9](../../reports/main.pdf#page=6) | `digit_keys`, `digit_target_features`, `precision_keys`, `_fit_candidate`. [V1](../../src/training/optimal_v1.py) · [V3](../../src/training/optimal_v3.py) · [V4](../../src/training/optimal_v4.py) · [Meta-model V5](../../src/training/optimal_v5_meta.py) |
| Full-data Refit và kết quả | **Hình 7**, chỉ nhánh EBM thay đổi. **Bảng II–III**, chỉ rõ ô nội bộ trống và hai điểm cao nhất. **Hình 8** nếu cần nhìn cả 12 lần nộp. [PDF trang 10](../../reports/main.pdf#page=10) · [PDF trang 11](../../reports/main.pdf#page=11) | Tìm `fit_one`, `fit_fold` và `rebuild` nếu được hỏi về ranh giới fit, bộ nhớ hoặc dựng lại tệp. [V6](../../src/training/optimal_v6.py) · [V7](../../src/training/optimal_v7.py) · [Dựng lại CSV](../../scripts/rebuild_final_submissions.py) · [Manifest V6](../../experiments/deep_optimization/optimal_v6/final_manifest.json) · [Manifest V7](../../experiments/deep_optimization/optimal_v7/final_manifest.json) |

### Các câu giảng viên có thể hỏi ngay sau từng phần

| Sau phần | Câu hỏi | Trả lời gọn trước khi giải thích thêm |
| --- | --- | --- |
| 1. Mục tiêu | “Nhóm đang làm phân loại hay xếp hạng? Đầu ra dùng để làm gì?” | “Nhóm em dùng nhãn nhị phân để học, rồi xuất một điểm cho mỗi giao dịch để xếp thứ tự ưu tiên. Kaggle tính ROC-AUC trên các điểm này.” |
| 2. Dữ liệu | “Vì sao giữ outlier? Tỷ lệ 16,5% nói lên điều gì?” | “Một số giao dịch hiếm có thể chính là tín hiệu cần giữ. 16,5% là tỷ lệ quan sát trong nhóm có quốc gia IP bất nhất. Các nhóm có thể chồng lấp, nên nhóm em dùng con số này để đặt giả thuyết.” |
| 3. Tiền xử lý | “Vì sao nhánh tuyến tính và MLP dùng one-hot, còn nhánh cây dùng ordinal?” | “One-hot tạo các cột chỉ báo và tránh áp thứ tự số lên danh mục cho mô hình tuyến tính và mạng. Ở nhánh cây, nhóm em mã hóa các danh mục thành số nguyên để đưa qua pipeline chung. Các ánh xạ chỉ học từ phần train tương ứng.” |
| 3. Đánh giá | “OOF khác holdout thế nào? Tại sao cần hai tầng fold?” | “Nhóm em giữ riêng holdout 20% để so sánh trước refit. OOF sinh trên phần train 80% bằng cách để mỗi outer fold lần lượt làm tập xác thực. Inner fold nằm trong outer train và tạo encoding cho các hàng train từ nhãn của những hàng khác.” |
| 3. Thước đo | “AUC cao nhưng recall thấp có hợp lý không?” | “Có ạ. XGBoost mở rộng đạt ROC-AUC 0,943388 trên holdout. Tại ngưỡng 0,50 mô hình phát hiện 712 trong 2.338 ca gian lận, recall khoảng 30,45%. ROC-AUC đo thứ hạng qua nhiều ngưỡng, còn recall này chỉ đo ở một ngưỡng.” |
| 4. Machine Learning | “Vì sao chọn XGBoost mở rộng làm mốc mô hình đơn? CatBoost có điểm mạnh nào?” | “XGBoost mở rộng có ROC-AUC holdout cao nhất trong các mô hình đơn Phase 1, đạt 0,943388. Trong ba mô hình boosting cơ sở, CatBoost có AP cao nhất. Nhóm em chọn mốc theo ROC-AUC vì đó là thước đo chính.” |
| 4. Deep Learning | “Vì sao chọn bản giảm learning rate thay vì tăng `pos_weight`?” | “Nhóm em chọn bản 0,0005 vì có ROC-AUC và AP holdout cao nhất trong năm run MLP, với chênh lệch rất nhỏ so với các run gần nhất. Tăng `pos_weight` bắt được nhiều ca hơn ở ngưỡng 0,50, kèm nhiều cảnh báo sai và ROC-AUC thấp hơn.” |
| 5. Ensemble Learning | “Vì sao thử ghép theo thứ hạng? Điểm đó diễn giải được thế nào?” | “Các mô hình cho điểm trên các thang khác nhau. Nhóm em đổi điểm của mỗi mô hình thành thứ hạng rồi mới cộng có trọng số. Điểm cuối biểu diễn vị trí tương đối. Muốn diễn giải điểm dưới dạng xác suất, nhóm cần kiểm tra hiệu chuẩn riêng.” |
| 6. Digit Target Encoding | “Khóa mới xử lý thế nào? Có thể dùng nhãn của hàng đó không?” | “Khóa chưa gặp nhận tỷ lệ nền của phần fit mapping. Làm mượt với hệ số 30 kéo nhóm ít mẫu về mức nền. Với cách mã hóa được giữ, hàng train dùng thống kê từ các inner fold còn lại, còn outer validation và test dùng mapping học từ outer train.” |
| 6. EBM và V5 | “EBM đơn có AP cao hơn, vì sao lấy V4? Sao không refit V5?” | “Tổ hợp với EBM cải thiện ROC-AUC ở cả năm fold và holdout so với V2. V5 nhích trên holdout, nhưng khoảng tin cậy của mức tăng chứa 0 và đánh giá stack còn phụ thuộc các fold đã dùng ở tầng cơ sở. Nhóm em giữ cấu trúc V4 để refit và nộp stack V5 riêng.” |
| 6. Full-data Refit | “Có phải V7 đã train lại tất cả? Sao không chấm holdout cũ?” | “V7 dùng lại bốn nhánh XGBoost từ V6 và prior ML/DL cũ, chỉ thay EBM bằng dự đoán từ năm fold refit. Holdout cũ đã tham gia các lượt fit, nên không còn là tập đánh giá độc lập cho tệp cuối.” |
| 6. Nhánh bị loại | “Vì sao bỏ xRFM và Leave-One-Out Encoding?” | “xRFM chạm giới hạn tài nguyên trước khi có dự đoán hợp lệ, nên nhóm em chưa kết luận về chất lượng. Với Leave-One-Out, ROC-AUC holdout là 0,780965 so với 0,946455 của phương án đang dùng trong cùng phép thử trước refit. Nhóm loại phương án vì mức giảm đó.” |
| 7. Kaggle | “V7 Public cao hơn, vậy tại sao Private thấp hơn?” | “Việc thay EBM có thể đổi thứ tự một số giao dịch. AUC trên hai phần test được tính trên các cặp giao dịch khác nhau, nên mức đổi có thể khác chiều. Chênh lệch rất nhỏ và nhãn test ẩn, nên nhóm em chỉ kết luận bản nào dẫn từng phần trong các lần nộp.” |
| 8. Hạn chế | “Cần đánh giá thêm gì trước khi đưa vào vận hành?” | “Nhóm em cần mốc thời gian, ID khách hàng và thông tin về thời điểm đặc trưng có sẵn khi chấm điểm. Sau đó có thể đánh giá trên thời kỳ hoặc khách hàng giữ riêng, kiểm tra hiệu chuẩn và chọn ngưỡng theo chi phí cùng khả năng xử lý cảnh báo.” |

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

1. **Dừng và trả lời thẳng.** Nếu được hỏi “V6 có refit EBM chưa?”, có thể đáp “Dạ, EBM ở V6 chạm giới hạn RAM nên nhóm em dùng lại dự đoán EBM V4. V7 mới hoàn tất năm fold EBM. Bốn nhánh XGBoost của V6 được giữ để ghép với EBM mới.” Nếu cần minh chứng, mở Hình 7 hoặc manifest.
2. **Đọc đúng tập trước khi đọc số.** Có thể nói “Dạ, đây là ROC-AUC trên holdout trước refit” hoặc “Dạ, đây là Private trên test ẩn Kaggle”. Nếu chưa nhớ đủ chữ số, nói “Dạ, Private của V6 khoảng 0,9475. Em xin đối chiếu Bảng III để đọc chính xác ạ.”
3. **Nối lại tại quyết định tiếp theo.** Sau câu trả lời, có thể nói “Dạ, từ kết quả đó nhóm em chuyển sang thử EBM để bổ sung cho XGBoost. Em xin trình bày tiếp quyết định này ạ.” Nếu câu hỏi đã bao quát phần sắp nói, chuyển ngay đến ý kế tiếp.
4. **Nếu buổi trình bày đã chuyển sang hỏi đáp, chuyển theo.** Nếu được yêu cầu chốt ngắn, nói “Dạ, nhóm em cải thiện thứ hạng trên dữ liệu cuộc thi bằng mã hóa chữ số, EBM và refit từng phần. Trong các bản nhóm nộp, V6 dẫn Private và V7 dẫn Public ạ.”

### Nguồn đối chiếu

- Phạm vi, phương pháp và kết quả của dự án. [Bàn giao dự án](../../context.md) · [README](../../README.md) · [Báo cáo PDF](../../reports/main.pdf) · [Nguồn LaTeX](../../reports/main.tex)
- Giao thức và các quyết định nghiên cứu. [Tối ưu mô hình](../05_MODEL_OPTIMIZATION.md) · [Sổ kết quả 27 vòng](../../experiments/comparison/final_results.csv) · [Kết quả Kaggle](../06_KAGGLE_RESULTS.md)
- Các ghi chú về ranh giới suy luận và cách giải thích. [Phân tích phản biện](08_CRITICAL_ANALYSIS.md) · [Mục lục 33 bài giảng](lessons/00_INDEX.md)
