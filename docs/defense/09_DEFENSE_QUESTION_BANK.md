# Ngân hàng vấn đáp · 50 câu theo 5 mức

[Mục lục](00_STUDY_ROADMAP.md). Che câu mẫu khi tập. Trả lời trước, mở nguồn sau, cuối cùng nói lại bằng lời của mình. P1 là ưu tiên, P2 dùng để luyện sâu. Câu mẫu là một cách nói trực tiếp có căn cứ.

## Level 1 · Nền tảng

### Q1.01 · Mô hình đang dự đoán gì?

**Mức 1 · P1.** Giảng viên kiểm tra định nghĩa x, y và score. **Ý bắt buộc.** 24 feature, nhãn nhị phân, một score mỗi id.

**Câu trả lời mẫu.** Nhóm dùng đặc trưng giao dịch để xếp giao dịch có nguy cơ gian lận. Train có nhãn 0/1, test xuất một score cho mỗi ID để Kaggle chấm ROC-AUC.

**Hỏi tiếp.** Score rank 0.8 nghĩa là gì? **Bẫy.** Đọc score rank như xác suất 80%. [Bài D1 và nguồn chi tiết](02_DATA_AND_EVALUATION.md) · [Nguồn dự án](../02_VALIDATION_PROTOCOL.md)

### Q1.02 · Vì sao accuracy gây hiểu nhầm?

**Mức 1 · P1.** Giảng viên kiểm tra mất cân bằng. **Ý bắt buộc.** tỷ lệ fraud và recall.

**Câu trả lời mẫu.** Fraud khoảng 1,67%. Luôn đoán hợp lệ vẫn được accuracy khoảng 98,33% nhưng không phát hiện fraud nào. ROC-AUC đo xếp hạng, AP bổ sung góc nhìn lớp dương.

**Hỏi tiếp.** Khi nào precision thấp dù FPR nhỏ? **Bẫy.** Nói accuracy luôn vô ích. [Bài D4 và nguồn chi tiết](02_DATA_AND_EVALUATION.md) · [Nguồn dự án](../02_VALIDATION_PROTOCOL.md)

### Q1.03 · Parameter và hyperparameter khác nhau thế nào?

**Mức 1 · P1.** Giảng viên kiểm tra cái được fit và cái điều khiển fit. **Ý bắt buộc.** w, b so với LR, depth, dropout.

**Câu trả lời mẫu.** Trọng số và bias được học bằng tối ưu loss. Learning rate, độ sâu và dropout do quy trình thực nghiệm đặt trước hoặc chọn qua validation.

**Hỏi tiếp.** Số boosting rounds sau early stopping thuộc quy trình chọn thế nào? **Bẫy.** Gọi hệ số đã fit là cấu hình YAML. [Bài F3 và nguồn chi tiết](01_FOUNDATIONS.md) · [Nguồn dự án](../../src/models/mlp.py)

### Q1.04 · Từ vector 54 chiều thành logit thế nào?

**Mức 1 · P1.** Giảng viên kiểm tra shape và phép biến đổi. **Ý bắt buộc.** 54→128→64→1, Linear + ReLU + Dropout.

**Câu trả lời mẫu.** Hai tầng ẩn lần lượt tạo vector 128 và 64 chiều. Mỗi tầng có Linear, ReLU, Dropout khi train. Linear cuối trả một logit mỗi hàng.

**Hỏi tiếp.** Batch 4096 có shape gì tại đầu ra? **Bẫy.** Gắn softmax cho logit đơn. [Bài L1 và nguồn chi tiết](04_DEEP_LEARNING.md) · [Nguồn dự án](../../src/training/train_dl.py)

### Q1.05 · Gradient có vai trò gì?

**Mức 1 · P1.** Giảng viên kiểm tra đạo hàm và hướng cập nhật. **Ý bắt buộc.** gradient cục bộ, θ−ηg.

**Câu trả lời mẫu.** Gradient chỉ hướng loss tăng nhanh tại điểm hiện tại. Gradient descent bước theo hướng ngược lại; Adam điều chỉnh bước theo moment của gradient.

**Hỏi tiếp.** η quá lớn có thể gây hiện tượng gì? **Bẫy.** Nói gradient tự quyết định learning rate. [Bài F1 và nguồn chi tiết](01_FOUNDATIONS.md) · [Nguồn dự án](../../src/models/mlp.py)

### Q1.06 · TP, FP và FN là gì trong dự án?

**Mức 1 · P1.** Giảng viên kiểm tra đọc confusion matrix. **Ý bắt buộc.** nhãn fraud dương, chỉ rõ ngưỡng.

**Câu trả lời mẫu.** TP là fraud được báo, FP là giao dịch hợp lệ bị báo và FN là fraud bị bỏ sót. Kết quả tại 0.50 cần ghi riêng với metric xếp hạng.

**Hỏi tiếp.** Recall của XGB mở rộng tính từ những ô nào? **Bẫy.** Đảo FP và FN. [Bài D4 và nguồn chi tiết](02_DATA_AND_EVALUATION.md) · [Nguồn dự án](../02_VALIDATION_PROTOCOL.md)

### Q1.07 · Một đường ROC và AP trả lời gì?

**Mức 1 · P1.** Giảng viên kiểm tra nhận diện metric. **Ý bắt buộc.** TPR/FPR, precision theo recall, lớp hiếm.

**Câu trả lời mẫu.** ROC theo TPR và FPR khi quét ngưỡng. AUC diễn giải theo cặp xếp đúng. AP lấy precision có trọng số theo mức recall tăng, hữu ích khi số fraud ít.

**Hỏi tiếp.** Nếu giữ thứ tự và đổi score đơn điệu, AP có đổi? **Bẫy.** Tính AP bằng cách lấy hình thang trong repo. [Bài D4 và nguồn chi tiết](02_DATA_AND_EVALUATION.md) · [Nguồn dự án](../02_VALIDATION_PROTOCOL.md)

### Q1.08 · Outlier có cần xóa không?

**Mức 1 · P2.** Giảng viên kiểm tra vai trò EDA. **Ý bắt buộc.** IQR là dấu hiệu, fraud hiếm.

**Câu trả lời mẫu.** EDA dùng IQR để nhận diện giá trị cực đoan. Giao dịch gian lận có thể nằm ở đuôi phân phối, nên nhóm giữ outlier thay vì xóa tự động.

**Hỏi tiếp.** Phân biệt một giá trị cực đoan hợp lệ với giá trị lỗi thế nào? **Bẫy.** Nói mọi outlier đều là fraud. [Bài D1 và nguồn chi tiết](02_DATA_AND_EVALUATION.md) · [Nguồn dự án](../02_VALIDATION_PROTOCOL.md)

### Q1.09 · Feature, label và ID khác nhau ra sao?

**Mức 1 · P1.** Giảng viên kiểm tra hợp đồng dữ liệu. **Ý bắt buộc.** x, is_fraud, khoá ghép id.

**Câu trả lời mẫu.** Feature đưa vào mô hình, is_fraud dùng làm mục tiêu khi có nhãn, id phục vụ đối chiếu không đưa vào X. Mẫu submission có score placeholder.

**Hỏi tiếp.** Test có bao nhiêu cột? **Bẫy.** Dùng ID như timestamp mặc định. [Bài D1 và nguồn chi tiết](02_DATA_AND_EVALUATION.md) · [Nguồn dự án](../02_VALIDATION_PROTOCOL.md)

### Q1.10 · Overfitting khác underfitting thế nào?

**Mức 1 · P1.** Giảng viên kiểm tra generalization. **Ý bắt buộc.** so cùng metric train/val và giới hạn của gap.

**Câu trả lời mẫu.** Underfitting thường cho hiệu năng yếu trên cả hai tập. Gap train cao, val thấp có thể báo quá khớp. Với run LightGBM mở rộng, gap đáng chú ý, nhưng không đo trực tiếp drift tương lai.

**Hỏi tiếp.** Nếu cả hai AUC giảm khi tăng dropout thì em kiểm tra gì? **Bẫy.** Suy từ một gap ra chắc chắn lỗi production. [Bài F3 và nguồn chi tiết](01_FOUNDATIONS.md) · [Nguồn dự án](../../src/models/mlp.py)

## Level 2 · Thuật toán và phương pháp

### Q2.01 · Giải thích Logistic từ log-odds đến xác suất.

**Mức 2 · P1.** Giảng viên kiểm tra mô hình tuyến tính. **Ý bắt buộc.** wᵀx+b, sigmoid, BCE/L2.

**Câu trả lời mẫu.** Log-odds tuyến tính theo feature đã transform. Sigmoid đổi nó thành p. L2 giới hạn độ lớn hệ số; C nhỏ tương ứng regularization mạnh hơn.

**Hỏi tiếp.** Tăng xⱼ một đơn vị đổi odds thế nào? **Bẫy.** Nói p tuyến tính theo x. [Bài M1 và nguồn chi tiết](03_MACHINE_LEARNING.md) · [Nguồn dự án](../../src/models/ml.py)

### Q2.02 · Decision Tree chọn split và Random Forest dự đoán thế nào?

**Mức 2 · P1.** Giảng viên kiểm tra impurity và bagging. **Ý bắt buộc.** gain, bootstrap, feature ngẫu nhiên, trung bình.

**Câu trả lời mẫu.** Cây tách để giảm impurity có trọng số. Forest làm nhiều cây đa dạng bằng bootstrap và lấy mẫu feature khi split. Xác suất là trung bình đầu ra các cây.

**Hỏi tiếp.** Nếu cây có lỗi tương quan cao thì sao? **Bẫy.** Nói mỗi cây sửa lỗi cây trước. [Bài M2 và nguồn chi tiết](03_MACHINE_LEARNING.md) · [Nguồn dự án](../../src/models/ml.py)

### Q2.03 · Gradient Boosting học gì ở bước kế tiếp?

**Mức 2 · P1.** Giảng viên kiểm tra mô hình cộng. **Ý bắt buộc.** negative gradient, shrinkage.

**Câu trả lời mẫu.** Cây mới đi theo hướng giảm loss của mô hình hiện tại. Với binary log loss, pseudo-residual là y−p. Mỗi lần cộng một phần đóng góp theo learning rate.

**Hỏi tiếp.** XGBoost dùng Hessian để làm gì? **Bẫy.** Gọi pseudo-residual là nhãn gốc. [Bài M3 và nguồn chi tiết](03_MACHINE_LEARNING.md) · [Nguồn dự án](../../src/models/ml.py)

### Q2.04 · XGBoost và LightGBM khác nhau ở đâu?

**Mức 2 · P1.** Giảng viên kiểm tra nguyên lý và giới hạn. **Ý bắt buộc.** gradient/Hessian, histogram/leaf-wise, complexity.

**Câu trả lời mẫu.** XGBoost khai thác gradient/Hessian và regularization khi chọn split. LightGBM nổi bật ở histogram và tăng trưởng leaf-wise; số lá và kích thước lá kiểm soát độ phức tạp.

**Hỏi tiếp.** Vì sao hai cây cùng max_depth vẫn khác số lá? **Bẫy.** Xem khác biệt thư viện như bằng chứng một model luôn thắng. [Bài M4 và nguồn chi tiết](03_MACHINE_LEARNING.md) · [Nguồn dự án](../../src/models/ml.py)

### Q2.05 · CatBoost ordered statistics được dùng ở Phase 1 ra sao?

**Mức 2 · P2.** Giảng viên kiểm tra lý thuyết so với pipeline. **Ý bắt buộc.** giải thích permutation và input thực tế.

**Câu trả lời mẫu.** Ordered statistics có trực giác chỉ dùng các hàng trước trong permutation. CatBoost Phase 1 nhận feature đã qua transformer của pipeline, nên em không quy điểm cho native categorical handling.

**Hỏi tiếp.** Muốn xác minh run cũ dùng encoder gì, mở gì? **Bẫy.** Nhầm lý thuyết mặc định với cấu hình thực tế. [Bài M5 và nguồn chi tiết](03_MACHINE_LEARNING.md) · [Nguồn dự án](../../src/models/ml.py)

### Q2.06 · Vì sao dùng BCEWithLogitsLoss?

**Mức 2 · P1.** Giảng viên kiểm tra ổn định số và activation. **Ý bắt buộc.** logit thô, log-sum-exp ổn định, sigmoid khi predict.

**Câu trả lời mẫu.** Loss gộp sigmoid và BCE theo dạng ổn định, tránh lấy log trực tiếp của xác suất sát 0 hoặc 1. Model trả logit; inference mới đổi sang p.

**Hỏi tiếp.** Đạo hàm theo z cho BCE không weight là gì? **Bẫy.** Sigmoid trước khi truyền logit vào loss. [Bài L2 và nguồn chi tiết](04_DEEP_LEARNING.md) · [Nguồn dự án](../../src/training/train_dl.py)

### Q2.07 · Adam khác SGD một bước cơ bản thế nào?

**Mức 2 · P1.** Giảng viên kiểm tra gradient và moment. **Ý bắt buộc.** m, v, bias correction, LR.

**Câu trả lời mẫu.** Adam theo dõi moment bậc nhất và bậc hai, hiệu chỉnh thiên lệch lúc đầu rồi scale bước cập nhật theo từng tham số. LR vẫn điều khiển quy mô bước.

**Hỏi tiếp.** zero_grad nằm ở đâu? **Bẫy.** Nói Adam tự chọn mọi hyperparameter. [Bài L2 và nguồn chi tiết](04_DEEP_LEARNING.md) · [Nguồn dự án](../../src/training/train_dl.py)

### Q2.08 · Vì sao cần OOF target encoding?

**Mức 2 · P1.** Giảng viên kiểm tra rò nhãn và smoothing. **Ý bắt buộc.** exclude yᵢ, inner fold, prior.

**Câu trả lời mẫu.** Nếu encoding của một hàng chứa nhãn của chính nó, nhóm hiếm có thể lộ nhãn. Hàng train dùng mapping học từ inner folds khác. Validation dùng mapping chỉ fit trên train tương ứng và key mới về prior.

**Hỏi tiếp.** Với nhóm chỉ có một hàng, full-train mean nguy hiểm thế nào? **Bẫy.** Tính target mean trên cả dataset trước split. [Bài D3 và nguồn chi tiết](02_DATA_AND_EVALUATION.md) · [Nguồn dự án](../02_VALIDATION_PROTOCOL.md)

### Q2.09 · Ordinal và one-hot tác động thế nào?

**Mức 2 · P1.** Giảng viên kiểm tra biểu diễn category. **Ý bắt buộc.** indicator, mã nguyên, category mới.

**Câu trả lời mẫu.** One-hot biểu diễn mỗi nhóm bằng chỉ báo. Ordinal tạo mã số và có thể áp thứ tự nhân tạo lên các ngưỡng cây. Code đang gán −1 cho nhóm mới ở nhánh cây.

**Hỏi tiếp.** Logistic gặp category mới xử lý thế nào? **Bẫy.** Nói ordinal là thứ tự nghiệp vụ thật. [Bài D3 và nguồn chi tiết](02_DATA_AND_EVALUATION.md) · [Nguồn dự án](../02_VALIDATION_PROTOCOL.md)

### Q2.10 · EBM tạo dự đoán và giải thích ra sao?

**Mức 2 · P1.** Giảng viên kiểm tra mô hình cộng/interaction. **Ý bắt buộc.** hàm theo bin, sum logit, sigmoid.

**Câu trả lời mẫu.** EBM cộng hiệu ứng từng biến và một số cặp tương tác ở thang logit. Có thể đọc đóng góp của từng hàm trên một hàng. Ý nghĩa là giải thích dự đoán của model.

**Hỏi tiếp.** Tăng interaction bins đánh đổi gì? **Bẫy.** Gọi đóng góp feature là tác động nhân quả. [Bài O4 và nguồn chi tiết](06_PHASE2_OPTIMIZATION.md) · [Nguồn dự án](../../experiments/comparison/final_results.csv)

## Level 3 · Implementation

### Q3.01 · Mở code và chỉ cách chia đúng holdout.

**Mức 3 · P1.** Giảng viên kiểm tra đọc hàm và artifact. **Ý bắt buộc.** load_split, artifact ID, không fit trước split.

**Câu trả lời mẫu.** load_split đọc ID validation, tạo mask và tách X,y,ID. Split seed 42 được lưu theo danh sách ID. Các bước học thống kê thực hiện sau bước này.

**Hỏi tiếp.** Seed giống nhau đã đủ đảm bảo cùng hàng chưa? **Bẫy.** Random split lại khi chạy mỗi model. [Bài I1 và nguồn chi tiết](07_IMPLEMENTATION_AND_REPRODUCIBILITY.md) · [Nguồn dự án](../../scripts/rebuild_final_submissions.py)

### Q3.02 · Mở trainer DL và kể một bước cập nhật.

**Mức 3 · P1.** Giảng viên kiểm tra trace train_baseline. **Ý bắt buộc.** train, zero_grad, forward, loss, backward, step.

**Câu trả lời mẫu.** Trainer lấy batch tensor, bật train, xóa gradient, tính logit và loss, backprop, cập nhật Adam. Validation chuyển eval và tính ROC-AUC từ sigmoid.

**Hỏi tiếp.** Vì sao validation cần eval, không chỉ dừng gradient? **Bẫy.** Quên dropout thay đổi hành vi giữa train và eval. [Bài L3 và nguồn chi tiết](04_DEEP_LEARNING.md) · [Nguồn dự án](../../src/training/train_dl.py)

### Q3.03 · Checkpoint và preprocessor được ghép thế nào?

**Mức 3 · P1.** Giảng viên kiểm tra artifact contract. **Ý bắt buộc.** run ID, input_dim, feature order, weights.

**Câu trả lời mẫu.** Em dùng config, checkpoint và transformer đúng run. Cùng feature order và input dimension như lúc fit thì weight mới nhận đúng cột.

**Hỏi tiếp.** Cùng số chiều nhưng sai thứ tự có thể lỗi âm thầm ra sao? **Bẫy.** Fit preprocessor lại bằng test. [Bài I2 và nguồn chi tiết](07_IMPLEMENTATION_AND_REPRODUCIBILITY.md) · [Nguồn dự án](../../scripts/rebuild_final_submissions.py)

### Q3.04 · Code tính pos_weight ra sao?

**Mức 3 · P1.** Giảng viên kiểm tra weighted loss. **Ý bắt buộc.** n âm/n dương train, chỉ hạng dương.

**Câu trả lời mẫu.** make_criterion lấy tỷ lệ âm/dương của train, khoảng 58.88 ở run có weight. FNs giảm tại 0.50 nhưng FP tăng mạnh.

**Hỏi tiếp.** Có resampling không? **Bẫy.** Tính weight từ test hoặc nhân toàn bộ BCE bằng một hằng. [Bài L4 và nguồn chi tiết](04_DEEP_LEARNING.md) · [Nguồn dự án](../../src/training/train_dl.py)

### Q3.05 · Theo dấu smoothed target encoding ở MLFeatureEngineer.

**Mức 3 · P1.** Giảng viên kiểm tra fit_transform và transform. **Ý bắt buộc.** α 20, inner fit, mapping full train.

**Câu trả lời mẫu.** fit_transform tạo giá trị OOF cho các hàng fit. transform lấy mapping đã lưu từ phần train phù hợp khi chạy trên validation/test, fallback prior với key mới.

**Hỏi tiếp.** Nếu dùng transform trực tiếp cho các hàng train đã fit mapping thì sao? **Bẫy.** Nhầm α=20 với α=30 của digit. [Bài E1 và nguồn chi tiết](05_FEATURE_ENGINEERING_AND_ENSEMBLE.md) · [Nguồn dự án](../../src/prediction/ensemble.py)

### Q3.06 · Gặp file log ghi OOF trong ML predict, em xác định thế nào?

**Mức 3 · P2.** Giảng viên kiểm tra đọc hành vi thay vì nhãn log. **Ý bắt buộc.** truy split.X_validation và nguồn split.

**Câu trả lời mẫu.** Em lần theo run_prediction_from_config đến split.X_validation. Đó là holdout 20% cố định. Chữ OOF trong log không làm prediction đó trở thành dự đoán cross-validation.

**Hỏi tiếp.** Một prediction OOF thật được tạo ở đâu? **Bẫy.** Trích log làm bằng chứng duy nhất. [Bài I2 và nguồn chi tiết](07_IMPLEMENTATION_AND_REPRODUCIBILITY.md) · [Nguồn dự án](../../scripts/rebuild_final_submissions.py)

### Q3.07 · CV ensemble tạo OOF và test vector bằng cách nào?

**Mức 3 · P1.** Giảng viên kiểm tra map fold vào hàng. **Ý bắt buộc.** điền đúng dòng OOF, mean test qua fold.

**Câu trả lời mẫu.** Mỗi fold fit từng base model rồi dự đoán fold ngoài, holdout và test. OOF ghép đúng hàng, vectors holdout/test được lấy trung bình qua fold trước khi dùng blend.

**Hỏi tiếp.** Nếu thứ tự test ID giữa hai fold khác nhau thì sao? **Bẫy.** Lấy trung bình score theo vị trí khi chưa so ID. [Bài E3 và nguồn chi tiết](05_FEATURE_ENGINEERING_AND_ENSEMBLE.md) · [Nguồn dự án](../../src/prediction/ensemble.py)

### Q3.08 · Kiểm chứng thứ tự ID ở Integration ra sao?

**Mức 3 · P1.** Giảng viên kiểm tra submission contract. **Ý bắt buộc.** schema, đúng thứ tự, hữu hạn và miền score.

**Câu trả lời mẫu.** Em đối chiếu bằng ID theo sample và prediction artifacts, kiểm số dòng/cột, ID duy nhất và score hữu hạn trong [0,1]. Test có case đảo ID.

**Hỏi tiếp.** Có thể chỉ so tập hợp ID không? **Bẫy.** Sắp lại score mà không sắp ID cùng hàng. [Bài I2 và nguồn chi tiết](07_IMPLEMENTATION_AND_REPRODUCIBILITY.md) · [Nguồn dự án](../../scripts/rebuild_final_submissions.py)

### Q3.09 · Mở mã rebuild và vẽ các đầu vào V7.

**Mức 3 · P1.** Giảng viên kiểm tra dependency graph. **Ý bắt buộc.** 20 NPZ XGB, 5 EBM, prior, ID, hashes.

**Câu trả lời mẫu.** rebuild xác minh artifact/hash và ID rồi trung bình từng nhánh, blend xác suất, đổi sang rank và kết hợp EBM. Kiểm hash CSV trước khi ghi.

**Hỏi tiếp.** Tại sao script kiểm tra cả artifact có trong manifest chưa cần deserialize? **Bẫy.** Mô tả rebuild như một lượt training. [Bài I3 và nguồn chi tiết](07_IMPLEMENTATION_AND_REPRODUCIBILITY.md) · [Nguồn dự án](../../scripts/rebuild_final_submissions.py)

### Q3.10 · V7 đã xử lý bộ nhớ ra sao?

**Mức 3 · P2.** Giảng viên kiểm tra diagnosis và quyết định kỹ thuật. **Ý bắt buộc.** guard, test-only, giải phóng và một worker.

**Câu trả lời mẫu.** V6 dừng nhánh EBM ở guard RAM. V7 giảm dữ liệu giữ đồng thời, chỉ giữ ma trận test cần thiết, giải phóng trung gian và dùng một worker. Năm fold EBM hoàn tất.

**Hỏi tiếp.** Vì sao RAM hệ thống có thể cao dù RSS process vẫn thấp hơn giới hạn riêng? **Bẫy.** Cho rằng V7 đã bỏ kiểm tra RAM. [Bài O7 và nguồn chi tiết](06_PHASE2_OPTIMIZATION.md) · [Nguồn dự án](../../experiments/comparison/final_results.csv)

## Level 4 · Kết quả và quyết định

### Q4.01 · Vì sao MLP không vượt XGBoost trong bảng?

**Mức 4 · P1.** Giảng viên kiểm tra quan sát và giả thuyết. **Ý bắt buộc.** 0.940281 vs 0.943388, giới hạn kiểm chứng.

**Câu trả lời mẫu.** Cây có lợi thế thực nghiệm trên bảng này với feature engineering và cấu hình đã thử. MLP nhỏ và tuning hạn chế là giả thuyết. Hai run khác cả mô hình lẫn biểu diễn nên chưa cô lập nguyên nhân.

**Hỏi tiếp.** Làm ablation công bằng thế nào? **Bẫy.** Tuyên bố DL luôn yếu trên dữ liệu bảng. [Bài L5 và nguồn chi tiết](04_DEEP_LEARNING.md) · [Nguồn dự án](../../src/training/train_dl.py)

### Q4.02 · Vì sao chọn MLP LR 0.0005?

**Mức 4 · P1.** Giảng viên kiểm tra đọc 5 run và checkpoint. **Ý bắt buộc.** AUC cao nhất trong 5 run, epoch 11, gain nhỏ.

**Câu trả lời mẫu.** Đây là run có AUC holdout 0.940281 và checkpoint epoch 11, cao nhất trong năm run. Chênh so baseline v2 nhỏ nên mức độ ổn định chưa rõ.

**Hỏi tiếp.** Nếu mục tiêu là nhiều cảnh báo phát hiện fraud nhất thì sao? **Bẫy.** Dùng epoch cuối như checkpoint tốt nhất mặc định. [Bài L4 và nguồn chi tiết](04_DEEP_LEARNING.md) · [Nguồn dự án](../../src/training/train_dl.py)

### Q4.03 · Tại sao DL vẫn có trọng số dù model đơn yếu hơn?

**Mức 4 · P1.** Giảng viên kiểm tra diversity và giới hạn grid. **Ý bắt buộc.** lỗi bổ sung, 0.05, grid có ràng buộc.

**Câu trả lời mẫu.** Một stream có thể sửa những cặp mà boosting xếp sai. Blend giữ MLP 5%, nhưng grid buộc weight dương nên chưa chứng minh điểm vượt cấu hình bỏ MLP.

**Hỏi tiếp.** Giữ nguyên hay tối ưu lại trọng số khi ablation? **Bẫy.** Nói 5% chứng minh đóng góp nhân quả. [Bài E2 và nguồn chi tiết](05_FEATURE_ENGINEERING_AND_ENSEMBLE.md) · [Nguồn dự án](../../src/prediction/ensemble.py)

### Q4.04 · AUC cao và recall ở 0.50 thấp có mâu thuẫn?

**Mức 4 · P1.** Giảng viên kiểm tra phân biệt thứ tự và ngưỡng. **Ý bắt buộc.** XGB mở rộng, TP/FN, calibration.

**Câu trả lời mẫu.** AUC 0.943388 đo thứ tự trên mọi ngưỡng. Tại 0.50 XGB mở rộng phát hiện 712 trong 2.338 fraud. Hạ ngưỡng có thể tăng recall và FP.

**Hỏi tiếp.** Một phép biến đổi đơn điệu có thể đổi recall ở 0.50 thế nào? **Bẫy.** Suy ra AUC bằng recall trung bình trên train. [Bài C1 và nguồn chi tiết](08_CRITICAL_ANALYSIS.md) · [Nguồn dự án](../../reports/main.tex)

### Q4.05 · CV Rank thắng nhóm CV nhưng có thắng prior rank không?

**Mức 4 · P1.** Giảng viên kiểm tra chọn đúng mốc. **Ý bắt buộc.** 0.943855 so 0.944010 trên holdout.

**Câu trả lời mẫu.** CV Rank đứng đầu các biến thể CV theo holdout AUC. Optimized Rank trước đó đạt 0.944010, cao hơn CV Rank 0.943855. OOF trả lời trên tập hàng khác.

**Hỏi tiếp.** Vì sao Public/Private còn có thể đổi thứ hạng? **Bẫy.** So OOF của một model với holdout của model khác. [Bài E3 và nguồn chi tiết](05_FEATURE_ENGINEERING_AND_ENSEMBLE.md) · [Nguồn dự án](../../src/prediction/ensemble.py)

### Q4.06 · Vì sao V3 screen cao hơn số cuối?

**Mức 4 · P2.** Giảng viên kiểm tra screen vs confirm. **Ý bắt buộc.** 3 và 5 fold, khác assignment.

**Câu trả lời mẫu.** Số screen 3-fold dùng để sàng lọc. Confirm 5-fold cung cấp phép so cùng fold trong nhóm ứng viên cuối, nên không lấy số screen cao hơn để khẳng định mô hình tốt hơn.

**Hỏi tiếp.** Làm sao biết OOF vectors thẳng hàng? **Bẫy.** Chọn score lớn nhất bất kể tập đánh giá. [Bài O3 và nguồn chi tiết](06_PHASE2_OPTIMIZATION.md) · [Nguồn dự án](../../experiments/comparison/final_results.csv)

### Q4.07 · EBM đơn tốt ở một số metric, tại sao vẫn chọn blend V4?

**Mức 4 · P1.** Giảng viên kiểm tra chứng minh đúng phạm vi. **Ý bắt buộc.** so AUC/AP, diversity là giả thuyết.

**Câu trả lời mẫu.** Blend V4 kết hợp một nguồn khác với V2 và cải thiện mốc V2. EBM đơn có AP holdout cao hơn blend, nên không nói blend thắng trên mọi chỉ số. Nêu tiêu chí và phạm vi chọn.

**Hỏi tiếp.** Muốn chứng minh blend ổn định hơn thì cần gì? **Bẫy.** Diễn giải V4 như vượt EBM đơn toàn diện. [Bài O4 và nguồn chi tiết](06_PHASE2_OPTIMIZATION.md) · [Nguồn dự án](../../experiments/comparison/final_results.csv)

### Q4.08 · V5 cao hơn V4 trên holdout, vì sao refit cấu trúc V4?

**Mức 4 · P1.** Giảng viên kiểm tra quyết định với bất định. **Ý bắt buộc.** CI chứa 0, rủi ro meta, V5 vẫn xuất.

**Câu trả lời mẫu.** V5 hơn khoảng 0.000079 AUC holdout. CI ghép cặp chứa 0 và thiết kế tầng meta có phụ thuộc gián tiếp, nên bằng chứng nâng cấp chưa chắc. V5 vẫn được xuất riêng, V6/V7 theo kiến trúc V4.

**Hỏi tiếp.** Nếu CI hoàn toàn dương, selection bias đã hết chưa? **Bẫy.** Nói nhóm chưa bao giờ tạo submission V5. [Bài C2 và nguồn chi tiết](08_CRITICAL_ANALYSIS.md) · [Nguồn dự án](../../reports/main.tex)

### Q4.09 · Nếu bỏ nhánh EBM thì làm sao kiểm chứng?

**Mức 4 · P1.** Giảng viên kiểm tra ablation và chuẩn hóa. **Ý bắt buộc.** bỏ nhánh, cùng protocol, chọn weight riêng đúng chỗ.

**Câu trả lời mẫu.** Em so B và blend EBM trên cùng hàng với cùng pipeline và quy tắc chọn ở train. Giữ tập đánh giá kín tới cuối. Chưa có nhãn test để dự báo delta Kaggle chắc chắn.

**Hỏi tiếp.** Vì sao không thay cùng lúc cả digit và EBM? **Bẫy.** Khẳng định điểm sẽ giảm đúng theo weight 20%. [Bài O7 và nguồn chi tiết](06_PHASE2_OPTIMIZATION.md) · [Nguồn dự án](../../experiments/comparison/final_results.csv)

### Q4.10 · Kết quả Kaggle của hai bản cuối nói gì?

**Mức 4 · P1.** Giảng viên kiểm tra tiêu chí và phạm vi. **Ý bắt buộc.** V6 Private, V7 Public, delta trái hướng.

**Câu trả lời mẫu.** Trong 12 lần ghi nhận, V6 cao nhất Private 0.94746, V7 cao nhất Public 0.95024. Phần test ẩn khác nhau trả về thứ tự khác nhau. Hai phép đo không xác lập một bản thắng mọi tiêu chí.

**Hỏi tiếp.** Hai CSV khác chính xác ở đâu? **Bẫy.** Nói V7 cao nhất toàn leaderboard hoặc trên mọi tập. [Bài C1 và nguồn chi tiết](08_CRITICAL_ANALYSIS.md) · [Nguồn dự án](../../reports/main.tex)

## Level 5 · Phản biện khoa học

### Q5.01 · Em có thể chứng minh không có data leakage không?

**Mức 5 · P1.** Giảng viên kiểm tra giới hạn đảm bảo. **Ý bắt buộc.** artifact split, fit theo fold, bằng chứng tests, availability.

**Câu trả lời mẫu.** Em có thể chỉ ra ID tách trước fit, encoder OOF loại nhãn của chính hàng và kiểm thử contract. Các bằng chứng đó giảm leakage trực tiếp. Cần kiểm tra nguồn gốc feature và phụ thuộc do chọn ứng viên sau nhiều lần xem điểm.

**Hỏi tiếp.** Nếu feature được sinh sau khi điều tra fraud, hậu quả gì? **Bẫy.** Cam kết hoàn toàn không leakage chỉ vì dùng CV. [Bài D2 và nguồn chi tiết](02_DATA_AND_EVALUATION.md) · [Nguồn dự án](../02_VALIDATION_PROTOCOL.md)

### Q5.02 · V5 có đường rò nhãn gián tiếp nào?

**Mức 5 · P1.** Giảng viên kiểm tra base vs meta folds. **Ý bắt buộc.** base model dự đoán B đã train trên A.

**Câu trả lời mẫu.** Nếu A là meta-validation, base model tạo OOF cho B có thể học nhãn A. Những OOF của B đi vào meta-train nên vẫn có đường phụ thuộc. Cross-fit meta chưa cô lập toàn quy trình.

**Hỏi tiếp.** Nested CV cần train lại những gì bên trong? **Bẫy.** Chỉ nói meta không thấy trực tiếp nhãn A. [Bài C2 và nguồn chi tiết](08_CRITICAL_ANALYSIS.md) · [Nguồn dự án](../../reports/main.tex)

### Q5.03 · Khoảng bootstrap có ý nghĩa gì?

**Mức 5 · P1.** Giảng viên kiểm tra paired stratified inference. **Ý bắt buộc.** resample cùng hàng, CI chứa 0, có điều kiện.

**Câu trả lời mẫu.** Mỗi lượt lấy lại hàng trong từng lớp và dùng cùng chỉ số cho cả hai model. CI percentile 95% cho delta holdout chứa 0. Nó cũng không sửa được thiên lệch do chọn sau nhiều thử nghiệm.

**Hỏi tiếp.** Vì sao resample độc lập làm mất ghép cặp? **Bẫy.** Nói có 95% xác suất delta thật trong khoảng theo diễn giải frequentist. [Bài C2 và nguồn chi tiết](08_CRITICAL_ANALYSIS.md) · [Nguồn dự án](../../reports/main.tex)

### Q5.04 · Tổ chức nested CV nếu làm lại thế nào?

**Mức 5 · P1.** Giảng viên kiểm tra đánh giá toàn quy trình. **Ý bắt buộc.** outer giữ kín, inner chọn feature/tuning/stack.

**Câu trả lời mẫu.** Mỗi outer fold giữ riêng cho một phép đo. Chọn feature, fit encoder, tuning và fit stack bên trong outer train. Khi chốt, đánh giá outer fold đúng một lần cho chu kỳ đó.

**Hỏi tiếp.** Nếu có customer ID, em sẽ chia outer ra sao? **Bẫy.** Dùng toàn bộ OOF để chọn hyperparameter rồi gọi điểm đó là outer. [Bài C2 và nguồn chi tiết](08_CRITICAL_ANALYSIS.md) · [Nguồn dự án](../../reports/main.tex)

### Q5.05 · Tại sao không có holdout độc lập V6/V7?

**Mức 5 · P1.** Giảng viên kiểm tra full-data fold refit. **Ý bắt buộc.** holdout cũ tham gia fit, test score Kaggle khác.

**Câu trả lời mẫu.** Mỗi nhánh XGB refit 5 fold dùng toàn bộ train có nhãn và V7 làm tương tự với EBM. Một hàng holdout cũ góp mặt trong train của nhiều fold. Điểm của ensemble cuối trên hàng đó sẽ thiếu tính độc lập.

**Hỏi tiếp.** Lấy dự đoán chỉ từ fold chưa thấy hàng có tái tạo đúng score submission không? **Bẫy.** Chép holdout V4 sang V6/V7. [Bài O6 và nguồn chi tiết](06_PHASE2_OPTIMIZATION.md) · [Nguồn dự án](../../experiments/comparison/final_results.csv)

### Q5.06 · Kaggle có chứng minh hiệu quả ở ngân hàng không?

**Mức 5 · P1.** Giảng viên kiểm tra ngoại suy. **Ý bắt buộc.** dataset, time/group, feature availability, chi phí.

**Câu trả lời mẫu.** Kết quả xác nhận năng lực xếp hạng trên dữ liệu cuộc thi. Với ngân hàng cần kiểm tra drift theo thời gian/khách hàng, nguồn dữ liệu trước quyết định, calibration và hiệu quả ngưỡng theo chi phí.

**Hỏi tiếp.** Tại sao score rank chưa đủ để chọn ngưỡng chi phí? **Bẫy.** Hứa mức recall vận hành từ Private AUC. [Bài C3 và nguồn chi tiết](08_CRITICAL_ANALYSIS.md) · [Nguồn dự án](../../reports/main.tex)

### Q5.07 · Precision encoding có thể chỉ khai thác cách tạo dữ liệu không?

**Mức 5 · P2.** Giảng viên kiểm tra feature robustness. **Ý bắt buộc.** digit patterns, ablation, validation độc lập.

**Câu trả lời mẫu.** Có thể. Khóa chữ số nhận diện cấu trúc của bộ dữ liệu. Điểm tăng trên các fold cũ giúp đặt giả thuyết, nhưng cần cùng mô hình có/không digit và dữ liệu độc lập để đánh giá khả năng chuyển.

**Hỏi tiếp.** Nếu dữ liệu bị làm tròn thêm, điều gì có thể thay đổi? **Bẫy.** Gọi digit là tín hiệu nghiệp vụ phổ quát. [Bài O1 và nguồn chi tiết](06_PHASE2_OPTIMIZATION.md) · [Nguồn dự án](../../experiments/comparison/final_results.csv)

### Q5.08 · Tại sao xRFM và LOO bị loại vì các lý do khác nhau?

**Mức 5 · P2.** Giảng viên kiểm tra diễn giải thử nghiệm thất bại. **Ý bắt buộc.** xRFM không có kết quả hợp lệ, LOO có score đối chứng.

**Câu trả lời mẫu.** xRFM dừng theo điều kiện tài nguyên trước khi có prediction phù hợp. LOO hoàn thành phép so và AUC holdout thấp hơn digit trong phép thử đó. Hai mức bằng chứng khác nhau.

**Hỏi tiếp.** Có thể kết luận LOO luôn kém mọi cách encode không? **Bẫy.** Gán AUC bằng 0 cho xRFM. [Bài O5/O7 và nguồn chi tiết](06_PHASE2_OPTIMIZATION.md) · [Nguồn dự án](../../experiments/comparison/final_results.csv)

### Q5.09 · Hash giống nhau nói gì về reproducibility?

**Mức 5 · P1.** Giảng viên kiểm tra rebuild vs refit. **Ý bắt buộc.** byte đầu ra, saved predictions, thiếu chứng minh training.

**Câu trả lời mẫu.** Hash khớp cho biết CSV dựng từ artifact đã lưu khớp đúng bản tham chiếu. Tái lập training cần khôi phục dữ liệu, cấu hình, môi trường và quy trình fit đầy đủ.

**Hỏi tiếp.** Chạy cùng mô hình trên máy khác nếu số thực thay đổi chút thì hash thế nào? **Bẫy.** Nói hash chứng minh mô hình đã được huấn luyện lại. [Bài I3 và nguồn chi tiết](07_IMPLEMENTATION_AND_REPRODUCIBILITY.md) · [Nguồn dự án](../../scripts/rebuild_final_submissions.py)

### Q5.10 · Nếu chỉ được cải thiện một khâu, em chọn gì?

**Mức 5 · P2.** Giảng viên kiểm tra ưu tiên theo mục tiêu. **Ý bắt buộc.** định nghĩa mục tiêu, giao thức, tiêu chí dừng.

**Câu trả lời mẫu.** Để củng cố kết luận nghiên cứu, em ưu tiên phép đo chưa từng dùng để chọn phiên bản, với toàn bộ tuning nằm trong phần train. Nếu mục tiêu vận hành, cần dữ liệu thời gian và chi phí để đánh giá threshold trước.

**Hỏi tiếp.** Khi nào ưu tiên calibration hơn thêm model? **Bẫy.** Mặc định tăng số vòng tối ưu dù phép đo chưa độc lập. [Bài C2/C3 và nguồn chi tiết](08_CRITICAL_ANALYSIS.md) · [Nguồn dự án](../../reports/main.tex)
