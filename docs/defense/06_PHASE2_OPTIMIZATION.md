# Giai đoạn 6 · 27 vòng tối ưu đã thực hiện

[Mục lục](00_STUDY_ROADMAP.md). Tiên quyết D2–D4, M3–M5 và E1–E3. Dùng các cột `evaluation_scope`, `notes` và `evidence_path` trong ledger khi truy số. Các screen ít fold dùng để đặt hướng. So sánh mạnh cần cùng hàng, fold và metric. [Ledger](../../experiments/comparison/final_results.csv) · [Tóm tắt các phiên bản](../05_MODEL_OPTIMIZATION.md)

## O1 · V1, vòng 1–6 · Cây nông và digit target encoding

**Mục tiêu · 60 phút · P1.** Baseline có dấu hiệu gap và bỏ sót fraud. Giả thuyết cây nông giảm độ phức tạp, chữ số trong biến liên tục có thể chứa cấu trúc mà ngưỡng thông thường bỏ qua. `digit_keys` tạo khóa, `digit_target_features` fit smoothed mapping α=30 ở inner 5 fold, chưa thấy key dùng prior. **Ví dụ.** Với digit key có n=5, s=1, prior=0.02, encoding=(1+0.6)/35≈0.0457. Một khóa phổ biến hay group nhỏ có thể phản ánh cách tạo dữ liệu.

| Vòng | Thiết kế, kết quả và quyết định |
|---:|---|
| 1 | Screen LightGBM raw/domain/cents/ratio 3 fold. Raw depth 2 0.945318 OOF AUC, domain depth 3 0.945904. Giữ hướng cây nông để thử blend. |
| 2 | Screen LightGBM depth 3/4, ratio và CatBoost native. Chọn LightGBM depth 4 + prior, xác nhận 5 fold OOF 0.946796, holdout 0.944001. CatBoost/ratio chưa có lợi cho blend này. |
| 3 | XGBoost depth 3 và LightGBM + prior, xác nhận 5 fold OOF 0.947560, holdout 0.944460. |
| 4 | XGBoost depth 2 unweighted. Blend screen 0.947497 dưới blend vòng 3 0.947585 ở screen tương ứng, dừng nhánh. |
| 5 | Chín khóa từ 3 biến (amount, velocity, merchant risk). Blend 5 fold OOF 0.948300, holdout 0.945064. |
| 6 | Thêm hours, distance và balance, blend nhánh digit6/digit3 và prior. OOF 0.948943, holdout 0.945997. Đây là V1 được ghi nhận trên Kaggle. |

**Tự kiểm/qua bài.** Tự vẽ hai lớp fold. Đáp “digit encoding có học gian lận thật hay đặc điểm bộ dữ liệu?” bằng ranh giới bằng chứng. [Mã vòng 1–6](../../src/training/optimal_v1.py) · [Research log](../../experiments/deep_optimization/optimal_v1/research_and_log.md) · [Manifest R6](../../experiments/deep_optimization/optimal_v1/round6_final_manifest.json)

## O2 · V2, vòng 7–9 · Numeric extended và combined

**Mục tiêu · 45 phút · P1 · Tiên quyết O1.** V1 mới khai thác một tập khóa số. V2 kiểm tra biến và tương tác bổ sung. `key_features` tạo khóa, `encode` học theo fold như O1, `params` dựng XGBoost (1.300 estimators, LR 0.044, sampling 0.85, pos weight 2.3 ở các cấu hình liên quan). **Ví dụ.** Khóa nối tiền tố merchant risk với CVV retry phân biệt cùng chữ số rủi ro nhưng số lần retry khác, đồng thời tăng nguy cơ group ít mẫu.

| Vòng | Thiết kế, kết quả và quyết định |
|---:|---|
| 7 | Audit trên phần train protocol. Merchant risk AUC đơn biến 0.749903, dùng để phát sinh giả thuyết, chưa đo đóng góp khi blend. |
| 8 | Screen 3-fold numeric, interactions, combined theo depth và thư viện. Blend 50/50 tốt nhất ghi 0.949429 OOF. Combined depth 2 tốt hơn combined depth 3/4 ở screen. |
| 9 | Xác nhận 5-fold blend 0.4 numeric depth 3 + 0.4 combined depth 2 + 0.2 R6. OOF 0.949599, holdout 0.946724, giữ V2. |

**Tự kiểm/qua bài.** Giải thích vì sao không lấy AUC đơn biến làm trọng số ensemble. Kể lại khi nào tương tác có lợi và xác nhận ở đâu. [Code](../../src/training/optimal_v2.py) · [Research log](../../experiments/deep_optimization/optimal_v2/research_and_log.md) · [Manifest](../../experiments/deep_optimization/optimal_v2/final_manifest.json)

## O3 · V3, vòng 10–13 · Residual và precision encoding

**Mục tiêu · 45 phút · P1 · Tiên quyết O2, D4.** Dùng lỗi OOF để tạo giả thuyết rằng bổ sung khóa chữ số ghép với auth_method có thể xử lý các kiểu sai sót còn lại. `residual` đọc prediction và label đúng hàng, `precision_keys` tạo khóa mới và `encode` tạo mapping fold-local. **Ví dụ.** Cùng chữ số thập phân ghép với hai phương thức xác thực tạo hai nhóm target encoding.

| Vòng | Thiết kế, kết quả và quyết định |
|---:|---|
| 10 | Audit residual OOF, gợi ý precision digit và nhóm auth_method. Đây là bước tìm tín hiệu. |
| 11 | XGBoost precision, CatBoost, LightGBM screen 3 fold. Blend V2 + 30% precision ghi 0.949889 OOF. |
| 12 | Thử seed và probability mix. Blend V2 + 30% stream seed 73 ghi 0.949967 ở screen. |
| 13 | Xác nhận 5 fold. V2 80% + precision 20% theo rank đạt OOF 0.949737, holdout 0.946788, cải thiện AUC ở 5/5 fold so mốc V2. Giữ blend này. |

**Tự kiểm/qua bài.** Vì sao 0.949967 screen chưa chứng minh hơn 0.949737 confirm? Tự thuyết minh residual audit và nói rõ “precision encoding” trong 45 giây. [Mã V3](../../src/training/optimal_v3.py) · [Log](../../experiments/deep_optimization/optimal_v3/research_and_log.md) · [Residual audit](../../experiments/deep_optimization/optimal_v3/round10_residual.json)

## O4 · V4, vòng 14–17 · EBM và diversity

**Mục tiêu · 50 phút · P1 · Tiên quyết O3, M3, E2.** Sau V3, thử model có cấu trúc khác để bổ sung V2. EBM dùng các hàm theo bin học bằng boosting, có dạng logit=b+Σfⱼ(xⱼ)+Σfⱼₖ(xⱼ,xₖ). Ví dụ b=−3, một feature +0.8 và tương tác +0.4, logit tổng −1.8 và p≈0.142. Có thể xem đóng góp của từng hàm, nhưng quan sát giải thích model chưa chứng minh nhân quả. V4 dùng precision digit encoding, 128 bins, 32 interaction bins, 8 tương tác, LR 0.03, 3.000 rounds tối đa, early stopping 75 theo cấu hình.

| Vòng | Thiết kế, kết quả và quyết định |
|---:|---|
| 14 | EBM đơn, 5 fold, OOF 0.950001, holdout 0.946944, holdout AP 0.513976. |
| 15 | Logistic + precision, OOF 0.946477, holdout 0.942321. Không giữ làm blend V4, prediction có thể làm stream V5. |
| 16 | MLP + precision, OOF 0.947169, holdout 0.943955. Không giữ làm blend V4, prediction được dùng trong nghiên cứu stack. |
| 17 | Giữ 0.8 rank V2 + 0.2 rank EBM. OOF 0.949976 và holdout 0.946940. Gần ngang AUC EBM đơn trên holdout, AP 0.511701 thấp hơn EBM đơn. |

**Tự kiểm/qua bài.** Vì sao “blend thắng mọi metric” sai? Giải thích EBM và chỉ vào chỗ fit một candidate. [Mã V4](../../src/training/optimal_v4.py) · [Config](../../experiments/deep_optimization/optimal_v4/config.yaml) · [Log](../../experiments/deep_optimization/optimal_v4/research_and_log.md)

## O5 · V5, vòng 18–25 · Stacking, thử mô hình khác và kiểm tra độ ổn định

**Mục tiêu · 75 phút · P1 · Tiên quyết O4, E3.** Mức tăng V4 nhỏ nên thử đa dạng base learners và học trọng số thay rank blend cố định. Meta lấy logit(p)=ln(p/(1−p)) sau clip, chuẩn hóa và fit Logistic C=0.1. Bốn base stream là V2, EBM, Logistic và MLP V4. Ví dụ p=0.8 cho logit ln 4≈1.386. Clip giúp tránh vô cực. Khi chia meta folds, base prediction của meta-train có thể được tạo bởi model đã thấy meta-validation. Xem C2 để vẽ đường phụ thuộc nhãn.

| Vòng | Thiết kế, kết quả và quyết định |
|---:|---|
| 18 | RealMLP là MLP cho dữ liệu bảng với tiền xử lý tự động trong fold. Screen cấu hình 20 epoch chỉ kết thúc một fold, AUC 0.942090 dưới V4 cùng fold 0.949202. Blend 10% RealMLP đạt 0.949180. Không tiếp tục các fold còn lại. |
| 19 | Cross-fitted logit stack, OOF 0.950294, holdout 0.947018. Xuất V5 từ prediction đã lưu. Δ holdout ≈+0.000079, CI chứa 0. |
| 20 | Thay meta-fold seed, OOF 0.950338. Cùng base prediction, dùng kiểm độ nhạy, không phải test mới. |
| 21 | Residual audit, chưa thấy pattern rộng và bền để chọn thêm nhánh. |
| 22 | Recursive feature machine dùng kernel và cập nhật cách đo khoảng cách bằng thông tin gradient của hàm dự đoán. Thử implementation xRFM mặc định, tiền xử lý theo fold và giới hạn fit 300 giây. Lượt CPU dừng trước khi có prediction hợp lệ. Chưa đánh giá được hiệu quả. |
| 23 | LightGBM linear tree raw, đánh giá một fold AUC 0.942670. Blend 10% rank cho 0.949096, dưới V4 cùng fold 0.949202. |
| 24 | Thêm digit encoding cho linear tree (lá dự đoán bằng hàm tuyến tính), blend 90/10 screen 3 fold đạt 0.950077. |
| 25 | Confirm 5 fold blend đạt OOF 0.950033 và holdout 0.946900, dưới V4 trên holdout. Không giữ cho refit. |

**Tự kiểm/qua bài.** Nói đúng nghĩa khác nhau của “dừng vì tài nguyên”, “thấp hơn ở screen” và “không đủ bằng chứng về gain”. Giải thích bằng sơ đồ tại sao nhóm vẫn dùng kiến trúc V4. [Meta fit](../../src/training/optimal_v5_meta.py) · [Log vòng 18–25](../../experiments/deep_optimization/optimal_v5/research_and_log.md) · [CI](../../experiments/deep_optimization/optimal_v5/round19_significance.json)

## O6 · V6, vòng 26 · Full-data refit có các stream tái sử dụng

**Mục tiêu · 50 phút · P1 · Tiên quyết O1–O5.** Giả thuyết dùng thêm hàng nhãn sau khi chốt kiến trúc V4 giúp score test. Vòng 26 fit lại 4×5 model XGBoost theo fold trên toàn bộ 699.960 hàng nhãn, mỗi fold fit 559.968. Digit encoding vẫn fit bên trong outer train. EBM dừng do guard RAM, V6 dùng prediction EBM V4 và prior ML/DL từ CV Phase 1. Điểm Kaggle 0.95017/0.94746, Private cao nhất của nhóm.

**Ví dụ và tự kiểm.** Hàng từng là holdout cũ xuất hiện trong train của 4/5 model của một nhánh full-data. Đánh giá ensemble đó trên chính hàng này có tính độc lập không? **Qua bài** khi vẽ được 20 nguồn XGB và hai phần tái sử dụng, hiểu bộ nhớ là giới hạn của lượt refit EBM. [Mã V6](../../src/training/optimal_v6.py) · [Log](../../experiments/deep_optimization/optimal_v6/research_and_log.md) · [Manifest](../../experiments/deep_optimization/optimal_v6/final_manifest.json)

## O7 · V7, vòng 27 · EBM refit và công thức cuối

**Mục tiêu · 65 phút · P1 · Tiên quyết O6, E2.** Leave-one-out encoding đạt holdout 0.780965, kém digit cũ 0.946455 trong phép đối chiếu của nghiên cứu đó. Capacity screen một fold cho EBM V4 AUC 0.948780, các biến thể giảm bins/tương tác hoặc tăng LR có AUC thấp hơn trên fold đó. Giữ cấu hình V4. Một lượt khởi đầu giữ nhiều ma trận đã chạm guard. Chỉ giữ ma trận test cần thiết, giải phóng biến trung gian, giới hạn một worker và hoàn tất 5 fold EBM. V7 giữ 20 prediction XGB V6 và prior cũ. Kaggle 0.95024/0.94738.

1. Trung bình 5 prediction test cho từng nhánh XGB. Ký hiệu N là numeric extended depth 3, C là combined depth 2, D6 và D3 là nhánh chữ số depth 3.
2. Tính prior P=0.30XGB+0.30Cat+0.35LGB+0.05MLP từ các **xác suất** đã lưu của CV Phase 1. Tính R6=0.50D6+0.30D3+0.20P. Tên R6 chỉ vòng 6 V1. Trong V6/V7, D6 và D3 là các nhánh đã refit.
3. Tính B=0.40N+0.40C+0.20R6. Trước rank, P có trọng số hiệu dụng 0.04, MLP trong P có trọng số hiệu dụng 0.002 ở B. Sau rank không diễn giải tiếp như trọng số xác suất.
4. Rank chuẩn hóa r(s)=rankdata(s, average)/n trên vector test. Score V6=0.80r(B)+0.20r(EBM V4). Score V7 thay thành 0.80r(B)+0.20r(mean test prediction từ 5 EBM V7).

**Ví dụ.** B trên A,B,C là (0.2,0.6,0.4), r(B)=(1/3,1,2/3). EBM cho thứ tự ngược với r(EBM)=(1,1/3,2/3). Score cuối ≈(0.467,0.867,0.667). Trong LOO screen, hàng i dùng (s−yᵢ+30p)/(n−1+30), với fallback p nếu n−1 dưới 20. Khi transform validation dùng mapping từ cả fold train, fallback dưới 20. **Tự kiểm/qua bài.** Tính lại rank blend nếu EBM hòa hai hàng, chỉ đúng thành phần duy nhất đổi giữa hai CSV và phân biệt LOO screen với kết quả V7 đã nộp. [Fit V7](../../src/training/optimal_v7.py) · [Mã LOO](../../src/training/optimal_v7_loo.py) · [Log V7](../../experiments/deep_optimization/optimal_v7/research_and_log.md) · [Finalize V7](../../src/training/optimal_v7_finalize.py) · [Code dựng lại](../../scripts/rebuild_final_submissions.py)
