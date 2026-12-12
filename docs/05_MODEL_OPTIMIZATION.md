# Nghiên cứu và cải tiến mô hình

Sau giai đoạn EDA, ML, DL và ensemble cơ sở, nhóm thử các hướng cải tiến qua 27 vòng, được đóng gói thành Optimal V1–V7. Mỗi phiên bản có `research_and_log.md`, `config.yaml` và manifest trong `experiments/deep_optimization/optimal_v*/`. Các tệp này là lịch sử thực nghiệm gốc; bảng dưới đây chỉ tóm tắt quyết định. OOF là dự đoán trên fold không dùng để fit mô hình tương ứng; holdout là tập 20% cố định. Điểm Public/Private là hai tập test ẩn do Kaggle chấm, không thể thay thế cho OOF hoặc holdout.

## V1: cây nông và tín hiệu chữ số

Sau ensemble cơ sở, nhóm thử XGBoost/LightGBM cây nông, kết hợp prior ML/DL và các đặc trưng số/chữ số qua các vòng 1–6 trong `src/training/optimal_v1.py`. Các thử nghiệm sơ bộ với 3-fold dùng để sàng lọc; ứng viên cuối được xác nhận trên 5 fold. Round 6 đạt OOF ROC-AUC **0,948943** và holdout **0,945997**. Các screen trung gian không phải kết quả của submission cuối; log V1 giữ lý do loại từng nhánh.

`digit_keys()` và `digit_target_features()` trong `optimal_v1.py` tách các chữ số từ `amount_usd`, `velocity_score`, `merchant_risk_score` để tạo khóa nhóm, rồi mã hóa bằng tỷ lệ fraud làm mượt. Với khóa `k`, công thức là `TE(k) = (sₖ + 30p)/(nₖ + 30)`, trong đó `sₖ` là số fraud, `nₖ` là số hàng mang khóa và `p` là tỷ lệ fraud của phần train đang fit. Inner `StratifiedKFold(5, shuffle=True, random_state=42)` tạo giá trị cho hàng train từ bốn fold còn lại; outer validation/test dùng mapping học trên toàn outer train. Khóa chưa thấy nhận `p`. Đây là **Digit Target Encoding**; hệ số 30 và cách chia fold lấy từ source, không phải siêu tham số suy ra từ điểm Kaggle.

## V2: mở rộng numeric và blend XGBoost

Vòng 7 kiểm tra tín hiệu feature; vòng 8 thử XGBoost độ sâu khác nhau với numeric mở rộng và đặc trưng kết hợp. Blend 50/50 ở screen 3-fold đạt OOF **0,949429**, là tín hiệu để chạy xác nhận chứ không phải kết quả 5-fold. Vòng 9 chọn `0,4 × numeric depth 3 + 0,4 × combined depth 2 + 0,2 × round 6` theo OOF và điều kiện holdout trong `src/training/optimal_v2.py`. Ứng viên đó đạt OOF **0,949599**, holdout **0,946724**. LightGBM không đóng góp đủ trong screen; CatBoost không được refit ở vòng này.

## V3: residual và nhánh precision

Phân tích residual vòng 10 gợi ý một nhánh cây tập trung vào lỗi còn lại. Các thử nghiệm sơ bộ với 3-fold ở vòng 11–12 được xác nhận bằng 5 fold chung ở vòng 13. `src/training/optimal_v3.py` chọn rank blend `0,8 × V2 + 0,2 × precision branch`. OOF đạt **0,949737**, holdout **0,946788**: cao hơn V2 lần lượt **0,000138** và **0,000064**. Chênh lệch holdout nhỏ; các nhánh seed khác và CatBoost/LightGBM không được chọn vì đóng góp blend kém hơn.

Nhánh **Precision Encoding** trong `optimal_v3.py` mở rộng khóa digit bằng chữ số hàng phần mười, hàng đơn vị và các chữ số đầu của `merchant_risk_score`/`velocity_score`, chữ số hàng đơn vị của phần đô la trong `amount_usd`, cùng khóa ghép với `auth_method`. Hàm `encode(..., "precision")` áp dụng cùng `TE(k) = (sₖ + 30p)/(nₖ + 30)` trên inner 5-fold để tránh dùng nhãn của hàng được mã hóa; `model_config("xgb_precision")` đưa các feature `digit_te_*` này vào XGBoost depth 3. Tên “precision” ở đây chỉ biến thể feature được thử, không phải metric Precision của classifier.

## V4: mô hình bổ sung cho blend

`src/training/optimal_v4.py` thử EBM (mô hình cộng có tương tác giới hạn), Logistic Regression với digit encoding và MLP có Target Encoding theo fold. Mục tiêu là thêm tín hiệu khác với XGBoost V2. Blend được chọn là `0,8 × rank(V2) + 0,2 × rank(EBM)`; OOF **0,949976**, holdout **0,946940**, cả 5 fold có delta ROC-AUC dương so với V2 theo manifest. Đây là kết quả nội bộ của blend V4; không có nghĩa mọi nhánh Logistic/MLP đều cải thiện. `final_manifest.json` và `metrics.json` lưu đầy đủ các ứng viên.

EBM biểu diễn log-odds theo dạng cộng `logit(p) = β₀ + Σfⱼ(xⱼ) + Σfⱼₖ(xⱼ,xₖ)` cho một số cặp tương tác được chọn. `optimal_v4.py` dùng `ExplainableBoostingClassifier` từ `interpret`, đánh dấu feature số là continuous, categorical/boolean là nominal; config V4 đặt `max_bins=128`, `max_interaction_bins=32`, `interactions=8`, `outer_bags=2`, `learning_rate=0.03`, `max_rounds=3000`, early stopping 75 vòng và `validation_size=0.15`. Đây là cấu hình EBM được blend với V2; V6 dùng lại EBM V4 vì refit EBM dừng do giới hạn RAM, còn V7 refit cấu hình EBM này trên full data.

## V5: nhiều hướng thử nhưng gain chưa chắc chắn

Vòng 18–25 thử RealMLP, logit stacking, thay meta fold, residual audit, xRFM và LightGBM `linear_tree` trong các module `optimal_v5*`. Một số thử nghiệm sơ bộ yếu hoặc thiếu ổn định; quyết định ban đầu là không xuất submission mới. V5 sau đó được tạo từ prediction stack vòng 19 đã lưu, không fit lại mô hình. Theo `round19_stack_metrics.json`, stack Logistic Regression (`C=0.1`) trên standardized logits của V2, EBM V4, Logistic V4 và MLP V4 đạt OOF ROC-AUC **0,950294**, OOF AP **0,528467**, holdout ROC-AUC **0,947018** và holdout AP **0,513555**. So với blend V4 trong cùng file, holdout ROC-AUC tăng khoảng **0,000079**, nhưng khoảng bootstrap 95% **[−0,000134; 0,000369]** chứa 0. Vì vậy kết quả này chưa đủ chứng cứ cho cải thiện thật; cross-fitted meta prediction cũng không thay thế Nested CV của toàn bộ quá trình chọn mô hình.

## V6: refit XGBoost và giữ EBM cũ

`src/training/optimal_v6.py` fit bốn nhánh XGBoost trên full data theo 5 fold để lấy trung bình test prediction. EBM refit dừng bởi RAM guard nên V6 dùng dự đoán EBM V4 đã lưu; prior ML/DL cũng được giữ nguyên. Đây là **partial refit**, không phải toàn bộ hệ thống được train lại. Không có ROC-AUC/PR-AUC holdout mới cho chính submission V6, vì holdout cũ đã nằm trong dữ liệu dùng để refit XGBoost.

## V7: EBM full-data

`src/training/optimal_v7_loo.py` kiểm tra giả thuyết Leave-One-Out encoding; `optimal_v7_ebm_screen.py` thử cấu hình EBM. Cấu hình EBM V4 đã được chọn theo giao thức cũ được giữ để refit; thay đổi cách giữ ma trận trong bộ nhớ giúp hoàn tất 5 fold EBM full-data trong `optimal_v7.py`. `optimal_v7_finalize.py` tái sử dụng XGBoost V6 và prior ML/DL đã lưu. V7 không có OOF/holdout mới độc lập; các thử nghiệm sơ bộ không chứng minh hiệu quả của tổ hợp cuối sau refit.

## Đối chiếu kết quả nội bộ và công thức cuối

| Ứng viên | OOF ROC-AUC | OOF AP | Holdout ROC-AUC | Holdout AP | Nguồn |
|---|---:|---:|---:|---:|---|
| V1 round 6 | 0,948943 | 0,522384 | 0,945997 | 0,508393 | V2 manifest, baseline `round6` |
| V2 | 0,949599 | 0,525124 | 0,946724 | 0,509922 | V2 `final_manifest.json` |
| V3 | 0,949737 | 0,525692 | 0,946788 | 0,510320 | V3 `final_manifest.json` |
| V4 | 0,949976 | 0,526992 | 0,946940 | 0,511701 | V4 `final_manifest.json`, `rank_v2_80_ebm_20` |
| V5 stack | 0,950294 | 0,528467 | 0,947018 | 0,513555 | `round19_stack_metrics.json`; gain chưa chắc chắn |
| V6/V7 full-data | — | — | — | — | Không áp dụng holdout cũ cho submission sau refit |

Trong `optimal_v6.py` và `optimal_v7_finalize.py`, đặt `P = 0,30 XGB + 0,30 CatBoost + 0,35 LightGBM + 0,05 MLP` từ prior đã lưu; `R6 = 0,50 digit6 + 0,30 digit3 + 0,20 P`; `V2 = 0,40 numeric + 0,40 combined + 0,20 R6`; `final = 0,80 rank(V2) + 0,20 rank(EBM)`. Mỗi nhánh XGBoost/EBM lấy trung bình prediction test qua 5 fold trước khi pha trộn. `rank` trong hai finalize script dùng `scipy.stats.rankdata(..., method="average") / n`; công thức này khác chuẩn hóa `(rank−1)/(n−1)` của ensemble cơ sở. V6 lấy EBM V4; V7 lấy EBM full-data V7. Output là score trong `[0,1]`, không mặc nhiên là xác suất đã hiệu chuẩn.

Các điểm Kaggle cho thấy V6 có **Private ROC-AUC cao nhất 0,94746**, còn V7 có **Public ROC-AUC cao nhất 0,95024** trong 12 submission được ghi nhận. V7 cao hơn V6 0,00007 trên Public nhưng thấp hơn 0,00008 trên Private. Không thể kết luận V7 tốt hơn V6 nói chung từ chênh lệch nhỏ này. Xem [06_KAGGLE_RESULTS.md](06_KAGGLE_RESULTS.md) để đối chiếu đủ 12 điểm và ảnh; [07_REPRODUCIBILITY.md](07_REPRODUCIBILITY.md) mô tả cách dựng lại hai CSV cuối từ artifact.

Source thực nghiệm nằm tại `src/training/optimal_v1.py` đến `optimal_v7.py` và các module phụ trợ `optimal_v5*`, `optimal_v7_ebm_screen.py`, `optimal_v7_loo.py`. V6 còn import hàm từ V1–V3, V7 dùng encoding từ V3; các module lịch sử vẫn là dependency. Việc dùng lại holdout qua nhiều vòng có thể làm ước lượng nội bộ lạc quan; Public cũng từng được quan sát trong quá trình nghiên cứu. Private được báo cáo như kết quả cuộc thi, không phải tập để tiếp tục chọn siêu tham số.
