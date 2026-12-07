# Tổng kết thực nghiệm cuối cùng — S6E11

**Trạng thái:** tổng hợp trên `feature/finalization` sau vòng 27. Bảng chi tiết từng vòng ở [`final_results.csv`](../experiments/comparison/final_results.csv). Nguồn là `config.yaml`, `final_manifest.json`, các metrics JSON và `research_and_log.md` trong `experiments/deep_optimization/optimal_v1` đến `optimal_v7`; [roadmap](../roadmap.md) mô tả giao thức ban đầu. Không có lần train hay đánh giá mới trong lần tổng hợp này.

## Cách đọc số liệu

- **OOF**: dự đoán ngoài fold trên phần train của giao thức cũ. Các màn 3 fold và 5 fold có cấu hình/split khác nhau; không so sánh như cùng một phép đo.
- **Holdout**: tập validation cố định của giao thức cũ. Nó đã được xem qua nhiều vòng, nên chênh lệch rất nhỏ có thể bị thiên lệch chọn mô hình.
- **Public/Private**: ROC-AUC do Kaggle chấm trên hai phần test khác nhau, tách biệt với OOF và holdout nội bộ. Bảng 12 submission dưới đây dùng các điểm do người dùng cung cấp, đã đối chiếu với ảnh chụp Kaggle Submissions lưu trong repo và liên kết theo từng dòng. Không suy diễn thứ hạng hoặc tính hợp lệ của thành tích thi đấu từ các điểm này.
- V6/V7 refit trên toàn bộ 699.960 hàng có nhãn. Holdout cũ nằm trong dữ liệu huấn luyện, do đó **không có ROC-AUC/PR-AUC nội bộ hợp lệ cho bản V6/V7 cuối**.

## Thuật toán và diễn tiến

Trước các vòng Optimal, pipeline ML/DL của repo đã chạy Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost và PyTorch MLP trên shared validation; [`03_MODEL_COMPARISON.md`](03_MODEL_COMPARISON.md) và `experiments/ml/`, `experiments/dl/` giữ kết quả nền. Các vòng Optimal dưới đây tái dùng prior ML/DL đó, rồi thử thêm EBM, RealMLP, xRFM, LightGBM linear-tree và logistic stacking. Không có mô hình dùng dữ liệu ngoài trong pipeline V7.

| Vòng | Thuật toán / thay đổi chính | Kết luận có căn cứ |
|---|---|---|
| 1–4 | LightGBM độ sâu thấp, raw/domain/cents/ratio; CatBoost native; XGBoost nông | Blend LightGBM raw và XGBoost depth 3 cải thiện holdout từ 0.944001 (vòng 2) lên 0.944460 (vòng 3). Domain/cents/ratio và CatBoost không thêm đủ lợi ích trong so sánh tương ứng; XGBoost depth 2 không vượt blend vòng 3 ở màn 3 fold. |
| 5–6 | Digit target encoding với 5 inner folds, mở rộng khóa số; ensemble xác suất XGBoost + prior ML/DL | Vòng 6 đạt OOF 0.948943, holdout 0.945997; tăng so với vòng 5 (holdout 0.945064). |
| 7–9 | Audit đơn biến; thêm CVV retry, tuổi, số giao dịch 24 giờ, dispute và tương tác digit; XGBoost depth 2/3 | Blend 40% numeric extended + 40% combined + 20% vòng 6 đạt OOF 0.949599, holdout 0.946724. LightGBM và CatBoost yếu hơn trong màn so sánh; XGBoost depth 4 thấp hơn. |
| 10–13 | Audit residual, precision digit × authentication; XGBoost nhiều seed; probability/rank blend | Rank blend 80% V2 + 20% precision đạt OOF 0.949737, holdout 0.946788, 5/5 fold tăng. Mức tăng holdout chỉ 0.000064. |
| 14–17 | EBM với 8 tương tác; Logistic Regression; MLP; tích hợp V2 | EBM riêng đạt OOF 0.950001, holdout 0.946944. Blend rank 80% V2 + 20% EBM đạt OOF 0.949976, holdout 0.946940 và tăng 5/5 fold so với V2. Logistic và MLP riêng thấp hơn. |
| 18–25 | RealMLP, cross-fitted logistic stack, meta-fold khác, residual audit, xRFM, LightGBM linear-tree | Stack vòng 19: OOF 0.950294, holdout 0.947018; holdout tăng 0.000079 so với V4, CI bootstrap 95% [-0.000134, 0.000369] đi qua 0. V5 được xuất sau yêu cầu người dùng. RealMLP và linear-tree raw thấp hơn V4 cùng fold; xRFM không có dự đoán hợp lệ nên bất định. Linear-tree có digit encoding tăng ở màn 3 fold nhưng xác nhận 5 fold mất 0.000040 holdout. |
| 26 | Refit bốn nhánh XGBoost trên full data, giữ EBM V4 và ML/DL cũ | Tạo V6; EBM refit bị RAM guard dừng nên đây là partial refit. Không chấm holdout cũ. |
| 27 | Giữ cấu hình EBM V4, refit 5 fold EBM full data, tái dùng XGBoost V6 và prior ML/DL | Tạo V7; màn leave-one-out encoding yếu hơn rõ rệt nên loại, ba biến thể EBM trên fold 0 không vượt cấu hình V4. V7 vẫn là partial refit vì prior ML/DL được giữ nguyên. |

## Kết quả Kaggle của 12 submission

| Model / submission | Public ROC-AUC | Private ROC-AUC | Chênh Private so với MLP | Minh chứng |
|---|---:|---:|---:|---|
| MLP | 0.94320 | 0.93858 | 0 | [Ảnh](evidences/kaggle%20screenshot%20submissions/submission_dl_tuned_v2_trial.png) |
| XGBoost | 0.94603 | 0.94246 | +0.00388 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_xgboost_20261130.png) |
| ML/DL Ensemble | 0.94678 | 0.94290 | +0.00432 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_ml_dl_ensemble.png) |
| Optimized Rank Ensemble | 0.94658 | 0.94245 | +0.00387 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimized.png) |
| CV Ensemble | 0.94638 | 0.94242 | +0.00384 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_cv_ensemble.png) |
| Optimal V1 — `final_submission_optimal_v1_round6.csv` | 0.94951 | 0.94619 | +0.00761 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v1_round6.png) |
| Optimal V2 — `final_submission_optimal_v2.csv` | 0.94970 | 0.94702 | +0.00844 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v2.png) |
| Optimal V3 — `final_submission_optimal_v3.csv` | 0.94957 | 0.94710 | +0.00852 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v3.png) |
| Optimal V4 — `final_submission_optimal_v4.csv` | 0.94978 | 0.94718 | +0.00860 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v4.png) |
| Optimal V5 — `final_submission_optimal_v5.csv` | 0.94976 | 0.94723 | +0.00865 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v5.png) |
| **Optimal V6** — `final_submission_optimal_v6.csv` | 0.95017 | **0.94746** | **+0.00888** | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v6.png) |
| **Optimal V7** — `final_submission_optimal_v7.csv` | **0.95024** | 0.94738 | +0.00880 | [Ảnh](evidences/kaggle%20screenshot%20submissions/final_submission_optimal_v7.png) |

Nguồn điểm: bảng do người dùng cung cấp, đã đối chiếu ảnh chụp Kaggle Submissions. Các log/manifest cũ ghi trạng thái **tại lúc tạo CSV** và không chứa các Private Score công bố sau đó. Những CSV vòng 2, 3, 5 của V1 là bản trung gian, không nằm trong 12 submission ở bảng trên; metric nội bộ của chúng vẫn nằm trong ledger 27 vòng. Không dùng Public/Private thay cho OOF hoặc holdout.

**V7 có Public ROC-AUC cao nhất (0.95024) và là pipeline kỹ thuật mới nhất. V6 có Private ROC-AUC cao nhất (0.94746).** So với V6, V7 tăng Public **0.00007** nhưng giảm Private **0.00008**; khoảng cách Public − Private tăng từ 0.00271 lên 0.00286. Kết quả này mô tả hai phép chấm quan sát được, không xác định nguyên nhân. Private ROC-AUC tăng liên tục qua V1 → V2 → V3 → V4 → V5 → V6 (0.94619 → 0.94702 → 0.94710 → 0.94718 → 0.94723 → 0.94746), rồi giảm ở V7. So với MLP baseline, V6 tăng **0.00697 Public / 0.00888 Private**, V7 tăng **0.00704 Public / 0.00880 Private**.

## Ensemble Optimal V7

Mỗi nhánh mới có **5 fold test prediction**, lấy trung bình theo fold trước khi trộn. Gọi `N` = XGBoost numeric extended depth 3, `C` = XGBoost combined depth 2, `D6` và `D3` = hai nhánh digit XGBoost depth 3, `P` = prior ML/DL, `E` = EBM. Theo [`optimal_v7_finalize.py`](../src/training/optimal_v7_finalize.py) và manifest:

```text
P  = 0.30 XGBoost_prior + 0.30 CatBoost_prior + 0.35 LightGBM_prior + 0.05 MLP_prior
R6 = 0.50 D6 + 0.30 D3 + 0.20 P
V2 = 0.40 N + 0.40 C + 0.20 R6
V7 = 0.80 percentile_rank(V2) + 0.20 percentile_rank(E)
```

Trọng số xác suất **bên trong V2** sau khai triển: N 40%, C 40%, D6 10%, D3 6%, prior XGBoost 1.2%, CatBoost 1.2%, LightGBM 1.4%, MLP 0.2%. Prior ML/DL tổng 4% trong V2. Lớp cuối là **rank blend**, vì vậy không thể nhân các tỷ lệ này với 0.8 để diễn giải thành đóng góp tuyến tính vào xác suất cuối. EBM có trọng số rank 20%, V2 có trọng số rank 80%. V7 dùng XGBoost V6 full data và EBM V7 full data; prior ML/DL vẫn là prediction đã đóng băng.

## Bảo toàn khả năng tái lập V6 và V7

Giữ nguyên source, config, metrics, research logs, manifests gốc và submission của **cả V6 và V7**. V6 cần các fold XGBoost V6, prediction EBM V4 đã đóng băng và `aggregate_predictions.npz` của prior ML/DL theo `optimal_v6/final_manifest.json`. V7 cần 31 đầu vào liệt kê dưới đây. Các artifact nhị phân và hai CSV cuối bị Git ignore; task finalization tiếp theo phải bàn giao hoặc lưu trữ riêng kèm checksum, đồng thời giữ ánh xạ đúng từ mỗi submission đến manifest của nó. Không thay thế V6 bằng V7 chỉ vì Public Score cao hơn.

## Bàn giao artifact để dựng lại CSV V7

31 đầu vào của [`final_manifest.json`](../experiments/deep_optimization/optimal_v7/final_manifest.json) đều hiện diện trong workspace và đã khớp SHA-256. Các file này bị Git ignore; phải bàn giao riêng. Bảng dung lượng dùng byte, checksum là SHA-256. File CSV V7 là **đầu ra** riêng (`outputs/submissions/final_submission_optimal_v7.csv`, SHA-256 `2213137e2765ed9cc11b18125e2c41cdadaf4fcf7e240db86f57161f19f1f79e`), không nằm trong 31 đầu vào.

| # | Đường dẫn | Byte | SHA-256 |
|---:|---|---:|---|
| 1 | `experiments/deep_optimization/optimal_v6/round26_numeric_extended_xgb_d3_fold0.npz` | 1,568,027 | `0b5c68a973d71929ff4324fd8bc8d8dd4f7fbe9fa8e46fe1f3ffc42977540469` |
| 2 | `experiments/deep_optimization/optimal_v6/round26_numeric_extended_xgb_d3_fold1.npz` | 1,568,411 | `7d24f7d75928dc497c5099fc3252415284236a9c55e4d6e29a43de04ad841291` |
| 3 | `experiments/deep_optimization/optimal_v6/round26_numeric_extended_xgb_d3_fold2.npz` | 1,568,653 | `ab6a74d60c8c83b30bf8339516d8c4eeb611988991b13ed770dcd2e88dfbeeb7` |
| 4 | `experiments/deep_optimization/optimal_v6/round26_numeric_extended_xgb_d3_fold3.npz` | 1,567,751 | `66e9aae8507c92d58f5350f08683541ef9e1146bff3fada6448993a3ab5c4470` |
| 5 | `experiments/deep_optimization/optimal_v6/round26_numeric_extended_xgb_d3_fold4.npz` | 1,568,655 | `9b8c5e010588ccc224befe5b043407f9782483e1542793b140c5e17596d4ff80` |
| 6 | `experiments/deep_optimization/optimal_v6/round26_combined_xgb_d2_fold0.npz` | 1,567,258 | `566c917528427991079886e466bc36da85ff4f56df159f81d4d0d0ee71b2abec` |
| 7 | `experiments/deep_optimization/optimal_v6/round26_combined_xgb_d2_fold1.npz` | 1,567,516 | `400d6df2269177f4254fef72878127022a14849cc44fd92138c4c47212a3e9b4` |
| 8 | `experiments/deep_optimization/optimal_v6/round26_combined_xgb_d2_fold2.npz` | 1,567,397 | `2eced91dd5bd9484af031f3716dc0d4b8111dec528b4d1a72cb0ea6665b2aace` |
| 9 | `experiments/deep_optimization/optimal_v6/round26_combined_xgb_d2_fold3.npz` | 1,566,656 | `9062dedf8231b29f5e6d6aba361c243102d98b821fe65c67d5a678845525609a` |
| 10 | `experiments/deep_optimization/optimal_v6/round26_combined_xgb_d2_fold4.npz` | 1,567,590 | `b52f427a9ed72bcb7409c125a7613dff04369307bb34a767fc9f74fcdd670252` |
| 11 | `experiments/deep_optimization/optimal_v6/round26_digit6_xgb_d3_fold0.npz` | 1,566,901 | `8680320a63bbbce156eec2eee342be5975cdcd2397366f1147418aeb2a4a67b8` |
| 12 | `experiments/deep_optimization/optimal_v6/round26_digit6_xgb_d3_fold1.npz` | 1,567,731 | `55344a2f2466f3b1e3cdb145147157a93f3a365e85e39e99926f05f88ef716c9` |
| 13 | `experiments/deep_optimization/optimal_v6/round26_digit6_xgb_d3_fold2.npz` | 1,567,418 | `3688380a087aa5697c1cb620fadb4d520e0cce6cc4542c39f08134c1b43768d0` |
| 14 | `experiments/deep_optimization/optimal_v6/round26_digit6_xgb_d3_fold3.npz` | 1,567,433 | `efd125ef844cccccbe30f4d8f80f5f3dcb8ab1628d3903b7201196c3191e833c` |
| 15 | `experiments/deep_optimization/optimal_v6/round26_digit6_xgb_d3_fold4.npz` | 1,568,209 | `e0a490d7ae86f354af4cb1750656cc77babfd0ee3f648c5daefeb96a95aefb6e` |
| 16 | `experiments/deep_optimization/optimal_v6/round26_digit3_xgb_d3_fold0.npz` | 1,567,412 | `d0672dc9ebef48f5a64cca9916ff0a19918daf5c68a01e5633f9cf0f77ec60ac` |
| 17 | `experiments/deep_optimization/optimal_v6/round26_digit3_xgb_d3_fold1.npz` | 1,567,848 | `346d078bfe9e819339bea9b667d097195b149a9692fa42671da9e0f4504f8a60` |
| 18 | `experiments/deep_optimization/optimal_v6/round26_digit3_xgb_d3_fold2.npz` | 1,567,905 | `079817bc97d90efd8777af2690db575c9af8e251e431ec1edeb683b487755b62` |
| 19 | `experiments/deep_optimization/optimal_v6/round26_digit3_xgb_d3_fold3.npz` | 1,567,798 | `d534aeffee5780b0a920dd5c166d35c7b3e6be0596d2c50c78328648d8a3c8fc` |
| 20 | `experiments/deep_optimization/optimal_v6/round26_digit3_xgb_d3_fold4.npz` | 1,568,265 | `60c6006854df28927b849cf3eec101d23d9b90c1b1e6705536998035c3cb088b` |
| 21 | `experiments/deep_optimization/optimal_v7/ebm_fold0.npz` | 2,735,519 | `88f2d2e88f839119548aa8946bc2e844973981b3cc0d3167b74fba3b48efa922` |
| 22 | `experiments/deep_optimization/optimal_v7/ebm_fold0.joblib` | 338,281 | `b9efaae9d6370f88ce2a6bff493309a9db146305a336ed9d9dd76b61475720f8` |
| 23 | `experiments/deep_optimization/optimal_v7/ebm_fold1.npz` | 2,734,512 | `ff27a3c7fea0964beca0b65187d6f94e951ee56abc1d961df41e01a26f46137b` |
| 24 | `experiments/deep_optimization/optimal_v7/ebm_fold1.joblib` | 335,972 | `ab2330954a2d144edef937270460671432f2dc8df09e627ffd1683d869ef995c` |
| 25 | `experiments/deep_optimization/optimal_v7/ebm_fold2.npz` | 2,735,808 | `a820d94bb4f86ca975d50101e56722e8f7f2dbdf4a911556c37fa08c1e53142e` |
| 26 | `experiments/deep_optimization/optimal_v7/ebm_fold2.joblib` | 337,419 | `cef396f38bdd9c031ae3681f99db45ac9826fbb51cfe245a54d92137afe7d942` |
| 27 | `experiments/deep_optimization/optimal_v7/ebm_fold3.npz` | 2,734,332 | `caf1bc66d69295ffd408edbfade5eacc58875ff537533c727e815e57e627a0fb` |
| 28 | `experiments/deep_optimization/optimal_v7/ebm_fold3.joblib` | 338,275 | `f1d5588a0a39445c2f0399a9a1e2691b24033b524d91d0e8939f1260ffb74e07` |
| 29 | `experiments/deep_optimization/optimal_v7/ebm_fold4.npz` | 2,734,577 | `7638ed875ff2e3145c1eaabb3199310e40b42ea4a0e3447d9d21ecabbe7277a8` |
| 30 | `experiments/deep_optimization/optimal_v7/ebm_fold4.joblib` | 338,432 | `4131754a0ed8ea278a1c3b38feba33327052933a530824eb202074fce1d24245` |
| 31 | `experiments/comparison/final_cv_ensemble_seed42/aggregate_predictions.npz` | 27,182,665 | `b28b84f4b6e8419d5c8627e3f64280e0f0e26cdb585d5c68431d76b4d18c011a` |

## Đối chiếu hash V7

`config.yaml` và `research_and_log.md` trong worktree dùng CRLF (lần lượt 32 và 64 cặp CRLF); blob Git dùng LF. Sau chuẩn hóa CRLF → LF, hai bản **trùng byte**, và SHA-256 của blob Git khớp manifest (`636d7b36…` và `d569158b…`). Đây là đổi newline khi checkout, không phải thay đổi cấu hình hay pipeline dự đoán. **Không sửa hash manifest**; nếu kiểm chứng từ worktree Windows cần chuẩn hóa newline hoặc đối chiếu blob Git. Cả 31 checksum artifact và checksum CSV V7 khớp bản local; `metrics.json` cũng khớp hash manifest.
