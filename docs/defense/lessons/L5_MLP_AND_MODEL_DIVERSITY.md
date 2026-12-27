# L5 · MLP đứng riêng và vai trò trong ensemble

[Mục lục](00_INDEX.md) · [Bài trước · L4](L4_MLP_EXPERIMENTS_AND_IMBALANCE.md) · [Bài sau · E1](E1_PHASE1_FEATURE_ENGINEERING.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

MLP đứng riêng thấp hơn XGBoost mở rộng, nhưng ensemble vẫn dùng MLP. Bạn cần phân biệt hai tiêu chí: một model đã làm tốt đến đâu một mình, và các cặp xếp sai của nó có bổ sung cho model khác hay không.

**Tiên quyết.** [L4](L4_MLP_EXPERIMENTS_AND_IMBALANCE.md), [M4](M4_XGBOOST_AND_LIGHTGBM.md), [D4](D4_METRICS_AND_CALIBRATION.md). **Thời lượng ước tính.** 80 phút bắt buộc và 30 phút mở rộng.

## B — Giải thích từ nền tảng

Cây có thể dựng các điều kiện kiểu amount>mốc và IP mismatch, dễ diễn tả hiệu ứng cục bộ. MLP học các phép biến đổi liên tiếp, gặp khó nếu biểu diễn đầu vào, scale và ngân sách fit chưa đủ hoặc tín hiệu thuận với split cây. Đây là các giả thuyết về bài toán. Run MLP và XGB khác cả mô hình lẫn một số feature và tuning, nên bảng kết quả không xác định nguyên nhân riêng.

**Diversity** là phản hồi khác nhau trên cùng hàng. Nếu hai model sai đúng cùng các cặp, blend không có nguồn sửa. Nếu một stream nhỏ xếp đúng một ca mà stream chính bỏ quá thấp, weight nhỏ có thể sửa cặp gần ranh. Nếu stream nhỏ tạo xáo trộn không hữu ích, blend cũng có thể tệ hơn. Đo trên cùng các ID.

## C — Cơ sở toán học

Cho score $s_i=w p_i+(1-w)q_i$. Dấu chênh giữa fraud A và âm B là $w(p_A-p_B)+(1-w)(q_A-q_B)$. Nếu model chính xếp A dưới B 0.04 còn model phụ xếp A trên B 0.65, với w=0.8 ta có $-0.032+0.13=0.098$. Cặp đổi sang đúng. Nếu model phụ chỉ hơn 0.02, chênh tổng vẫn −0.028. Gain phụ thuộc độ lớn chênh và hướng lỗi, không chỉ AUC độc lập của stream phụ.

### Chuyên sâu mở rộng

Hai phép thử loại stream trả lời khác nhau: bỏ MLP và chuẩn hóa ba trọng số còn lại đo tác động của phép bỏ có cấu hình cố định; tối ưu lại trọng số trong tập dùng để chọn đo độ mạnh của ensemble không MLP khi cho phép điều chỉnh công bằng. Đánh giá cả hai trên vùng dữ liệu chưa dùng chọn weight.

## D — Ví dụ thực hành

Giả lập label A,C là fraud, B,D là hợp lệ. Stream cây [0.90,0.62,0.58,0.10], stream MLP [0.10,0.30,0.95,0.50]. Cây đúng 3/4 cặp, MLP đúng 2/4, vì MLP xếp A dưới cả hai âm nhưng C trên cả hai. Blend 80/20 cho [0.74,0.556,0.654,0.18]. A và C đều vượt B,D, AUC=1 trong bảng nhỏ. Không dùng ví dụ này để ước lượng delta của repo.

## E — Liên hệ với project

MLP tốt nhất 0.940281, XGB feature mở rộng 0.943388 trên holdout. Grid Phase 1 cho trọng số MLP dương và chọn 0.05 ở blend đã ghi. Đây là bằng chứng nhóm giữ stream MLP theo search có ràng buộc. Nó chưa đo ablation MLP=0 được tối ưu công bằng. MLP cũng nằm trong prior tái dùng của V6/V7, với 0.05 ở lớp prior trước các blend và rank. [docs/04_MODEL_EVALUATION.md](../../../docs/04_MODEL_EVALUATION.md) · [experiments/comparison/ensemble_selection.json](../../../experiments/comparison/ensemble_selection.json) · [scripts/rebuild_final_submissions.py](../../../scripts/rebuild_final_submissions.py)

## F — Phân tích source code

**Trọng số fixed trong CV ensemble.** Vector đi theo order XGB, CatBoost, LightGBM, MLP. Đây là trọng số dùng trong script CV, không phải quy tắc học gradient. [src/training/final_cv_ensemble.py](../../../src/training/final_cv_ensemble.py)

```python
WEIGHTS = np.array([0.30, 0.30, 0.35, 0.05])
SEED = 42
```

## G — Sai lầm thường gặp

AUC thấp hơn khi đứng riêng chưa chứng minh stream vô ích. AUC cao hơn của blend chưa chứng minh nguyên nhân do MLP nếu thay cùng lúc weight và các base streams. 0.05 ở prior và 0.05 của probability/rank blend cần gọi đúng tầng.

## H — Câu hỏi vấn đáp

**Cơ bản · Diversity nghĩa là gì trong ensemble?**

Các model có thể đúng/sai trên các cặp khác nhau.

*Hỏi tiếp.* Ensemble hai bản sao y hệt có tăng diversity không?

**Hiểu · Vì sao cặp C,B đổi thứ tự ở ví dụ?**

Stream phụ tạo chênh đủ lớn để bù mức âm 0.04 ở cây.

*Hỏi tiếp.* Weight tối thiểu cho stream phụ là bao nhiêu?

**Dự án · Weight 0.05 có chứng minh cần MLP?**

Lựa chọn trong grid trọng số dương nên chưa so với weight 0 công bằng.

*Hỏi tiếp.* Cách thiết kế ablation?

**Phản biện · Nêu một cách tách ảnh hưởng kiến trúc và feature.**

Cho model dùng chung tập feature hợp lệ, giữ fold và phân bổ ngân sách tuning rồi so.

*Hỏi tiếp.* Nếu feature engineering đặc biệt hợp cây thì nêu giới hạn nào?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Tính AUC của MLP trên bốn hàng.
2. Giải −0.04(1−t)+0.65t>0.
3. Chọn nơi tune weight và nơi chấm ablation.

## J — Tổng kết

Ensemble phối hợp lỗi giữa các stream. Kể case giả lập trước, rồi phân biệt lý do dùng MLP và mức độ bằng chứng về đóng góp.

- [ ] Tính được thay đổi thứ hạng một cặp.
- [ ] Biết các điểm MLP và XGB đúng tập.
- [ ] Mô tả được ablation có đối chứng.

## Lời giải phần I

1. C thắng hai cặp, A thắng 0, AUC=2/4.
2. 0.69t>0.04, t>0.05797.
3. Tune trong train/CV nội bộ, so trên outer holdout không tham gia tối ưu. Giữ các model và ID nhất quán.

[Tiếp tục E1](E1_PHASE1_FEATURE_ENGINEERING.md)
