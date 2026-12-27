# Giai đoạn 9 · Vấn đáp mô phỏng

[Mục lục và lịch](00_STUDY_ROADMAP.md) · [Ngân hàng câu hỏi](09_DEFENSE_QUESTION_BANK.md). Một người đóng vai giảng viên hoặc tự thu âm. Giữ đáp án ở trang khác và mở source sau khi đã trả lời bằng lời.

## Cách chấm và cách chữa

Chấm mỗi lượt trên bốn tiêu chí, mỗi tiêu chí 0–2: hiểu đúng, áp dụng đúng dự án, dẫn đúng nguồn/tập/metric, trả lời câu hỏi tiếp bằng lời của mình. 0 là sai hoặc không giải thích được, 1 là đúng một phần hoặc phải gợi ý, 2 là rõ và tự lập. Mục tiêu trung bình ≥6/8, không có điểm 0 ở tập đánh giá hoặc leakage. Ghi lý do mất điểm và quay lại đúng mã bài. Buổi sau lặp lại bằng ví dụ khác.

## Phiên A · Từ bàn tay tới source · 25 phút

| Thời gian | Giảng viên hỏi | Căn cứ chấm |
|---:|---|---|
| 3 phút | Giới thiệu bài toán, đầu vào, đầu ra và phạm vi. | D1. Frauds hiếm, submission score để xếp hạng. |
| 6 phút | Viết forward cho một neuron, nêu gradient BCE và vai trò Adam. | L1–L2. Vẽ shape 54→128→64→1 và chỉ chỗ sigmoid. |
| 6 phút | Mở trainer và theo dấu một batch rồi theo dấu một checkpoint. | L3. Train/eval, khớp run, bằng chứng epoch chọn. |
| 5 phút | Vì sao chọn LR 0.0005? Điều gì xảy ra khi bật pos_weight? | L4. Cùng holdout, 0.940281, hai mặt của precision/recall. |
| 5 phút | Cùng score nhưng file bị đảo ID. Tìm lỗi ở code nào? | I2. Prediction contract, không ghép theo vị trí trước khi xác minh. |

Bản 15 phút cắt mỗi lượt còn 3 phút. Làm lại phần sai bằng một batch 3 hàng hoặc một cặp CSV ba ID.

## Phiên B · Thiết kế thử nghiệm · 30 phút

| Thời gian | Giảng viên hỏi | Căn cứ chấm |
|---:|---|---|
| 5 phút | Vẽ Phase 1 và lý do vẫn giữ MLP trong Integration. | E2–E3 và L5. Ràng buộc weight dương, ablation hợp lệ. |
| 6 phút | Giải thích digit/precision encoding và tách inner/outer. | D2–D3, O1–O3. Cho một ví dụ key chưa thấy hoặc nhóm singleton. |
| 5 phút | Kể ba thử nghiệm thất bại, mỗi cái vì một lý do khác. | O5/O7. Thiếu dữ liệu do runtime, yếu ở screen, confirm không giữ gain. |
| 8 phút | Vì sao V5 cao hơn holdout mà V6 giữ kiến trúc V4? | O4–O6, C2. Δ, CI, mục tiêu đánh giá, meta leakage. |
| 6 phút | Vẽ nested CV cô lập hoàn toàn phép chọn model. | D2/C2. Inner fit/tune đi trong outer train. |

## Phiên C · Bảo vệ tổng hợp · 25 phút

| Thời gian | Giảng viên hỏi | Căn cứ chấm |
|---:|---|---|
| 3 phút | Tự trình bày toàn bộ, từ dataset tới kết quả cuối. | Nói rõ baseline, hai phase, điểm thắng theo từng bảng Kaggle. |
| 5 phút | Mở `rebuild_final_submissions.py` và giải thích công thức V6/V7. | I3/O7. Prior, R6, B, rank, biến duy nhất thay đổi. |
| 5 phút | Vì sao holdout mất tính độc lập, Private khác Public ra sao? | C1. Không chuyển điểm cũ sang CSV refit; phạm vi 12 submission. |
| 5 phút | So AUC với FP/FN và giải thích một khoảng CI. | C1–C2, D4. Tập, threshold, delta và giới hạn thống kê. |
| 4 phút | Dùng ở ngân hàng được chưa? Nếu nghiên cứu lại, chọn việc gì trước? | C3. Điều kiện availability, time/group, calibration/chi phí, đánh giá độc lập. |
| 3 phút | Đối chiếu một nguồn mâu thuẫn do giảng viên chọn. | C3. Ví dụ one-hot/ordinal hoặc log OOF so với code. |

**Tiêu chí lượt cuối.** Có bài nói 3 phút không đọc báo cáo. Trả lời đúng ba câu bắt buộc về công thức V6/V7, V5/V4 và holdout refit. Mở được code train/predict hoặc rebuild và trace đúng vị trí fit/transform trong 90 giây.
