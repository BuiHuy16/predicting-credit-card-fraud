# Checklist tự theo dõi

[Mục lục và lịch học](00_STUDY_ROADMAP.md). Chấm từng hàng: 0 chưa giải thích được, 1 cần tài liệu hoặc gợi ý, 2 tự giải thích và qua bài tập, 3 xử lý được phản ví dụ và chỉ đúng nguồn. Đánh dấu khi đạt ít nhất 2. Chủ đề P1 trong lịch nên đạt 3 trước buổi mô phỏng cuối.

| Bài | Chuẩn cần đạt | Điểm / lần học lại |
|---|---|---|
| F1 | Tính logit, gradient và shape | |
| F2 | Tách loss, metric và xác suất | |
| F3 | Nói generalization và đọc gap | |
| D1 | Kể schema, nghiệp vụ, EDA và giới hạn | |
| D2 | Vẽ holdout, inner/outer, đường rò nhãn | |
| D3 | Tính smoothing, scaling và weight | |
| D4 | Tính AUC, AP, FP/FN khi đổi ngưỡng | |
| M1 | Diễn giải Logistic, odds, L2 | |
| M2 | Tính split và giải thích bagging | |
| M3 | Tính negative gradient và kể boosting | |
| M4 | So XGBoost, LightGBM và tham số | |
| M5 | Phân biệt ordered statistics lý thuyết và pipeline | |
| L1 | Vẽ MLP 52/54→128→64→1 | |
| L2 | Tính một lượt BCE/backprop, nói Adam | |
| L3 | Trace epoch, learning curve, checkpoint | |
| L4 | Giải thích 5 run, LR và weighting | |
| L5 | Lập luận về MLP đơn và diversity | |
| E1 | Trace feature và nguồn thống kê | |
| E2 | Tính probability/rank blend, hiểu grid | |
| E3 | Vẽ OOF matrix, CV và meta-learner | |
| O1 | Kể vòng 1–6 và digit TE | |
| O2 | Kể vòng 7–9 và 40/40/20 | |
| O3 | Kể vòng 10–13, residual/precision | |
| O4 | Kể vòng 14–17, EBM và blend | |
| O5 | Kể vòng 18–25, stack, thất bại và CI | |
| O6 | Kể vòng 26 và phần dùng lại | |
| O7 | Kể vòng 27, RAM và công thức cuối | |
| I1 | Mở code và trace data → train → metric | |
| I2 | Trace predict → validate ID → CSV | |
| I3 | Giải thích bundle, hash và giới hạn | |
| C1 | Đọc đúng bốn vùng điểm và FP/FN | |
| C2 | Vẽ indirect leakage, bootstrap và nested CV | |
| C3 | Phản biện khả năng áp dụng và đối chiếu nguồn | |

## Lượt tự kiểm cuối

- [ ] Nói 3 phút về toàn dự án khi không có slide hay câu trả lời mẫu.
- [ ] Tự tính logit, BCE và dấu gradient; chỉ đúng đoạn source train, validate, predict.
- [ ] Vẽ lại mối quan hệ digit6/digit3, V2, V4, V6/V7 và prior ML/DL.
- [ ] Nêu đúng V6 Private, V7 Public, lý do không có holdout độc lập và vì sao V5 không quyết định cấu trúc refit.
- [ ] Chọn một nhận định chưa có bằng chứng nhân quả, diễn đạt lại thành kết luận có giới hạn.
- [ ] Ghi ít nhất ba câu từng trả lời sai, làm lại không cần nhìn tài liệu và tự đặt một câu hỏi tiếp.
- [ ] Hoàn thành phiên C theo bảng chấm. [Kịch bản và điểm đạt](10_MOCK_DEFENSE.md)
