# O6 · V6 · Full-data refit từng thành phần

[Mục lục](00_INDEX.md) · [Bài trước · O5](O5_V5_STACKING_AND_STABILITY.md) · [Bài sau · O7](O7_V7_EBM_AND_FINAL_FORMULA.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Sau khi chọn kiến trúc, nhóm muốn tận dụng thêm dữ liệu có nhãn cho submission cuối. V6 cho thấy sự khác biệt giữa refit để predict test và thực nghiệm để đánh giá; hai loại hoạt động dùng dữ liệu theo mục đích khác nhau.

**Tiên quyết.** [O4](O4_V4_EXPLAINABLE_BOOSTING_MACHINE.md), [O5](O5_V5_STACKING_AND_STABILITY.md), [D2](D2_SPLITTING_CV_AND_LEAKAGE.md). **Thời lượng ước tính.** 90 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

**Full-data cross-validation refit** dùng toàn bộ file train có nhãn làm nguồn cho outer folds. Một model của một fold học phần còn lại của fold đó, chứ không học đủ mọi hàng. Tập hợp năm mô hình đã dùng mọi hàng qua các lượt. Test ẩn nhận mean của năm prediction. Điều này tận dụng các hàng holdout cũ, đổi lại tập ấy không thể làm phép kiểm độc lập cho toàn ensemble refit.

V6 đã chạy xong bốn nhánh số của XGB, còn EBM không hoàn thành khi RAM tăng. Nhóm giữ EBM V4 và prior ML/DL đóng băng. **Partial refit** mô tả đúng hệ thống: các nhánh XGB refit qua toàn bộ nguồn train, còn các stream kèm theo vẫn từ artifacts cũ.

## C — Cơ sở toán học

Với N=699.960 và 5 fold đều kích thước 139.992, mỗi fold dùng 699.960−139.992=559.968 hàng fit. Bốn nhánh nhân năm tạo 20 lượt fit. Một ID H ở holdout cũ rơi vào một fold ngoài, có mặt trong train của bốn model khác trong mỗi nhánh. Muốn biến score của H thành OOF mới, chỉ lấy prediction model chưa thấy H. Nhưng CSV cuối dùng mean năm model cho test và giữ các stream cũ, nên cấu hình evaluand khác, repo không báo số holdout độc lập cho artifact này.

Với test row T, nếu một nhánh cho p=[0.10,0.20,0.30,0.40,0.50], mean 0.30. Giữ vector mean của từng nhánh. O7 tính tiếp R6, V2 và cuối cùng rank blend với EBM.

### Chuyên sâu mở rộng

RAM hệ thống là tỷ lệ tổng RAM được dùng bởi cả hệ thống, RSS là phần bộ nhớ resident của tiến trình. V6 đặt guard khoảng 85% RAM hệ thống và RSS 6 GiB. Chạm một điều kiện đủ dừng; process có thể chưa dùng 6 GiB mà hệ thống đã vượt 85%. Đây là giới hạn tài nguyên của run, chưa đánh giá hiệu quả EBM.

## D — Ví dụ thực hành

Giả lập full data A,B,C,D,H với H là holdout cũ và năm fold, một hàng/outer. Model ngoài fold A fit B,C,D,H. Model ngoài fold H fit A,B,C,D, các model còn lại vẫn thấy H. Với test T, cả năm model đều chưa thấy T; có thể mean. Nếu muốn chấm H bằng mean năm model, bốn dự đoán đã có H trong dữ liệu fit. Vẽ bảng trước và sau refit để chỉ đúng chỗ mất tính độc lập. Bài minh họa không stratify được vì chỉ một hàng mỗi fold, chỉ dùng để theo dấu ID.

## E — Liên hệ với project

Vòng 26 refit numeric extended d3, combined d2, digit6 d3 và digit3 d3. Cấu hình XGB cùng lineage V1/V2: 1.300 trees, 0.044, 0.85, 2.3, hist. Inner digit folds fit trong outer train. Dùng tuần tự nhánh/fold, n_jobs XGB giảm còn 2. EBM guard dừng ở fold đầu, nên dùng lại test scores EBM V4 và prior Phase 1. V6 đạt 0.95017 Public và **0.94746 Private** cao nhất trong 12 file ghi nhận. Mục tiêu sử dụng thêm nhãn có kết quả trên Kaggle, không có holdout độc lập để cô lập tác động riêng của refit. [Ledger 27 vòng](../../../experiments/comparison/final_results.csv) · [Config V6](../../../experiments/deep_optimization/optimal_v6/config.yaml) · [Research log V6](../../../experiments/deep_optimization/optimal_v6/research_and_log.md) · [Manifest V6](../../../experiments/deep_optimization/optimal_v6/final_manifest.json)

## F — Phân tích source code

**fit_one · ranh giới fit.** tr lấy từ full train có nhãn. Test dùng để transform/predict, không cung cấp nhãn. Code tiếp chọn feature set tùy tên nhánh. [src/training/optimal_v6.py](../../../src/training/optimal_v6.py)

```python
folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(y)),y))
tr,_=folds[fold]
del folds
train=x.iloc[tr].reset_index(drop=True)
tx=test.iloc[:,1:].reset_index(drop=True)
started=time.perf_counter()
stop=threading.Event()
monitor=threading.Thread(target=watchdog,args=(stop,),daemon=True)
```


**check_ram.** Dùng ngưỡng RAM và RSS để dừng tài nguyên. Không đọc ROC-AUC ở nhánh này. [src/training/optimal_v6.py](../../../src/training/optimal_v6.py)

```python
def check_ram() -> None:
    vm=psutil.virtual_memory()
    rss=psutil.Process().memory_info().rss
    if vm.percent>85 or rss>6*2**30:
        raise MemoryError(f"RAM guard triggered: system={vm.percent:.1f}%, process={rss/2**30:.2f} GiB")
```

## G — Sai lầm thường gặp

R6 là vòng 6 của V1. V6 là phiên bản refit ở vòng 26. Full-data source không có nghĩa mỗi fold fit toàn bộ nguồn, cũng không có nghĩa EBM/prior refit xong. Thiếu OOF/holdout độc lập là giới hạn báo cáo, không điền bằng điểm V4.

## H — Câu hỏi vấn đáp

**Cơ bản · Full-data CV khác Phase 1 CV ở điểm nào?**

Nguồn chia dùng toàn source có nhãn thay vì phần train 80%.

*Hỏi tiếp.* Hàng holdout cũ có thể vào đâu?

**Hiểu · Vì sao mean năm score test hợp lệ?**

Test không có nhãn tham gia fit, mỗi fold trả một prediction cho cùng test ID.

*Hỏi tiếp.* Có được mean theo vị trí nếu chưa so ID?

**Dự án · V6 đã refit những stream nào?**

Bốn nhánh XGB 20 folds. EBM V4 và prior được tái dùng.

*Hỏi tiếp.* Tại sao EBM chưa refit?

**Phản biện · Private tăng chứng minh cả EBM refit hữu ích?**

EBM V6 là stream cũ, thay đổi ở XGB. Các score Kaggle không cô lập nguyên nhân mọi thành phần.

*Hỏi tiếp.* So với V7 thay nhánh nào?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Mỗi outer model dùng phần trăm nào của 699.960?
2. H thuộc fold 3. Các fold nào không thể cho OOF độc lập của H?
3. Chứng minh V6 không dùng holdout mới để tune.

## J — Tổng kết

Quyết định V6 là tận dụng nhãn sau khi chốt cấu hình, đổi lại đánh giá nội bộ kiểu cũ không còn độc lập.

- [ ] Vẽ 4×5 lượt và các nguồn tái dùng.
- [ ] Tính pull-through của một ID cũ qua folds.
- [ ] Nêu đúng Private V6 và giới hạn đánh giá.

## Lời giải phần I

1. 80% =559.968 hàng.
2. 1,2,4,5 đều có H trong train. Fold 3 là lựa chọn OOF theo phân bổ.
3. Truy config no_new_hyperparameter_selection và manifest. Đọc score Kaggle như kết quả cuộc thi sau xuất, không tự thay cho holdout.

[Tiếp tục O7](O7_V7_EBM_AND_FINAL_FORMULA.md)
