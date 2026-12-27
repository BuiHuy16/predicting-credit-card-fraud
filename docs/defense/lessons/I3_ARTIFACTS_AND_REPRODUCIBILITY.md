# I3 · Artifact, manifest và tái tạo V6/V7

[Mục lục](00_INDEX.md) · [Bài trước · I2](I2_PREDICTION_AND_SUBMISSION.md) · [Bài sau · C1](C1_READING_AND_COMPARING_RESULTS.md)

**Tuyến bắt buộc.** Đọc A–J và làm bài tập. Phần chuyên sâu mở rộng được đánh dấu riêng trong C. Các số ở phần thực hành là minh họa tự tạo, trừ khi có ghi nguồn artifact của dự án.

## A — Giới thiệu

Nếu cần dựng lại hai file cuối nhưng không có thời gian fit 25 model, artifacts có đủ không? Bài này dạy đọc manifest và pipeline rebuild. Bạn sẽ phân biệt tái lập byte của submission với tái lập cả quy trình nghiên cứu.

**Tiên quyết.** [I2](I2_PREDICTION_AND_SUBMISSION.md), [O6](O6_V6_FULL_DATA_REFIT.md), [O7](O7_V7_EBM_AND_FINAL_FORMULA.md). **Thời lượng ước tính.** 95 phút bắt buộc và 35 phút mở rộng.

## B — Giải thích từ nền tảng

**Artifact** là file đầu ra được giữ lại: model joblib, prediction NPZ, config, log hoặc CSV. **Manifest** liệt kê đường dẫn, checksum hoặc metadata của artifact để truy nguồn và kiểm tính toàn vẹn. NPZ trong đường rebuild chứa mảng test_ids và prediction. SHA-256 đóng vai trò checksum kiểm byte khớp manifest. Hash giống nhau ở bài toán này kiểm dữ liệu đã dựng khớp bản chuẩn, không đo chất lượng model hay mức đồng nhất giữa seed khác nhau.

Đọc theo ba tầng. Tầng dữ liệu cần sample ID đúng thứ tự. Tầng dự đoán gồm 20 XGB NPZ của V6, EBM V4 dùng lại hoặc 5 EBM V7, và prior stream matrix. Tầng export áp công thức O7, serialize CSV theo thứ tự mẫu và từ chối ghi vào vùng submission gốc. Script cũng duyệt checksum của những model được manifest ghi, dù phép tính điểm cuối lấy từ NPZ.

## C — Cơ sở toán học

Dự đoán nhánh b có shape 5×T trước mean, T=299.984. Prior matrix shape T×4, nhân vector bốn weight thành T. Các score nhánh trở thành vector T trước rank. Gộp bundle không đếm trùng artifacts: 4×5×2=40 file XGB (NPZ và joblib), 1 EBM V4, 5×2=10 EBM V7, 1 prior, tổng 52. Tính thêm hỗ trợ tổng cộng 59 file theo tài liệu. Nếu hai manifest cùng trỏ một XGB NPZ, blob đó được chia sẻ. Count không phải số lượt training trong cả dự án.

### Chuyên sâu mở rộng

Tái tạo từ saved predictions cố định cả input vector, công thức, cách xếp tie, thư viện và cách serialize. Training reproducibility phải khôi phục data raw, phiên bản, cách chia, seed, môi trường, ngưỡng tài nguyên và từng artefact trung gian. Bạn có thể tái tạo đúng CSV mà chưa chứng minh rerun training sẽ có cùng bit.

## D — Ví dụ thực hành

```mermaid
flowchart LR
    S["Sample IDs"] --> C["Xác minh ID và hash"]
    X["20 NPZ XGBoost và prior"] --> C
    E["EBM V4 hoặc 5 NPZ EBM V7"] --> C
    M["Manifest phiên bản"] --> C
    C --> P["Mean fold → blend → rank"]
    P --> H["CSV bytes → so hash đầu ra"]
    M --> H
    H --> F["Ghi file mới nếu khớp"]
```

Giả lập hai biểu diễn CSV cùng ý nghĩa số: 7,0.5 và 7,0.50. Chuỗi byte khác dẫn đến checksum khác. Kiểm phép so bằng thư viện chuẩn, không ghi file và không chạy pipeline thật.

```python
from hashlib import sha256
a = b"id,is_fraud\n7,0.5\n"
b = b"id,is_fraud\n7,0.50\n"
assert float(a.splitlines()[1].split(b",")[1]) == float(b.splitlines()[1].split(b",")[1])
assert sha256(a).hexdigest() != sha256(b).hexdigest()
print("same parsed score, different bytes")
```


Trong lần dựng thực đã ghi lại, đọc docs/07_REPRODUCIBILITY.md, đối chiếu sample theo ID, giải nén bundle vào một thư mục trống, rồi dùng các lệnh sau trong bản giải nén với thư mục output mới. Chỉ cần trace để vấn đáp, ví dụ Python phía trên đủ minh họa kiểm byte.

```powershell
python -m scripts.rebuild_final_submissions --version v6 --output-dir rebuilt
python -m scripts.rebuild_final_submissions --version v7 --output-dir rebuilt
```

## E — Liên hệ với project

Manifest của V6 ghi checksum CSV 23155ee2807e0bbb93ef1543e6d7a55c544712cce1450400895fd8dca0fccdb2 và V7 ghi 2213137e2765ed9cc11b18125e2c41cdadaf4fcf7e240db86f57161f19f1f79e. Tài liệu ghi lần kiểm chứng đã dựng trùng checksum. Checkout khảo sát raw chỉ có placeholder, còn bundle cục bộ có sample. Hướng dẫn ghi sample đã được cấp riêng ở lần kiểm chứng độc lập, đồng thời ZIP gốc vẫn có sample. Nêu rõ data nào cần khi chạy lại, và quyền phân phối các file thuộc cuộc thi chưa được xác nhận trong repo. [docs/07_REPRODUCIBILITY.md](../../../docs/07_REPRODUCIBILITY.md) · [experiments/reproducibility/reproducibility_manifest.json](../../../experiments/reproducibility/reproducibility_manifest.json) · [experiments/deep_optimization/optimal_v6/final_manifest.json](../../../experiments/deep_optimization/optimal_v6/final_manifest.json) · [experiments/deep_optimization/optimal_v7/final_manifest.json](../../../experiments/deep_optimization/optimal_v7/final_manifest.json)

## F — Phân tích source code

**checked_npz.** Xác minh checksum trước khi đọc prediction, kiểm test_ids đúng thứ tự, rồi trả scores đã lưu. [scripts/rebuild_final_submissions.py](../../../scripts/rebuild_final_submissions.py)

```python
def checked_npz(relative: str, expected: str, ids: np.ndarray) -> np.ndarray:
    path = ROOT / relative
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {relative}")
    with np.load(path) as saved:
        if not np.array_equal(saved["test_ids"], ids):
            raise ValueError(f"Test ID mismatch: {relative}")
        return saved["test"].copy()
```


**rebuild · ghi CSV.** Chuyển dataframe thành bytes, tính hash và so manifest. File mới mở chế độ xb để từ chối ghi đè. [scripts/rebuild_final_submissions.py](../../../scripts/rebuild_final_submissions.py)

```python
data = frame.to_csv(index=False).encode("utf-8")
actual = hashlib.sha256(data).hexdigest()
expected = manifest["submission"]["sha256"]
if actual != expected:
    raise ValueError(f"Rebuilt CSV SHA-256 mismatch: {actual} != {expected}")
output_dir.mkdir(parents=True, exist_ok=True)
with target.open("xb") as stream:
    stream.write(data)
print(f"{target}  SHA-256 {actual}")
return target
```

## G — Sai lầm thường gặp

Hash khớp không là điểm AUC và không xác nhận tính độc lập của holdout. Đổi định dạng float hoặc newline có thể đổi hash dù số học trùng. Không đếm EBM V4 như năm lượt refit của V6.

## H — Câu hỏi vấn đáp

**Cơ bản · NPZ và joblib đóng vai trò gì?**

NPZ chứa predictions/IDs, joblib chứa đối tượng model hoặc pipeline.

*Hỏi tiếp.* Rebuild cuối dùng score từ file nào?

**Hiểu · Tại sao cần kiểm ID sau checksum?**

Checksum nói đúng file theo manifest, kiểm ID nói mảng đó khớp sample đang dùng.

*Hỏi tiếp.* Nếu đổi sample có cùng dòng nhưng đổi order?

**Dự án · V7 tái sử dụng bao nhiêu XGB test vectors?**

20, từ bốn nhánh nhân năm fold V6.

*Hỏi tiếp.* Tại sao bundle không đếm trùng ở hai manifest?

**Phản biện · Hash khớp đã chứng minh tái lập training chưa?**

Chứng minh khôi phục byte từ artifacts đã lưu trong điều kiện đã kiểm, chưa đo refit end-to-end.

*Hỏi tiếp.* Cần raw files và metadata nào để refit?

## I — Bài tập tự kiểm tra

Làm trên giấy trước, rồi dùng lời giải cuối bài để kiểm tra từng bước.

1. Đếm artifacts XGB nếu 5 nhánh, mỗi nhánh 5 fold và 2 file/fold.
2. Nêu ba điểm dừng nếu file sai.
3. Muốn dựng V6 nhưng chỉ có EBM V7, có dùng thay không?

## J — Tổng kết

Tái lập prediction là một cam kết cụ thể, có manifest và checksum. Trình bày được điều đã kiểm và điều cần thêm dữ liệu.

- [ ] Đếm đúng 52 artifact độc nhất và 59 file bundle.
- [ ] Vẽ pipeline dựng cả V6 lẫn V7.
- [ ] Nêu rõ bằng chứng checksum và giới hạn training.

## Lời giải phần I

1. 50 file cho riêng nhóm XGB.
2. Sai sample header/size hoặc ID, hash artifact sai, hash CSV cuối không khớp hoặc file đích đã tồn tại.
3. Không, thay stream sẽ thành công thức V7 về EBM và không khớp hash V6.

[Tiếp tục C1](C1_READING_AND_COMPARING_RESULTS.md)
