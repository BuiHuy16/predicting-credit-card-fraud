# Dữ liệu

## Nguồn dữ liệu

Dữ liệu được cung cấp từ cuộc thi
[Predicting Credit Card Fraud](https://www.kaggle.com/competitions/playground-series-s6e11)
trên Kaggle.

Để tuân thủ quy định của cuộc thi, dữ liệu gốc không được phân phối
trực tiếp trong repository này.

## Cấu trúc thư mục

```text
datasets/
├── README.md
├── raw/
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
└── processed/
```

- `raw/`: Chứa dữ liệu gốc được tải từ Kaggle.
- `processed/`: Chứa dữ liệu được tạo ra trong quá trình tiền xử lý.

## Hướng dẫn tải dữ liệu

1. Đăng nhập Kaggle và chấp nhận điều khoản của cuộc thi.
2. Truy cập mục Data trên trang cuộc thi và tải bộ dữ liệu.
3. Giải nén và đặt ba tệp `train.csv`, `test.csv` và
   `sample_submission.csv` vào thư mục `datasets/raw/`.

## Lưu ý

- Không chỉnh sửa trực tiếp các tệp dữ liệu gốc.
- Các tệp dữ liệu gốc và dữ liệu đã qua xử lý không được Git theo dõi.
- Tham khảo [hướng dẫn tái lập kết quả thực nghiệm](../docs/07_REPRODUCIBILITY.md)
  để biết cách thiết lập môi trường và chạy lại các thực nghiệm.