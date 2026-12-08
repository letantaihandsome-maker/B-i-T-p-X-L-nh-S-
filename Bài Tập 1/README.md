# Bài Tập 1 – Lọc Làm Mịn Trong Miền Tần Số

Chương trình Python thực hiện bài tập lọc làm mịn ảnh (Low-pass Filtering) trong miền tần số theo 5 yêu cầu:

1. **Tạo mini dataset gồm 15 ảnh** (`mini_dataset/`): 15 ảnh xám `256x256` đa dạng đặc trưng tần số không gian (bàn cờ, zone plate, hình học, văn bản, Siemens star, nhiễu Gaussian, nhiễu muối tiêu, vòng đồng tâm, sóng tuần hoàn, vân tay, mặt tiền nhà, mạch in, gạch, phong cảnh, mã vạch/QR).
2. **Thực hiện DFT và dịch tâm phổ**: dùng `np.fft.fft2` và `np.fft.fftshift` để đưa thành phần tần số 0 (DC) về tâm phổ `(M // 2, N // 2)`.
3. **Cài đặt 3 bộ lọc làm mịn**:
   - **Ideal Low-pass (ILPF)**: $H(u, v) = 1$ nếu $D(u, v) \le D_0$, ngược lại $0$.
   - **Butterworth Low-pass (BLPF, $n = 2, 4$)**: $H(u, v) = \dfrac{1}{1 + [D(u, v) / D_0]^{2n}}$.
   - **Gaussian Low-pass (GLPF)**: $H(u, v) = \exp\left(-\dfrac{D^2(u, v)}{2 D_0^2}\right)$.
4. **Áp dụng với 3 ngưỡng cắt** $D_0 \in \{10, 30, 60\}$.
5. **Tạo dataset mới** (`filtered_dataset/`) gồm 3 thư mục tương ứng 3 bộ lọc:
   - `filtered_dataset/Ideal_Lowpass/` (45 ảnh: 15 ảnh × 3 giá trị $D_0$)
   - `filtered_dataset/Butterworth_Lowpass/` (90 ảnh: 15 ảnh × 2 bậc $n \in \{2, 4\}$ × 3 giá trị $D_0$)
   - `filtered_dataset/Gaussian_Lowpass/` (45 ảnh: 15 ảnh × 3 giá trị $D_0$)

## Cấu trúc thư mục

- `create_dataset.py` — Sinh 15 ảnh kiểm thử vào `mini_dataset/`.
- `frequency_filters.py` — Cài đặt DFT dịch tâm, phổ biên độ log, IDFT và các hàm tạo bộ lọc ILPF, BLPF, GLPF.
- `main.py` — Chạy toàn bộ pipeline tạo dataset lọc và hình ảnh trực quan + bảng `metrics_summary.csv`.
- `tests/test_filters.py` — Bộ unit test & integration test kiểm tra toán học bộ lọc và cấu trúc thư mục đầu ra.
- `visualizations/` — Chứa tổng quan 15 ảnh, hàm truyền $H(u, v)$, lưới so sánh từng ảnh và `metrics_summary.csv`.

## Cách chạy

```powershell
.\.venv\Scripts\python.exe main.py
```

Tạo lại 15 ảnh gốc từ đầu (nếu muốn):

```powershell
.\.venv\Scripts\python.exe main.py --regenerate-dataset
```

Chạy kiểm thử:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
