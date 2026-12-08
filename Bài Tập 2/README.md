# Bài Tập 2 – Lọc Làm Nét Trong Miền Tần Số

Chương trình Python thực hiện bài tập lọc làm nét ảnh (Sharpening in the Frequency Domain) theo 4 yêu cầu và bổ sung thêm 3 bộ lọc nâng cao (Unsharp Masking, Highboost Filtering, Homomorphic Filtering):

1. **Tạo mini dataset gồm 10 ảnh bị mờ nhẹ** (`mini_dataset/`): 10 ảnh xám `256x256` đa dạng chi tiết biên và kết cấu (văn bản, mặt tiền nhà, mạch in, bàn cờ, vòng đồng tâm, vân tay, Siemens star, tường gạch, mã vạch/QR, phong cảnh) được làm mờ nhẹ bằng Gaussian ($\sigma = 1.35$, kernel $5\times 5$).
2. **Thực hiện DFT và dịch tâm phổ**: dùng `np.fft.fft2` và `np.fft.fftshift` để đưa thành phần tần số 0 (DC) về tâm phổ `(M // 2, N // 2)`.
3. **Cài đặt 7 họ bộ lọc làm nét trong miền tần số**:
   - **Ideal High-pass (IHPF)**: $H_{\text{HP}}(u, v) = 1$ nếu $D(u, v) > D_0$, ngược lại $0$.
   - **Butterworth High-pass (BHPF, $n = 1, 2$)**: $H_{\text{HP}}(u, v) = \dfrac{1}{1 + [D_0 / D(u, v)]^{2n}} = 1 - \dfrac{1}{1 + [D(u, v) / D_0]^{2n}}$.
   - **Gaussian High-pass (GHPF)**: $H_{\text{HP}}(u, v) = 1 - \exp\left(-\dfrac{D^2(u, v)}{2 D_0^2}\right)$.
   - Các bộ lọc High-pass trên làm nét theo tăng cường tần số cao $H_{\text{sharp}}(u, v) = 1 + k \cdot H_{\text{HP}}(u, v)$ ($k = 1.0$) với các ngưỡng cắt $D_0 \in \{10, 30, 60\}$.
   - **Laplace trong miền tần số**: $H_{\text{Lap}}(u, v) = -4\pi^2 D^2(u, v)$, tính $\nabla^2 f(x, y) = \mathcal{F}^{-1}\{H_{\text{Lap}}(u, v) F(u, v)\}$ (chuẩn hóa về $[-1, 1]$ theo $\max|\nabla^2 f|$) và làm nét $g(x, y) = f(x, y) - c \cdot \nabla^2 f_{\text{norm}}(x, y)$ với $c \in \{0.5, 1.0, 1.5\}$.
   - **Unsharp Masking**: $H_{\text{UM}}(u, v) = 1 + 1{,}0 \cdot \left[1 - \exp\left(-\dfrac{D^2(u, v)}{2 D_0^2}\right)\right]$ với $D_0 \in \{10, 30, 60\}$.
   - **Highboost Filtering** ($k = 2{,}0 > 1$): $H_{\text{HB}}(u, v) = 1 + k \cdot \left[1 - \exp\left(-\dfrac{D^2(u, v)}{2 D_0^2}\right)\right]$ với $D_0 \in \{10, 30, 60\}$.
   - **Homomorphic Filtering**: biến đổi log $z = \ln(1 + f/255)$, lọc trong miền tần số với $H_{\text{Homo}}(u, v) = (\gamma_H - \gamma_L)\left[1 - \exp\left(-c \dfrac{D^2(u, v)}{D_0^2}\right)\right] + \gamma_L$ ($\gamma_L = 0{,}5$, $\gamma_H = 2{,}0$, $c = 1{,}0$) tại $D_0 \in \{10, 30, 60\}$, rồi khôi phục bằng $\exp(s) - 1$.
4. **Tạo dataset mới** (`filtered_dataset/`) gồm 7 thư mục tương ứng từng bộ lọc:
   - `filtered_dataset/Ideal_Highpass/` (30 ảnh: 10 ảnh × 3 giá trị $D_0$)
   - `filtered_dataset/Butterworth_Highpass/` (60 ảnh: 10 ảnh × 2 bậc $n \in \{1, 2\}$ × 3 giá trị $D_0$)
   - `filtered_dataset/Gaussian_Highpass/` (30 ảnh: 10 ảnh × 3 giá trị $D_0$)
   - `filtered_dataset/Laplace_Frequency/` (30 ảnh: 10 ảnh × 3 hệ số $c \in \{0.5, 1.0, 1.5\}$)
   - `filtered_dataset/Unsharp_Masking/` (30 ảnh: 10 ảnh × 3 giá trị $D_0$)
   - `filtered_dataset/Highboost_Filtering/` (30 ảnh: 10 ảnh × 3 giá trị $D_0$)
   - `filtered_dataset/Homomorphic_Filtering/` (30 ảnh: 10 ảnh × 3 giá trị $D_0$)

## Cấu trúc thư mục

- `create_dataset.py` — Sinh 10 ảnh bị mờ nhẹ vào `mini_dataset/`.
- `frequency_filters.py` — Cài đặt DFT dịch tâm, phổ biên độ log, IDFT và các bộ lọc IHPF, BHPF ($n=1,2$), GHPF, Laplace miền tần số, Unsharp Masking, Highboost Filtering, và Homomorphic Filtering.
- `main.py` — Chạy toàn bộ pipeline tạo dataset làm nét (240 ảnh) và hình ảnh trực quan + bảng `metrics_summary.csv`.
- `tests/test_filters.py` — Bộ unit test & integration test kiểm tra toán học bộ lọc, độ nét và cấu trúc thư mục đầu ra.
- `visualizations/` — Chứa tổng quan 10 ảnh gốc mờ nhẹ, hàm truyền $H(u, v)$, lưới so sánh từng ảnh và `metrics_summary.csv`.

## Cách chạy

Từ thư mục `Bài Tập 2` (dùng môi trường Python đã cài đặt thư viện trong `../Bài Tập 1/.venv`):

```powershell
& "..\Bài Tập 1\.venv\Scripts\python.exe" main.py
```

Tạo lại 10 ảnh gốc bị mờ nhẹ từ đầu (nếu muốn):

```powershell
& "..\Bài Tập 1\.venv\Scripts\python.exe" main.py --regenerate-dataset
```

Chạy kiểm thử:

```powershell
& "..\Bài Tập 1\.venv\Scripts\python.exe" -m unittest discover -s tests -v
```
