# Hướng dẫn sử dụng Giao diện Web Kiểm tra & Giải thích Email Spam (6 Mô hình)

## 1. Cài đặt và khởi chạy

Trong thư mục gốc của dự án (yêu cầu Python ≥ 3.11):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[web,dev]"
.venv\Scripts\python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Mở trình duyệt tại `http://127.0.0.1:8501`. Ứng dụng nạp trực tiếp 6 gói mô hình đã huấn luyện và kiểm tra mã băm SHA-256 trong `artifacts/*-weka7030-v1`, không huấn luyện lại trên giao diện.

## 2. Bố cục 2 Tab và Cơ chế Tương tác Tường minh

### Tab 1: `🔍 Kiểm tra & Giải thích tường minh`
- **Tương tác 1-Click với 5 kịch bản mẫu**: Bấm một trong 5 nút (`Công việc`, `Báo cáo Enron`, `Trúng thưởng`, `Quảng cáo thuốc`, `Ngoài từ điển OOV`) sẽ tự động điền nội dung và chạy phân tích ngay lập tức.
- **Chuyển đổi mô hình / chế độ tức thì**: Ở thanh bên trái, khi đổi giữa **Một mô hình** và **So sánh mô hình sẵn sàng**, hoặc đổi giữa 6 mô hình (`Naive Bayes`, `Decision Tree`, `Logistic Regression`, `Linear SVM`, `Random Forest`, `k-NN`), kết quả và màu tô sáng từ vựng tự động cập nhật ngay khi đã có nội dung thư.
- **Soạn thảo hoặc tải tệp `.txt` / `.eml`**: Khi gõ/sửa nội dung trong biểu mẫu, ứng dụng hiển thị nhắc nhở bản nháp đã thay đổi và chạy phân tích mới khi bấm **Kiểm tra email**.
- **Giải thích 3 tầng**:
  1. **Thẻ Kết luận & Thước đo ngưỡng quyết định**: Hiển thị nhãn dự đoán, thanh xác suất so với ngưỡng `50%` hoặc khoảng cách đại số `Margin` quanh `0.000` (với SVM), hoặc thanh đồng thuận `X/6 mô hình` khi ở chế độ so sánh.
  2. **Tô sáng từ vựng trực tiếp trên bức thư (Token X-Ray)**: Mọi từ (kể cả URL, tiền tệ, con số sau chuẩn hóa) khớp bộ từ điển 1.000 từ được tô màu trực tiếp ngay trong văn bản gốc (`+Spam` màu đỏ cam, `−Thư thường` màu xanh ngọc, có tooltip điểm số khi rê chuột). Toàn bộ văn bản đầu vào đều được escape chống XSS tuyệt đối.
  3. **Cơ chế toán học riêng của từng thuật toán**: Biểu đồ thanh phân cực từ đóng góp (`nb`, `lr`, `svm`, `rf`, `knn`), chuỗi kiểm tra nút từ gốc tới lá (`tree`), biểu quyết `k/50` cây (`rf`) và `k/5` láng giềng Cosine (`knn`).

### Tab 2: `📊 Thực nghiệm & Hồ sơ 6 mô hình`
- Trình bày trực quan kết quả thực nghiệm của cả 6 mô hình trên **Enron Test (1.498 email)**, **SpamAssassin ngoài nguồn (5.267 email)** và **Weka 3.8.7 (`10×10 CV` Paired T-Test)**, kèm thẻ công thức và cảnh báo học thuật về hiện tượng lệch miền dữ liệu (*domain shift*).

## 3. Kiểm thử tự động

```powershell
.venv\Scripts\python -m pytest -q
```
