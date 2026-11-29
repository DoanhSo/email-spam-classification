# Đối chiếu báo cáo Nhóm 12 với PDF mẫu (29 trang) và Thang điểm môn Khai phá dữ liệu

Báo cáo mẫu: `Bai tap lon.pdf` (đề tài chất lượng ô tô, 29 trang, GV: TS. Trần Mạnh Tuấn).
Sản phẩm nhóm 12: `BaoCao_Nhom12_SpamEmail.docx` và `BaoCao_Nhom12_SpamEmail.pdf` (đồng bộ 100%, tự động cập nhật số trang Mục lục bằng Microsoft Word).

## 1. Đối chiếu hình thức & bố cục từng phần với PDF mẫu

| Hạng mục trong PDF mẫu | Mục tương ứng trong báo cáo Nhóm 12 | Trạng thái |
|---|---|---|
| Trang 1: Bìa đóng khung viền đôi (Trường, Khoa, Logo, Môn, Đề tài, GV, Nhóm + MSSV, Hà Nội năm) | Trang 1: Bìa khung đôi chuẩn ĐH Thủy Lợi, Nhóm 12 – 65CNTT, HÀ NỘI 2026 | ✔ |
| Trang 2: MỤC LỤC tự động có số trang | Trang 2: MỤC LỤC tự động cập nhật chính xác số trang qua Word | ✔ |
| Trang 3: LỜI CẢM ƠN căn giữa tiêu đề, tách trang riêng | Trang 3: LỜI CẢM ƠN căn giữa tiêu đề, ngắt trang trước Chương I | ✔ |
| Header chẵn (*Khai phá dữ liệu* trái) / lẻ (*Nhóm 12* phải) có đường kẻ chân; số trang góc phải dưới | Giống hệt quy ước header in nghiêng + kẻ chân & số trang phải của mẫu | ✔ |
| I.1 Lý do chọn đề tài & I.2 Tổng quan bài toán | I.1 & I.2 | ✔ |
| I.3 Quy trình thực hiện **kèm Sơ đồ khối KDD 6 bước** (trang 4 mẫu) | I.5 + **Hình 1 (`kdd-process.png`)** | ✔ |
| I.4 Phân tích dữ liệu thô + Hình dữ liệu thô + Bảng thuộc tính | I.6 (cả 2 bộ Enron & SpamAssassin) + Bảng 2–3 + Hình 2 | ✔ |
| II.1.1 Làm sạch (Loại dư thừa, Loại nhiễu/trùng, Thiếu, Không nhất quán) | II.1.1.1 – II.1.1.4 + Hình 3–7 | ✔ |
| II.1.2 Tích hợp dữ liệu & II.1.3 Biến đổi dữ liệu | II.1.2 & II.1.3 (`StringToWordVector`, Bảng 4, Hình 8–9) | ✔ |
| II.2 Phân tích dữ liệu (Thống kê mô tả + Biểu đồ + Mối tương quan + Kết luận, trang 13–16 mẫu) | II.2 + Bảng 5 định lượng Ham/Spam + Hình 10 (3 biểu đồ EDA & tương quan) + Hình 11 | ✔ |
| II.3 Biến đổi / lựa chọn thuộc tính & II.4 Phân tách 70/30 | II.3 (`InfoGain 500`, Hình 12–13) & II.4 (`Randomize`, `RemovePercentage`, Hình 14–16, Bảng 6) | ✔ |
| III.1 Bài toán phân lớp & III.2 Lý thuyết, Quy trình, 3 cách kiểm thử, Giải thích thống kê & độ đo | III.1 & III.2 (`Multinomial Naive Bayes`, Hình 17–20, Bảng 7, đủ giải thích thống kê/độ đo) | ✔ |
| Cây quyết định trực quan + Đánh giá mô hình | III.3.1 (`J48` 129 nút, Hình 21–27) + mở rộng đủ **6 mô hình Weka** (Bảng 8–9, Hình 28) | ✔ |
| IV.1 Xây dựng thuật toán bằng code + **Hình chạy code trên console** + Đối chiếu Weka | IV.1–IV.2: Code NumPy của **6 thuật toán** + **Hình 34 (PowerShell CLI)** + trùng 1498/1498 với Weka (Bảng 13–14, Hình 33, 35, 36) | ✔ |
| IV.2 Sử dụng mô hình dự đoán (code nhập, bảng nhãn, trường hợp hợp lệ & *Unpredictable*) | IV.3: Kiến trúc 3 tầng, trích code `prepare_email`, Bảng 15 & **5 hình ứng dụng Web mới** (Hình 37–41, có cả *"Không dự đoán được"*) | ✔ |
| KẾT LUẬN & TÀI LIỆU THAM KHẢO | KẾT LUẬN (kết quả, hạn chế, các hướng phát triển KPDL) & TÀI LIỆU THAM KHẢO [1]–[11] | ✔ |

## 2. Kiểm tra đối chiếu theo các tiêu chí chấm điểm môn học

| Tiêu chí yêu cầu | Vị trí đáp ứng trong báo cáo & repo | Đánh giá |
|---|---|---|
| **Bộ dữ liệu thu thập** | Mục I.6 (Bảng 2–3, Hình 2) & `data/raw/` (`Enron-Spam` 5.171 dòng và `SpamAssassin` 6.046 dòng gốc / 5.267 email sạch) + script chuẩn hóa `export-arff` | ✔ Đầy đủ |
| **Phân tích dữ liệu** | Mục II.2 (Bảng 5 định lượng độ dài, URL, `$`, `!`; Hình 10 ba biểu đồ EDA & tương quan từ khóa – lớp; Hình 11 Weka) | ✔ Đầy đủ |
| **Code chạy thuật toán** | Mục IV.1–IV.2 (`src/spam_detector/models/`: 6 thuật toán tự viết 100% bằng NumPy, 122 unit/integration tests, Hình 34 kết quả chạy CLI thực tế) | ✔ Đầy đủ |
| **Thực nghiệm có KQ + Đánh giá so sánh + Phân tích KQ** | Mục III.2–III.6 & IV.2: 6 mô hình trên Weka (3 cách test + kiểm định `10×10 CV` Paired T-Test 600 fold) + 6 mô hình Python trên Enron & SpamAssassin + phân tích quá khớp, đánh đổi FP/FN và lệch miền | ✔ Đầy đủ |
| **Phát triển ứng dụng cho KQ (2đ/1)** | Mục IV.3 (Hình 37–41) & `app/streamlit_app.py`: Web 2 Tab sắc nét, 1-click demo, đối sánh 6 mô hình, tô sáng từ vựng trực tiếp trên thư (*Token X-Ray*) và kiểm tra toàn vẹn SHA-256 | ✔ Đầy đủ |
| **Các hướng phát triển của KPDL** | Mục KẾT LUẬN (3 hướng phát triển cụ thể: đa miền/tiếng Việt, Ensemble & hiệu chuẩn xác suất, đặc trưng cấu trúc & thích nghi trôi khái niệm) | ✔ Đầy đủ |
