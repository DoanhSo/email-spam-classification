# KẾT LUẬN

Khai phá dữ liệu với phương pháp phân lớp là hướng tiếp cận cốt lõi, mang giá trị thực tiễn cao trong các bài toán xử lý ngôn ngữ và an toàn thông tin như lọc thư rác, phát hiện lừa đảo trực tuyến hay phân loại tài liệu tự động.

Sau quá trình nghiên cứu và thực hiện đề tài **"Hệ thống phát hiện email spam/rác bằng phương pháp phân lớp"**, nhóm em đã hoàn thành đầy đủ các mục tiêu đề ra:

- **Về cơ sở lý thuyết và dữ liệu thu thập**: Hệ thống hóa quy trình 6 bước KDD, khảo sát các công trình uy tín thuộc nhóm *Databases & Information Systems*, thu thập và làm sạch hai bộ dữ liệu thực tế (**Enron-Spam** gồm 4.993 email sạch và **SpamAssassin** gồm 5.267 email sạch), thực hiện thống kê mô tả định lượng và phân tích tương quan từ vựng – nhãn lớp.
- **Về quy trình khai phá và thực nghiệm đối sánh trên Weka 3.8.7**: Thực hiện trọn vẹn quy trình làm sạch, vector hóa túi từ, chọn 500 thuộc tính theo Information Gain và phân tách 70/30 bên trong `FilteredClassifier` (không rò rỉ dữ liệu). Đối sánh đầy đủ **6 thuật toán** (mô hình xác suất cơ sở Multinomial Naive Bayes cùng **5 mô hình đại diện cho 5 họ thuật toán đối chứng**: cây quyết định đơn, hồi quy tuyến tính xác suất, máy vector hỗ trợ lề cực đại, rừng ngẫu nhiên và láng giềng gần nhất) qua 3 chế độ kiểm thử và kiểm định giả thuyết `10×10 CV` (600 lượt đánh giá): **Random Forest (97,40%; F1 0,955)** và **Logistic Regression (96,26%; F1 0,937)** vượt trội có ý nghĩa thống kê ($p < 0{,}001$) so với cơ sở **Naive Bayes (93,06%; F1 0,881)**; **SMO** đạt Precision cao nhất (0,955); **J48** đạt 91,86% và **IBk** đạt 91,46%.
- **Về tự cài đặt mã nguồn thuật toán (Python / NumPy)**: Tự cài đặt từ đầu toàn bộ **6 mô hình phân lớp** chỉ bằng NumPy, vượt qua 122 bài kiểm thử tự động. Mô hình Naive Bayes tự viết trùng khớp **1.498/1.498 dự đoán (100%)** với Weka; trên đặc trưng 1.000 từ $\chi^2$, **Logistic Regression đạt 96,66% (F1 0,943)**, **Random Forest đạt 95,66%**, **Linear SVM đạt 95,39%** và **k-NN Cosine đạt 94,53%** (đồng thời tổng quát hóa tốt nhất trên bộ ngoài nguồn SpamAssassin với **74,52%**).
- **Về phát triển ứng dụng cho kết quả khai phá**: Xây dựng ứng dụng Web Streamlit 2 Tab đóng gói 6 mô hình kèm kiểm tra toàn vẹn SHA-256, cho phép kiểm tra 1-click, đối sánh đồng thuận cả 6 mô hình và giải thích hộp trắng bằng tô sáng từ vựng trực tiếp trên bức thư (*Token X-Ray*).

**Hạn chế của đề tài:**

- Tập huấn luyện mới lấy từ một miền tổ chức (Enron) nên khi áp dụng sang nguồn email khác (SpamAssassin) vẫn chịu ảnh hưởng của hiện tượng lệch miền dữ liệu (*domain shift*).
- Biểu diễn túi từ độc lập chưa nắm bắt được trật tự ngữ cảnh sâu, cấu trúc HTML ẩn và các trường xác thực tiêu đề kỹ thuật của máy chủ thư (`SPF`, `DKIM`, `DMARC`).

**Các hướng phát triển tiếp theo trong Khai phá dữ liệu:**

1. **Mở rộng thu thập và tích hợp dữ liệu đa miền, đa ngôn ngữ**: Kết hợp nhiều nguồn thư hợp lệ và thư rác hiện đại, đặc biệt xây dựng bộ dữ liệu email tiếng Việt có tách từ (*word segmentation*).
2. **Kết hợp mô hình (*Ensemble Learning*) và hiệu chuẩn xác suất**: Triển khai bỏ phiếu có trọng số (*Weighted Voting*) hoặc xếp chồng (*Stacking*) trên 6 mô hình đã xây dựng, kết hợp hiệu chuẩn *Platt Scaling / Isotonic Regression* để điểm dự đoán phản ánh xác suất thực.
3. **Khai phá đặc trưng cấu trúc và biểu diễn ngữ nghĩa**: Kết hợp đặc trưng thống kê đường dẫn URL, tiêu đề kỹ thuật chống *phishing* và biểu diễn nhúng ngữ cảnh (*n-gram*, *TF-IDF*, *Transformer embeddings*) cùng cơ chế học trực tuyến thích nghi theo thời gian (*Concept Drift Adaptation*).

Trong quá trình hoàn thành đề tài, dù nhóm em đã nỗ lực tìm hiểu và triển khai nghiêm túc nhưng khó tránh khỏi những thiếu sót. Nhóm em rất mong nhận được sự chỉ bảo, góp ý của thầy để tiếp tục hoàn thiện kiến thức và kỹ năng trong môn học.
