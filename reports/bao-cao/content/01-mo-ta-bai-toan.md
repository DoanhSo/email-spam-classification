# I. Mô tả bài toán

## 1. Lý do chọn đề tài

Thư điện tử vẫn là kênh trao đổi chính trong công việc, học tập và giao dịch thương mại. Tuy nhiên, một phần lớn lưu lượng thư toàn cầu là thư rác (*spam*): quảng cáo hàng giả, mời chào đầu tư, bán dược phẩm trái phép, và nguy hiểm hơn là thư giả mạo lừa đảo (*phishing*) nhằm đánh cắp tài khoản hay chiếm đoạt tài sản. Thư rác khiến người dùng tốn thời gian sàng lọc, làm đầy bộ nhớ hộp thư và dễ khiến các thư công việc quan trọng bị bỏ sót. Các bộ lọc thủ công dựa trên danh sách địa chỉ chặn hoặc từ khóa tĩnh nhanh chóng trở nên lạc hậu trước sự biến đổi liên tục của kẻ phát tán thư rác. Vì vậy, xây dựng hệ thống tự động học quy luật phân biệt thư rác và thư hợp lệ từ kho dữ liệu thực tế là bài toán phân lớp kinh điển, mang giá trị ứng dụng thiết thực của Khai phá dữ liệu. Nhóm em chọn đề tài **"Hệ thống phát hiện email spam/rác bằng phương pháp phân lớp"** để vận dụng trọn vẹn quy trình khai phá dữ liệu từ khâu chuẩn bị dữ liệu, huấn luyện – kiểm định đa mô hình đến phát triển ứng dụng dự đoán tường minh.

## 2. Tổng quan bài toán

Tập dữ liệu đầu vào gồm các bức thư điện tử tiếng Anh, mỗi bản ghi chứa nội dung văn bản (tiêu đề *Subject* và phần thân thư *Body*) cùng nhãn lớp thực tế. Mục tiêu của bài toán là học hàm phân lớp nhị phân $f: \mathcal{X} \to \{0, 1\}$ gán nhãn cho một email mới thuộc một trong hai lớp:

- **ham (0)**: thư hợp lệ (công việc, trao đổi cá nhân bình thường);
- **spam (1)**: thư rác (quảng cáo không mong muốn, thư rác thương mại, lừa đảo).

Khi tính các độ đo đánh giá phân lớp như Precision, Recall và F-Measure, lớp **spam** được quy ước là lớp dương tính (*positive class*).

## 3. Tổng quan tài liệu nghiên cứu

Để xác định phương pháp tiếp cận có cơ sở khoa học, nhóm khảo sát các công trình nền tảng về lọc thư rác, ưu tiên những bài đăng tại các hội nghị và tạp chí uy tín thuộc danh mục *Databases & Information Systems* của Google Scholar Metrics [8] gồm ACM SIGIR, International World Wide Web Conference (WWW) và ACM Transactions on Information Systems (TOIS).

Lọc thư rác bằng học máy khởi nguồn từ công trình của Sahami và cộng sự [2] (1998) khi đưa mạng Bayes vào phân loại văn bản email và chứng minh cách học xác suất từ dữ liệu vượt trội so với bộ luật viết tay. Androutsopoulos và cộng sự [3] (SIGIR 2000) thực nghiệm trên thư cá nhân và chỉ ra rằng việc chặn nhầm thư hợp lệ (*False Positive*) gây thiệt hại lớn hơn nhiều so với bỏ sót thư rác, đòi hỏi phải theo dõi sát Precision bên cạnh Accuracy. Năm 2006, Metsis và cộng sự [4] xây dựng bộ dữ liệu chuẩn **Enron-Spam** và đối sánh 5 biến thể Naive Bayes, qua đó khẳng định Multinomial/Flexible Bayes là đường cơ sở mạnh trên túi từ thưa. Về các họ mô hình mở rộng, Cormack và Lynam [5] (ACM TOIS 2007) chuẩn hóa giao thức đánh giá bộ lọc với khoảng tin cậy thống kê; Sculley và Wachman [6] (SIGIR 2007) chứng minh hiệu quả cao của máy vector hỗ trợ tuyến tính (Linear SVM) trên văn bản nhiều chiều; trong khi Fette và cộng sự [7] (WWW 2007) ứng dụng Rừng ngẫu nhiên (*Random Forest*) đạt độ chính xác vượt SpamAssassin trong phát hiện email lừa đảo.

Bảng 1: Tóm tắt các công trình nghiên cứu liên quan

| TT | Tác giả (năm) | Nơi công bố | Dữ liệu | Phương pháp | Kết quả chính |
|---|---|---|---|---|---|
| 1 | Sahami và cs. (1998) [2] | AAAI Workshop | Thư người dùng | Bộ phân lớp Bayes trên túi từ | Học xác suất vượt trội so với luật viết tay |
| 2 | Androutsopoulos và cs. (2000) [3] | ACM SIGIR ★ | Ling-Spam | Naive Bayes so với lọc từ khóa | Cần kiểm soát chặt lỗi chặn nhầm thư thật |
| 3 | Metsis và cs. (2006) [4] | CEAS | Enron-Spam (6 tập) | 5 biến thể Naive Bayes | Công bố chuẩn Enron-Spam; đánh giá họ NB |
| 4 | Cormack, Lynam (2007) [5] | ACM TOIS ★ | Chuỗi thư thực tế | 6 họ bộ lọc mã nguồn mở | Chuẩn hóa đánh giá có kiểm định thống kê |
| 5 | Sculley, Wachman (2007) [6] | ACM SIGIR ★ | TREC Spam | Linear SVM trực tuyến | Tốc độ cao, phân tách tốt không gian nhiều chiều |
| 6 | Fette và cs. (2007) [7] | WWW ★ | Email phishing/ham | Random Forest (PILFER) | Giảm mạnh phương sai so với cây quyết định đơn |

*★: hội nghị hoặc tạp chí thuộc danh sách Databases & Information Systems của Google Scholar Metrics [8].*

**Nhận xét và hướng tiếp cận của nhóm.** Từ tổng quan tài liệu, nhóm chọn **Multinomial Naive Bayes** làm mô hình trục chính (cơ sở) vì gắn liền với lịch sử bộ Enron-Spam và rất nhanh trên văn bản thưa; đồng thời mở rộng đối sánh với **5 mô hình đại diện cho 5 họ thuật toán phân lớp khác nhau** gồm: **Cây quyết định đơn** (*J48 / CART*), **Hồi quy Logistic** (*Logistic Regression*), **Máy vector hỗ trợ tuyến tính** (*SMO / Linear SVM*), **Rừng ngẫu nhiên** (*Random Forest*) và **k láng giềng gần nhất** (*IBk / k-NN*). Cả 6 mô hình đều được thực nghiệm trên Weka 3.8.7 và được nhóm **tự cài đặt lại từ đầu bằng Python (NumPy)** để kiểm chứng và xây dựng ứng dụng.

## 4. Giả thuyết nghiên cứu

Với mỗi mô hình đối chứng $M \in \{\text{J48}, \text{Logistic}, \text{SMO}, \text{RandomForest}, \text{IBk}\}$ đặt cạnh mô hình cơ sở Multinomial Naive Bayes trên tập dữ liệu Enron, nhóm phát biểu cặp giả thuyết kiểm định:

- **H0** (giả thuyết không): F-Measure của lớp spam giữa Multinomial Naive Bayes và mô hình $M$ **không khác nhau**.
- **H1** (giả thuyết đối): F-Measure của lớp spam giữa Multinomial Naive Bayes và mô hình $M$ **khác nhau có ý nghĩa thống kê** (kiểm định hai phía ở mức ý nghĩa $\alpha = 0{,}05$).

Thiết kế kiểm định sử dụng **Weka Experimenter** chạy kiểm chứng chéo 10 lần × 10 fold (100 lần đánh giá cho mỗi mô hình, tổng cộng 600 lượt huấn luyện – kiểm thử trên `train.arff`), phân tích bằng *Paired T-Tester (corrected)* có hiệu chỉnh phương sai của Nadeau & Bengio.

## 5. Quy trình thực hiện

![Hình 1: Sơ đồ quy trình Khai phá dữ liệu 6 bước của đề tài](figures/kdd-process.png)

Theo bài giảng môn Khai phá dữ liệu [1], toàn bộ quá trình từ dữ liệu gốc đến tri thức và ứng dụng gồm 6 bước:

- Bước 1: Thu thập và tạo tập tin dữ liệu đầu vào chuẩn hóa (`ARFF` / `CSV`).
- Bước 2: Tiền xử lý, làm sạch dữ liệu (loại thuộc tính dư thừa, khử trùng lặp, kiểm tra thiếu và mâu thuẫn nhãn).
- Bước 3: Biến đổi dữ liệu và lựa chọn thuộc tính đặc trưng (vector hóa túi từ, chọn lọc theo Information Gain / Chi-square).
- Bước 4: Khai phá dữ liệu – huấn luyện 6 mô hình phân lớp thuộc các họ xác suất, cây, tuyến tính, tổ hợp và láng giềng.
- Bước 5: Đánh giá, so sánh mô hình (3 chế độ kiểm thử, kiểm định giả thuyết `10×10 CV`, kiểm thử chéo miền SpamAssassin).
- Bước 6: Biểu diễn tri thức và phát triển ứng dụng dự đoán – giải thích tường minh trên nền tảng Web.

## 6. Bộ dữ liệu thu thập và phân tích dữ liệu thô

Để phục vụ cả việc huấn luyện – đánh giá nội miền lẫn kiểm chứng khả năng tổng quát hóa xuyên miền, nhóm thu thập và lưu trữ trong kho mã nguồn **hai bộ dữ liệu email tiếng Anh thực tế** từ kho mở học thuật:

1. **Bộ dữ liệu chính – Enron-Spam** [4], [9]: Tập hợp thư công việc thực tế từ hộp thư nhân viên tập đoàn năng lượng Enron ghép với nguồn thư rác công khai do nhóm nghiên cứu Metsis et al. công bố. Bản thu thập gốc gồm **5.171 bản ghi**, trong đó có **3.672 thư ham (71,0%)** và **1.499 thư spam (29,0%)**.
2. **Bộ dữ liệu đối chứng ngoài nguồn – SpamAssassin Public Corpus** [10]: Do dự án Apache SpamAssassin thu thập từ nhiều diễn đàn và hộp thư cá nhân độc lập hoàn toàn với Enron. Tệp gốc gồm **6.046 dòng**; sau khi chạy quy trình chuẩn hóa Unicode NFKC, loại bỏ 5 dòng rỗng, 241 bản trùng lặp và 533 dòng mâu thuẫn nhãn, tập kiểm thử ngoài nguồn còn lại **5.267 email sạch** (**3.912 ham** và **1.355 spam**). Bộ dữ liệu này được giữ kín hoàn toàn khỏi quá trình học từ vựng và huấn luyện.

Bảng 2: Tổng hợp quy mô hai bộ dữ liệu thu thập trong đề tài

| Bộ dữ liệu | Vai trò trong nghiên cứu | Bản ghi gốc | Bản ghi sạch sau xử lý | Số thư Ham (%) | Số thư Spam (%) | Độ dài TB (từ / email) |
|---|---|---|---|---|---|---|
| **Enron-Spam** [4], [9] | Huấn luyện (70%) & Kiểm thử (30%) | 5.171 | **4.993** | 3.531 (70,7%) | 1.462 (29,3%) | 168,0 từ (1.069 ký tự) |
| **SpamAssassin** [10] | Kiểm thử độc lập khác nguồn | 6.046 | **5.267** | 3.912 (74,3%) | 1.355 (25,7%) | 254,6 từ (1.642 ký tự) |

Do nội dung email chứa nhiều ký tự xuống dòng, dấu nháy đơn, nháy kép và ký hiệu đặc biệt dễ làm lỗi bộ đọc CSV trực tiếp của Weka, nhóm xây dựng module `weka_io.py` (lệnh `export-arff`) chuyển đổi tự động tệp CSV gốc sang định dạng chuẩn `enron_raw.arff` với thuộc tính văn bản kiểu `STRING` và thuộc tính đích `class {ham, spam}`.

![Hình 2: Tập dữ liệu thô Enron-Spam (5.171 bản ghi, 4 thuộc tính) khi đọc vào Weka](../weka/figures/hinh-01.png)

Bảng 3: Ý nghĩa các thuộc tính trong tệp dữ liệu thô `enron_raw.arff`

| STT | Tên thuộc tính | Kiểu dữ liệu | Ý nghĩa và vai trò |
|---|---|---|---|
| 1 | `row_index` | Numeric | Số thứ tự dòng trong tệp CSV gốc (thuộc tính định danh dư thừa, cần loại bỏ) |
| 2 | `label_num` | Numeric | Nhãn mã hóa số (`0` = ham, `1` = spam), trùng hoàn toàn với `class` (cần loại bỏ để chống lộ nhãn) |
| 3 | `text` | String | Toàn bộ nội dung văn bản của bức thư (gồm dòng tiêu đề `Subject:` và nội dung thân thư) |
| 4 | `class` | Nominal | Thuộc tính mục tiêu cần phân lớp, nhận một trong hai giá trị `{ham, spam}` |
