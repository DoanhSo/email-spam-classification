# II. Quy trình khai phá dữ liệu

## 1. Tiền xử lý dữ liệu

Tiền xử lý là quá trình làm sạch và chuẩn hóa dữ liệu thô/gốc nhằm loại bỏ yếu tố gây nhiễu, chống rò rỉ thông tin và nâng cao chất lượng đầu vào cho các thuật toán khai phá dữ liệu.

### 1.1. Làm sạch dữ liệu

Làm sạch dữ liệu bao gồm kiểm tra và loại bỏ thuộc tính dư thừa, khử bản ghi trùng lặp, xử lý giá trị bị thiếu và giải quyết mâu thuẫn dữ liệu.

#### 1.1.1. Loại bỏ thuộc tính dư thừa

- Đọc dữ liệu vào Weka: tại tab **Preprocess → Open file…**, mở tệp `enron_raw.arff` gồm 5.171 bản ghi và 4 thuộc tính.

![Hình 3: Mở tệp dữ liệu đầu vào enron_raw.arff trên Weka](../weka/figures/hinh-02.png)

- Xác định hai thuộc tính dư thừa cần loại bỏ trước khi học:
  - `row_index`: chỉ là chỉ số thứ tự dòng trong tệp thu thập, không phản ánh đặc điểm ngôn ngữ của thư.
  - `label_num`: biểu diễn số `0/1` của chính nhãn lớp `class`. Nếu giữ lại, mọi thuật toán sẽ suy biến thành luật kiểm tra trực tiếp `label_num > 0.5` (hiện tượng *rò rỉ nhãn – target leakage*).
- Đánh dấu chọn `row_index` và `label_num`, nhấn **Remove** để xóa bỏ:

![Hình 4: Đánh dấu loại bỏ hai thuộc tính dư thừa row_index và label_num](../weka/figures/hinh-03.png)

➢ Kết quả thu được: tập dữ liệu còn đúng 2 thuộc tính cần thiết là `text` và `class`.

![Hình 5: Tập dữ liệu sau khi loại bỏ các thuộc tính dư thừa](../weka/figures/hinh-04.png)

#### 1.1.2. Loại bỏ nhiễu và bản ghi trùng lặp

- Trong dữ liệu email thực tế thường xuất hiện các thư thông báo tự động hoặc mẫu quảng cáo gửi lặp lại nguyên văn nhiều lần. Nếu không loại bỏ, các bản sao có thể rơi đồng thời vào cả tập huấn luyện lẫn tập kiểm thử, làm độ chính xác đánh giá bị thổi phồng giả tạo.
- Thực hiện trên Weka: **Filter → Choose → unsupervised → instance → RemoveDuplicates → Apply**.

➢ Kết quả: số lượng mẫu giảm từ **5.171** xuống còn **4.993 bản ghi**, loại bỏ chính xác **178 bản ghi trùng lặp** (gồm 141 bản sao ham và 37 bản sao spam).

![Hình 6: Loại bỏ 178 bản ghi trùng lặp bằng bộ lọc RemoveDuplicates](../weka/figures/hinh-05.png)

#### 1.1.3. Xử lý dữ liệu bị thiếu

- Kiểm tra thống kê tại khung **Selected attribute** cho cả hai thuộc tính còn lại: `text` có **Missing: 0 (0%)** và `class` có **Missing: 0 (0%)**.
- Cơ cấu lớp sau làm sạch gồm **3.531 thư ham (70,7%)** và **1.462 thư spam (29,3%)**.

➢ Tập dữ liệu hoàn toàn không có giá trị khuyết thiếu nên không cần áp dụng bộ lọc nội suy `ReplaceMissingValues`.

![Hình 7: Kiểm tra dữ liệu thiếu (0%) và phân bố hai lớp ham/spam sau làm sạch](../weka/figures/hinh-06.png)

#### 1.1.4. Xử lý dữ liệu không nhất quán

- Trong phân lớp văn bản, mâu thuẫn dữ liệu xảy ra khi hai bản ghi có nội dung `text` giống hệt nhau nhưng lại mang hai nhãn `ham` và `spam` trái ngược.
- Quan sát trên Weka sau khi khử trùng (Hình 6): thuộc tính `text` đạt **Distinct: 4993, Unique: 4993 (100%)** trên tổng số 4.993 mẫu, chứng minh mỗi nội dung văn bản là duy nhất và hoàn toàn nhất quán về nhãn. Tệp sạch được lưu lại thành `enron_dedup.arff`.

### 1.2. Tích hợp dữ liệu

- Tích hợp dữ liệu là bước hợp nhất thông tin từ nhiều kho nguồn khác nhau, xử lý xung đột lược đồ và khác biệt ngữ nghĩa (*semantic heterogeneity*).
- Trong thiết kế nghiên cứu của nhóm, quá trình huấn luyện chỉ sử dụng một nguồn duy nhất là **Enron-Spam** nên bước trộn nguồn được bỏ qua. Tập **SpamAssassin** được giữ tách biệt tuyệt đối để làm bài kiểm tra độc lập về hiện tượng lệch miền ở mục III.6.

### 1.3. Biến đổi dữ liệu (vector hóa văn bản thành túi từ)

- Vì các mô hình toán học yêu cầu đầu vào dạng ma trận số, nhóm sử dụng bộ lọc **StringToWordVector** (`unsupervised → attribute → StringToWordVector`) để ánh xạ mỗi bức thư sang biểu diễn túi từ (*Bag-of-Words*):

Bảng 4: Thiết lập tham số bộ lọc `StringToWordVector` trên Weka

| Tham số | Giá trị | Lý do thiết lập |
|---|---|---|
| `outputWordCounts` | `True` | Ghi nhận tần suất xuất hiện $f_w$ của từ trong email thay vì nhị phân đơn thuần |
| `lowerCaseTokens` | `True` | Chuẩn hóa chữ thường để đồng nhất các biến thể viết hoa như `FREE`, `Free`, `free` |
| `minTermFreq` | `2` | Loại bỏ các từ hiếm chỉ xuất hiện 1 lần (thường là lỗi chính tả hoặc mã ngẫu nhiên) |
| `wordsToKeep` | `2000` | Giữ tối đa 2.000 từ phổ biến nhất cho mỗi lớp trước bước chọn lọc đặc trưng |
| `stopwordsHandler` | `Rainbow` | Loại bỏ hư từ tiếng Anh phổ biến (`the`, `and`, `of`, `to`…) không mang nghĩa phân loại |
| `attributeNamePrefix` | `W_` | Tránh xung đột tên khi trong nội dung thư có từ tiếng Anh `"class"` trùng tên cột nhãn |

![Hình 8: Bảng cấu hình tham số bộ lọc StringToWordVector](../weka/figures/hinh-07.png)

➢ Kết quả sau biến đổi: không gian dữ liệu gồm **3.321 thuộc tính** (thuộc tính nhãn `class` ở vị trí số 1 và 3.320 thuộc tính tần suất từ `W_*`).

![Hình 9: Danh sách 3.321 thuộc tính thu được sau bước vector hóa văn bản](../weka/figures/hinh-08.png)

## 2. Phân tích dữ liệu (Exploratory Data Analysis)

Nhằm khám phá quy luật phân bố và mối liên hệ giữa nội dung văn bản với nhãn `ham`/`spam` trước khi mô hình hóa, nhóm tiến hành thống kê mô tả định lượng và phân tích tương quan thuộc tính trên toàn bộ **4.993 email sạch**.

Bảng 5: Thống kê mô tả định lượng so sánh hai lớp `ham` và `spam` trên tập Enron sạch (4.993 email)

| Chỉ tiêu thống kê | Thư hợp lệ – Ham (3.531) | Thư rác – Spam (1.462) | Toàn tập (4.993) | Nhận xét đặc trưng |
|---|---|---|---|---|
| Độ dài ký tự trung bình / trung vị | 994,9 / 538,0 | **1.249,3 / 589,0** | 1.069,4 / 557,0 | Thư spam dài hơn trung bình ~25,6% do chứa nhiều đoạn quảng cáo |
| Số lượng từ trung bình / trung vị | 158,8 / 87,0 | **190,0 / 90,5** | 168,0 / 88,0 | Phân bố lệch phải mạnh ở cả hai lớp (một số bản tin dài > 1.000 từ) |
| Tỷ lệ email chứa đường dẫn (`http`/`www`) | 3,8% | **32,4%** | 12,2% | Tín hiệu phân biệt rất mạnh: spam chứa liên kết cao gấp **8,5 lần** ham |
| Tỷ lệ email chứa ký hiệu tiền tệ (`$`, `£`, `€`) | 11,3% | **24,0%** | 15,0% | Thư rác thường xuyên nhắc tới giá tiền, phần thưởng, chiết khấu |
| Tỷ lệ email chứa dấu chấm than (`!`) | 13,7% | **51,3%** | 24,7% | Hơn một nửa thư rác dùng câu cảm thán giật gân thúc giục hành động |

![Hình 10: Biểu đồ phân tích khám phá dữ liệu: (a) độ dài từ, (b) dấu hiệu cấu trúc và (c) tương quan từ khóa – nhãn lớp](results/figures/eda_email_stats.png)

➢ Phân tích mối tương quan giữa các thuộc tính từ vựng và nhãn lớp:

- Quan sát Hình 10(c) và biểu đồ phân bố thuộc tính trên Weka (Hình 11), các từ vựng tách thành hai nhóm tương quan ngược chiều rất rõ rệt:
  1. **Nhóm từ đặc trưng mạnh cho lớp Ham**: `enron` (xuất hiện trong **40,4%** thư ham nhưng **0,0%** thư spam), `2000` (41,7% ham so với 2,7% spam), `hpl` (30,4% ham, 0,0% spam), `gas` (29,9% ham), `daren` (28,1% ham), `meter` (21,7% ham).
  2. **Nhóm từ đặc trưng mạnh cho lớp Spam**: `http` (32,4% spam so với 3,8% ham), `click` (14,3% spam so với 2,8% ham), `money` (12,7% spam so với 1,4% ham), `2004` (8,1% spam, 0,0% ham), `prescription` (6,6% spam, 0,0% ham) và `pills` (3,5% spam, 0,0% ham).

![Hình 11: Biểu đồ phân bố thuộc tính W_enron theo nhãn lớp trên Weka (xanh: ham, đỏ: spam)](../weka/figures/hinh-11.png)

➢ Kết luận từ bước phân tích dữ liệu:

- Dữ liệu có tỉ lệ lệch lớp xấp xỉ `70,7% ham : 29,3% spam`, do đó không thể chỉ dựa vào Accuracy (một bộ đoán ngây thơ luôn phán ham cũng đạt 70,7%) mà bắt buộc phải đánh giá song song **Precision, Recall, F-Measure của lớp spam** và **ROC Area**.
- Sự phân tách rõ của nhóm từ quảng cáo (`http`, `money`, `click`, `prescription`) cho phép kỳ vọng các mô hình phân lớp văn bản đạt hiệu quả cao trên tập kiểm thử nội miền; đồng thời sự áp đảo của nhóm từ nội bộ (`enron`, `hpl`, `daren`) cảnh báo trước hiện tượng suy giảm độ chính xác khi chuyển sang miền dữ liệu của tổ chức khác.

## 3. Biến đổi và lựa chọn thuộc tính

- Không gian 3.320 từ sau vector hóa vẫn chứa nhiều từ nhiễu có độ lợi thông tin thấp, gây tốn chi phí tính toán và làm suy giảm các thuật toán dựa trên khoảng cách (như k-NN) hoặc cây quyết định. Nhóm thực hiện thu giảm chiều bằng bộ lọc có giám sát **AttributeSelection**:
  - `evaluator = InfoGainAttributeEval`: đo mức giảm entropy của nhãn lớp khi biết từ $A$, $Gain(A) = Entropy(D) - Entropy_A(D)$;
  - `search = Ranker`, `numToSelect = 500`: xếp hạng giảm dần và giữ lại **500 thuộc tính từ tốt nhất**.

![Hình 12: Cấu hình bộ lọc lựa chọn thuộc tính AttributeSelection (InfoGain + Ranker 500)](../weka/figures/hinh-09.png)

➢ Kết quả thu được: tập dữ liệu được tinh gọn còn **501 thuộc tính** (500 thuộc tính từ vựng và nhãn `class`).

![Hình 13: Dữ liệu sau khi rút gọn còn 500 thuộc tính từ có Information Gain cao nhất](../weka/figures/hinh-10.png)

**Cơ chế chống rò rỉ dữ liệu (*Anti-Data Leakage*).** Các thao tác trên tab Preprocess ở Hình 8–13 chỉ nhằm minh họa trực quan quy trình biến đổi trên Weka. Trong toàn bộ thực nghiệm đánh giá mô hình ở mục III, cả hai bộ lọc `StringToWordVector` và `AttributeSelection` đều được gói vào bên trong `FilteredClassifier` đặt trên dữ liệu văn bản gốc (`train.arff`). Nhờ vậy, từ điển và điểm Information Gain chỉ được tính trên tập huấn luyện (hoặc trên 9 fold huấn luyện ở mỗi vòng kiểm chứng chéo), đảm bảo tập kiểm thử hoàn toàn khách quan.

## 4. Phân tách dữ liệu (70/30)

- **Lý do phân tách**: Tách biệt dữ liệu thành tập huấn luyện (*training set*) để ước lượng tham số mô hình và tập kiểm thử độc lập (*test set*) để đo lường khả năng tổng quát hóa thực tế, giúp phát hiện chính xác hiện tượng quá khớp (*overfitting*).
- **Quy trình thực hiện trên `enron_dedup.arff`**:
  1. Xáo trộn thứ tự bản ghi bằng bộ lọc **Randomize** với hạt giống cố định `randomSeed = 42` để đảm bảo phân bố ngẫu nhiên khách quan và tái lập được 100%.

![Hình 14: Trộn ngẫu nhiên dữ liệu bằng bộ lọc Randomize (randomSeed = 42)](../weka/figures/hinh-12.png)

  2. Áp dụng **RemovePercentage** (`percentage = 30`, `invertSelection = False`) để giữ lại 70% bản ghi làm tập huấn luyện `train.arff`.

![Hình 15: Tách 70% dữ liệu làm tập huấn luyện train.arff (3.495 email)](../weka/figures/hinh-13.png)

  3. Hoàn tác một bước về tập đã xáo trộn và áp dụng **RemovePercentage** (`percentage = 30`, `invertSelection = True`) để trích đúng 30% bản ghi còn lại làm tập kiểm thử `test.arff`.

![Hình 16: Tách 30% dữ liệu còn lại làm tập kiểm thử test.arff (1.498 email)](../weka/figures/hinh-14.png)

Bảng 6: Thống kê quy mô và tỷ lệ lớp sau bước phân tách dữ liệu 70/30

| Tập dữ liệu | Tệp lưu trữ | Tổng số email | Số thư Ham (%) | Số thư Spam (%) | Kiểm chứng giao tập |
|---|---|---|---|---|---|
| Tập huấn luyện (70%) | `train.arff` | 3.495 | 2.462 (70,4%) | 1.033 (29,6%) | $\text{Train} \cap \text{Test} = \varnothing$ |
| Tập kiểm thử (30%) | `test.arff` | 1.498 | 1.069 (71,4%) | 429 (28,6%) | $\text{Train} \cup \text{Test} = 4.993$ |
| **Tổng cộng** | `enron_dedup.arff` | **4.993** | **3.531 (70,7%)** | **1.462 (29,3%)** | Bảo toàn phân bố lớp |
