# III. Phương pháp phân lớp và thuật toán Naive Bayes

## 1. Bài toán phân lớp

- Phân lớp dữ liệu (*Classification*) là tác vụ học có giám sát dựa trên tập dữ liệu huấn luyện đã gán nhãn trước để xây dựng mô hình toán học, sau đó sử dụng mô hình nhằm dự đoán nhãn lớp cho các đối tượng dữ liệu mới chưa biết nhãn.
- Quy trình phân lớp tiêu chuẩn gồm hai giai đoạn tách biệt:
  - **Giai đoạn xây dựng mô hình (Huấn luyện)**: Thuật toán học quy luật phân tách từ 3.495 email của tập huấn luyện (70%).
  - **Giai đoạn sử dụng và đánh giá mô hình**: Kiểm định mô hình trên 1.498 email của tập kiểm thử độc lập (30%), kiểm chứng chéo 10 fold, kiểm thử ngoài nguồn (SpamAssassin) và tích hợp vào ứng dụng thực tế.

## 2. Thuật toán Multinomial Naive Bayes (Mô hình cơ sở)

### 2.1. Lý thuyết

- Naive Bayes là bộ phân lớp xác suất dựa trên định lý Bayes kết hợp giả định độc lập có điều kiện giữa các từ khi đã biết nhãn lớp $c \in \{ham, spam\}$ [2], [3], [4]:

$$P(c \mid d) = \frac{P(c)\,P(d \mid c)}{P(d)}$$

- Trong biến thể **Multinomial**, mỗi email $d$ được biểu diễn qua tần suất xuất hiện $f_w$ của từng từ $w \in V$. Loại bỏ mẫu số hằng $P(d)$ và chuyển sang không gian logarit để chống tràn số dưới (*underflow*), quy tắc quyết định tối ưu là:

$$\hat{c} = \arg\max_{c \in \{ham, spam\}} \Big[ \log P(c) + \sum_{w \in V} f_w \log P(w \mid c) \Big]$$

- Xác suất tiên nghiệm của lớp và xác suất sinh từ có làm trơn Laplace ($\alpha = 1$) khớp công thức của Weka:

$$P(c) = \frac{N_c + 1}{N + 2}, \qquad P(w \mid c) = \frac{n_{wc} + \alpha}{\sum_{w' \in V} n_{w'c} + \alpha\,|V|}$$

trong đó $N_c$ là số email thuộc lớp $c$, $N$ là tổng số email huấn luyện và $n_{wc}$ là tổng số lần từ $w$ xuất hiện trong lớp $c$. Xác suất hậu nghiệm được chuẩn hóa bằng kỹ thuật ổn định số học *log-sum-exp*.

### 2.2. Quy trình thực hiện

- **Bước 1**: Ánh xạ văn bản sang vector tần suất từ và chọn 500 từ có Information Gain cao nhất ngay bên trong bộ lọc của `FilteredClassifier` (chỉ học từ tập huấn luyện).
- **Bước 2**: Tính xác suất tiên nghiệm $\log P(ham)$ và $\log P(spam)$.
- **Bước 3**: Thống kê tổng số lần xuất hiện của mỗi từ theo từng lớp và ước lượng bảng tham số $\log P(w \mid c)$ có làm trơn Laplace.
- **Bước 4**: Với email cần phân loại, tính tổng điểm tuyến tính theo logarit cho mỗi lớp và chuẩn hóa thành xác suất dự đoán.
- **Bước 5**: Gán email vào lớp có xác suất hậu nghiệm lớn hơn (trường hợp hòa 0,5 ưu tiên lớp an toàn `ham`).
- **Bước 6**: Đánh giá trên đủ ba phương pháp kiểm thử: *Use training set*, *Cross-validation (10 folds)* và *Supplied test set*.

### 2.3. Kết quả thu được trên Weka

➢ Thiết lập trên Weka Explorer: **Classify → Choose → meta → FilteredClassifier**, với `filter = MultiFilter` (`StringToWordVector` → `AttributeSelection InfoGain 500`) và `classifier = bayes.NaiveBayesMultinomial`.

![Hình 17: Cấu hình FilteredClassifier với NaiveBayesMultinomial trên Weka](../weka/figures/hinh-15.png)

![Hình 18: Kết quả Naive Bayes khi đánh giá bằng Use training set](../weka/figures/hinh-16.png)

![Hình 19: Kết quả Naive Bayes khi đánh giá bằng Cross-validation 10 fold](../weka/figures/hinh-17.png)

![Hình 20: Kết quả Naive Bayes khi đánh giá bằng Supplied test set (1.498 email)](../weka/figures/hinh-18.png)

Bảng 7: Tổng hợp kết quả Multinomial Naive Bayes theo ba phương pháp kiểm thử trên Weka

| Thống kê đánh giá | Use training set | Cross-validation (10) | Supplied test set |
|---|---|---|---|
| Tổng số mẫu đánh giá | 3.495 | 3.495 | 1.498 |
| Correctly Classified Instances | 3.310 (94,71%) | 3.294 (94,25%) | **1.394 (93,06%)** |
| Incorrectly Classified Instances | 185 (5,29%) | 201 (5,75%) | 104 (6,94%) |
| Kappa statistic | 0,8745 | 0,8636 | 0,8320 |
| Mean absolute error (MAE) | 0,0537 | 0,0578 | 0,0674 |
| Root mean squared error (RMSE) | 0,2087 | 0,2176 | 0,2326 |
| Relative absolute error (RAE) | 12,90% | 13,88% | 16,32% |
| Root relative squared error (RRSE) | 45,73% | 47,69% | 51,44% |
| Precision / Recall / F-Measure (spam) | 0,893 / 0,933 / 0,912 | 0,886 / 0,924 / 0,905 | **0,865 / 0,897 / 0,881** |
| MCC / ROC Area / PRC Area (spam) | 0,875 / 0,979 / 0,912 | 0,864 / 0,977 / 0,904 | 0,832 / 0,974 / 0,895 |
| Ma trận nhầm lẫn `[TN FP; FN TP]` | `[2346 116; 69 964]` | `[2339 123; 78 955]` | `[1009 60; 44 385]` |

➢ Giải thích ý nghĩa các thống kê và độ đo đánh giá:

- **Correctly / Incorrectly Classified Instances**: Số lượng và tỷ lệ phần trăm mẫu được mô hình phân lớp đúng / sai.
- **Kappa statistic**: Hệ số đo mức độ đồng thuận giữa dự đoán và thực tế sau khi đã loại bỏ xác suất đoán trúng ngẫu nhiên theo phân bố lớp.
- **Mean absolute error (MAE)** & **Root mean squared error (RMSE)**: Trung bình độ lệch tuyệt đối và căn bậc hai trung bình bình phương độ lệch giữa xác suất dự đoán và nhãn thực tế (0/1).
- **Relative absolute error (RAE)** & **Root relative squared error (RRSE)**: Tỷ lệ sai số của mô hình so với bộ dự đoán cơ sở luôn dự đoán theo tần suất lớp trung bình.
- **TP Rate (Recall)** và **FP Rate**: Tỷ lệ phát hiện đúng thư rác ($TP/(TP+FN)$) và tỷ lệ chặn nhầm thư hợp lệ ($FP/(FP+TN)$).
- **Precision** và **F-Measure**: Độ chuẩn xác khi gắn nhãn spam ($TP/(TP+FP)$) và trung bình điều hòa $F = \frac{2 \cdot Precision \cdot Recall}{Precision + Recall}$.
- **MCC**, **ROC Area**, **PRC Area**: Hệ số tương quan Matthews ($[-1, 1]$), diện tích dưới đường cong ROC và diện tích dưới đường cong Precision–Recall.

## 3. Thực nghiệm đối sánh thêm 5 mô hình phân lớp trên Weka

Giữ cố định hoàn toàn bộ lọc `MultiFilter` bên trong `FilteredClassifier`, nhóm mở rộng thực nghiệm trên **5 mô hình đại diện cho 5 họ thuật toán khác nhau** để so sánh công bằng với Naive Bayes.

### 3.1. Cây quyết định J48 (C4.5)

- J48 xây dựng cây quyết định từ trên xuống theo tiêu chuẩn tỉ lệ độ lợi thông tin (*Gain Ratio*) nhằm khắc phục thiên lệch của Information Gain, kết hợp cắt tỉa hậu kiểm (`confidenceFactor = 0.25`, `minNumObj = 2`):

$$GainRatio(A) = \frac{Entropy(D) - \sum_{j=1}^{v}\frac{|D_j|}{|D|}Entropy(D_j)}{-\sum_{j=1}^{v}\frac{|D_j|}{|D|}\log_2\frac{|D_j|}{|D|}}$$

![Hình 21: Kết quả J48 khi đánh giá bằng Use training set](../weka/figures/hinh-19.png)

![Hình 22: Kết quả J48 khi đánh giá bằng Cross-validation 10 fold](../weka/figures/hinh-20.png)

![Hình 23: Kết quả J48 khi đánh giá bằng Supplied test set](../weka/figures/hinh-21.png)

➢ Cây quyết định J48 học được gồm **129 nút (65 lá, độ sâu 36)**. Để khắc phục giới hạn hiển thị chữ nhỏ của cửa sổ *Visualize tree* (Hình 24), nhóm dựng lại toàn bộ cấu trúc 129 nút của cây từ mô hình xuất ra thành ba sơ đồ chi tiết (Hình 25–27). Nhánh trái kiểm tra liên tiếp các từ khóa rác (`2004`, `prescription`, `meds`, `sex`, `dealer`, `php`, `cheap`…), trong khi nhánh phải kiểm tra các từ nghiệp vụ nội bộ (`enron`, `hpl`, `daren`, `gas`, `attached`…).

![Hình 24: Phần gốc cây quyết định J48 trên cửa sổ Visualize tree của Weka](../weka/figures/hinh-22.png)

![Hình 25: Toàn bộ cây J48 – phần thân chính (nửa trên)](figures/j48-tree-a.png)

![Hình 26: Toàn bộ cây J48 – phần thân chính (nửa dưới, nhánh http <= 0)](figures/j48-tree-b.png)

![Hình 27: Toàn bộ cây J48 – các nhánh con phụ A–D](figures/j48-tree-c.png)

### 3.2. Bốn mô hình mở rộng: Logistic Regression, SMO (Linear SVM), Random Forest và IBk (k-NN)

1. **Hồi quy Logistic (Ridge $\lambda = 1{,}0$)**: Ước lượng trực tiếp xác suất hậu nghiệm $P(spam \mid x) = \sigma(w^\top x + b) = \frac{1}{1 + e^{-(w^\top x + b)}}$ bằng tối ưu hàm mất mát Cross-Entropy có điều chuẩn $L_2$. Mô hình xét đồng thời trọng số của toàn bộ 500 từ nên không bị ràng buộc bởi giả định độc lập điều kiện.
2. **Máy vector hỗ trợ tuyến tính ($C = 1{,}0$, PolyKernel bậc 1)**: Tối ưu bài toán cực đại hóa lề phân cách thông qua hàm mất mát Hinge $\max(0, 1 - \tilde{y}_i(w^\top x_i + b))$ giải bằng thuật toán tối ưu tuần tự tối thiểu (*Sequential Minimal Optimization*) [6].
3. **Rừng ngẫu nhiên (100 cây)**: Xây dựng tổ hợp 100 cây quyết định không cắt tỉa trên các mẫu *bootstrap* độc lập; mỗi nút chỉ chọn điểm chia trên tập con ngẫu nhiên các thuộc tính rồi lấy trung bình xác suất dự đoán [7].
4. **k láng giềng gần nhất ($k = 5$, trọng số nghịch đảo khoảng cách)**: Phân lớp dựa trên khoảng cách Euclid tới $k = 5$ email huấn luyện gần nhất, có gán trọng số tỉ lệ nghịch với khoảng cách.

### 3.3. Đánh giá so sánh toàn diện 6 mô hình trên Weka

Bảng 8: Đối sánh kết quả 6 mô hình trên Weka qua ba phương pháp kiểm thử (Accuracy / F-Measure lớp spam)

| Mô hình phân lớp (Weka 3.8.7) | Use training set (3.495) | Cross-validation 10 (3.495) | Supplied test set (1.498) | Độ chênh Train – Test |
|---|---|---|---|---|
| **Random Forest** (`I=100`) | **99,71% / 0,995** | **97,08% / 0,951** | **97,40% / 0,955** | 2,31% |
| **Logistic Regression** (`R=1.0`) | 98,63% / 0,977 | 95,88% / 0,932 | 96,26% / 0,937 | 2,37% |
| **Naive Bayes Multinomial** (cơ sở) | 94,71% / 0,912 | 94,25% / 0,905 | 93,06% / 0,881 | **1,65%** |
| **SMO – Linear SVM** (`C=1.0`) | 94,74% / 0,904 | 92,85% / 0,868 | 92,86% / 0,863 | 1,88% |
| **J48 – Cây quyết định** (`C=0.25`) | 95,54% / 0,927 | 93,05% / 0,885 | 91,86% / 0,867 | 3,68% |
| **IBk – k-NN** (`K=5`, Euclid) | 98,37% / 0,973 | 91,53% / 0,864 | 91,46% / 0,857 | 6,91% |

Bảng 9: Tổng hợp các thống kê đánh giá của 6 mô hình trên tập kiểm thử độc lập Weka (1.498 email)

| Mô hình (Weka) | Đúng / Sai | Accuracy | Kappa | MAE / RMSE | Precision | Recall | F-Measure | ROC Area |
|---|---|---|---|---|---|---|---|---|
| **Random Forest** | 1459 / 39 | **97,40%** | **0,936** | 0,086 / **0,170** | 0,951 | 0,958 | **0,955** | **0,992** |
| **Logistic Regression** | 1442 / 56 | 96,26% | 0,910 | **0,065** / 0,178 | 0,912 | **0,963** | 0,937 | **0,992** |
| **Naive Bayes** | 1394 / 104 | 93,06% | 0,832 | 0,067 / 0,233 | 0,865 | 0,897 | 0,881 | 0,974 |
| **SMO (Linear SVM)** | 1391 / 107 | 92,86% | 0,816 | 0,071 / 0,267 | **0,955** | 0,788 | 0,863 | 0,886 |
| **J48 (C4.5)** | 1376 / 122 | 91,86% | 0,809 | 0,097 / 0,243 | 0,815 | 0,925 | 0,867 | 0,968 |
| **IBk (k=5)** | 1370 / 128 | 91,46% | 0,797 | 0,115 / 0,250 | 0,821 | 0,897 | 0,857 | 0,966 |

*(Số lượng chặn nhầm thư hợp lệ FP / bỏ sót thư rác FN trên 1.498 email lần lượt là: Random Forest `21 / 18`, Logistic Regression `40 / 16`, Naive Bayes `60 / 44`, SMO `16 / 91`, J48 `90 / 32`, IBk `84 / 44`.)*

![Hình 28: Biểu đồ đối sánh 4 độ đo chính của 6 mô hình trên Weka (tập kiểm thử 1.498 email)](results/figures/compare_6models_weka.png)

## 4. Kiểm định giả thuyết thống kê 6 mô hình (Weka Experimenter)

Trên **Weka Experimenter**, nhóm chạy 10 lần × 10-fold CV trên `train.arff` (100 lần đánh giá/mô hình = **600 lượt huấn luyện – kiểm thử** trong `experiment_6models.arff`), sử dụng kiểm định t ghép cặp có hiệu chỉnh phương sai (*PairedCorrectedTTester*, $\alpha = 0{,}05$ hai phía) với công thức Nadeau & Bengio:

$$t = \frac{\bar{d}}{\sqrt{\left(\frac{1}{k} + \frac{n_2}{n_1}\right)\hat{\sigma}^2}}, \qquad k = 100,\ \frac{n_2}{n_1} = \frac{1}{9}$$

![Hình 29: Thiết lập thí nghiệm kiểm chứng chéo lặp lại 10×10 fold trên Weka Experimenter](../weka/figures/hinh-23.png)

![Hình 30: Phân tích kiểm định Paired T-Tester (corrected) trên Weka Experimenter](../weka/figures/hinh-24.png)

Bảng 10: Kết quả kiểm định thống kê 6 mô hình trên 100 fold đánh giá (base: Naive Bayes; `v`: tốt hơn NB có ý nghĩa; `*`: kém hơn NB có ý nghĩa ở mức 0,05)

| Độ đo (spam) | Naive Bayes (base) | J48 | Logistic | SMO (SVM) | Random Forest | IBk (k=5) |
|---|---|---|---|---|---|---|
| **F-Measure** | 0,905 ± 0,017 | 0,888 ± 0,024 ;; p = 0,072 | **0,932 ± 0,017 (v)** ;; p = 2,9e-4 | 0,867 ± 0,028 (\*) ;; p = 1,8e-4 | **0,952 ± 0,014 (v)** ;; p = 3,0e-9 | 0,868 ± 0,021 (\*) ;; p = 2,1e-5 |
| **Accuracy (%)** | 94,27 ± 1,09 | 93,16 ± 1,49 ;; p = 0,058 | **95,90 ± 1,04 (v)** ;; p = 3,1e-4 | 92,80 ± 1,39 (\*) ;; p = 0,0057 | **97,13 ± 0,82 (v)** ;; p = 1,8e-9 | 91,79 ± 1,37 (\*) ;; p = 7,9e-6 |
| **Precision** | 0,887 ± 0,026 | 0,863 ± 0,030 (\*) ;; p = 0,037 | **0,917 ± 0,029 (v)** ;; p = 0,0049 | **0,953 ± 0,025 (v)** ;; p = 5,5e-9 | **0,943 ± 0,019 (v)** ;; p = 3,2e-9 | 0,830 ± 0,031 (\*) ;; p = 3,0e-6 |
| **Recall** | 0,925 ± 0,021 | 0,914 ± 0,032 ;; p = 0,426 | **0,949 ± 0,020 (v)** ;; p = 0,0169 | 0,796 ± 0,045 (\*) ;; p = 8,5e-15 | **0,961 ± 0,018 (v)** ;; p = 4,2e-4 | 0,911 ± 0,028 ;; p = 0,227 |
| **ROC Area** | 0,976 ± 0,007 | 0,968 ± 0,012 ;; p = 0,079 | **0,990 ± 0,005 (v)** ;; p = 6,2e-7 | 0,890 ± 0,022 (\*) ;; p = 4,9e-19 | **0,994 ± 0,003 (v)** ;; p = 1,5e-10 | 0,970 ± 0,009 ;; p = 0,119 |

➢ **Kết luận kiểm định giả thuyết** (đối chiếu cặp giả thuyết $H_0 / H_1$ ở mục I.4 với mức ý nghĩa $\alpha = 0{,}05$, hai phía, theo độ đo chính F-Measure của lớp spam):

- **Bác bỏ $H_0$, chấp nhận $H_1$** đối với **4 mô hình** gồm **Random Forest**, **Logistic Regression**, **SMO** và **IBk** (đều có $p < 0{,}001 < 0{,}05$). Cụ thể, Random Forest ($p = 3{,}0\times 10^{-9}$) và Logistic Regression ($p = 2{,}9\times 10^{-4}$) đạt F-Measure cao hơn Naive Bayes có ý nghĩa thống kê (`v`), trong khi SMO ($p = 1{,}8\times 10^{-4}$) và IBk ($p = 2{,}1\times 10^{-5}$) đạt F-Measure thấp hơn Naive Bayes có ý nghĩa thống kê (`*`) trên biểu diễn đếm từ mặc định của Weka.
- **Chưa đủ bằng chứng bác bỏ $H_0$** đối với **J48** ($p = 0{,}072 > 0{,}05$): mặc dù Naive Bayes có F-Measure trung bình cao hơn J48 (+0,017), mức chênh lệch này chưa đạt ngưỡng ý nghĩa thống kê ở $\alpha = 0{,}05$ (riêng ở độ đo phụ Precision, Naive Bayes cao hơn J48 có ý nghĩa với $p = 0{,}037$).

## 5. Phân tích chuyên sâu kết quả thực nghiệm và trường hợp lỗi

1. **Giải thích sự vượt trội của Random Forest và Logistic Regression (`v`, $p < 0{,}001$)**: Trong email spam, nhiều từ khóa xuất hiện theo cụm tương quan mạnh (`free` đi kèm `money`, `click`, `http`). Naive Bayes cộng độc lập từng log-tỉ-số nên dễ đánh giá quá mức khi gặp từ trùng lặp, trong khi Logistic Regression điều chỉnh trọng số đồng thời dưới điều chuẩn $L_2$. Mặt khác, Random Forest kết hợp 100 cây con ngẫu nhiên đã triệt tiêu phương sai của cây đơn J48, giúp giảm lỗi chặn nhầm thư thật từ **90 thư (J48)** xuống chỉ còn **21 thư (Random Forest)**.
2. **Phân tích hiện tượng quá khớp (*Overfitting Gap*)**: Ở Bảng 8, Naive Bayes có độ sụt giảm Accuracy từ Training sang Test nhỏ nhất (**1,65%**), chứng tỏ mô hình ít tham số rất bền vững. Ngược lại, **IBk ($k=5$)** sụt tới **6,91%** (98,37% xuống 91,46%) và **J48** sụt **3,68%** do khoảng cách Euclid trong không gian đếm từ 500 chiều bị chi phối bởi độ dài văn bản và cây quyết định sâu 36 tầng bị khớp quá sát vào tập huấn luyện.
3. **Đánh đổi Precision – Recall ở SMO (Linear SVM)**: Trên Weka, SMO mặc định chuẩn hóa min–max từng cột tần suất từ về $[0, 1]$. Vì các từ công việc như `W_enron` có giá trị cực đại tới 146 lần, giá trị sau chuẩn hóa của phần lớn email bị co nhỏ gần 0, làm biên quyết định dịch về phía bảo thủ: SMO đạt **Precision cao nhất toàn bảng (0,955 – chỉ chặn nhầm 16/1.069 thư hợp lệ)** nhưng bỏ sót nhiều spam hơn (Recall 0,788). Khi chuyển sang biểu diễn nhị phân $0/1$ tự cài đặt ở mục IV.2, nhược điểm co tỷ lệ này được khắc phục hoàn toàn và F-Measure của Linear SVM tăng từ 0,863 lên **0,923**.

![Hình 31: Các từ vựng đặc trưng nhất đẩy dự đoán về lớp Spam (đỏ) và lớp Ham (xanh) theo Naive Bayes](results/figures/top_words_nb.png)

Bảng 11: Phân tích các trường hợp phân loại sai tiêu biểu trên tập kiểm thử

| Loại lỗi phân lớp | Nội dung email thực tế (rút gọn) | Nguyên nhân kỹ thuật |
|---|---|---|
| Bỏ sót spam (*False Negative*) | `"Subject: "` (thư rỗng phần thân) | Không khớp bất kỳ từ nào trong 500 thuộc tính; mô hình rơi về tiên nghiệm lớp Ham (70,4%) |
| Bỏ sót spam (*False Negative*) | `"Subject: holiday e - cards"` | Văn bản quá ngắn (3 từ phổ thông), không chứa từ khóa quảng cáo đặc thù |
| Chặn nhầm ham (*False Positive*) | `"Subject: important video announcement … please go to to access the video"` | Thông báo nội bộ nhưng dùng cấu trúc kêu gọi bấm liên kết giống hệt email quảng cáo |
| Chặn nhầm ham (*False Positive*) | `"Subject: please note my new email address … yahoo . com"` | Thư cá nhân ngắn, vắng bóng từ vựng nghiệp vụ Enron nhưng lại chứa tên miền thư miễn phí |

## 6. Kiểm thử khả năng tổng quát hóa trên nguồn khác (SpamAssassin)

Để đánh giá công bằng hiện tượng lệch miền trên cùng một biểu diễn đầu vào, nhóm sử dụng cả **6 mô hình tự cài đặt bằng Python** (học trên bộ đặc trưng nhị phân 1.000 từ $\chi^2$ từ tập huấn luyện Enron, trình bày ở mục IV.2) để dự đoán trực tiếp **5.267 email sạch của bộ SpamAssassin** [10] mà không huấn luyện lại. Lưu ý rằng các chỉ số trên `Enron Test` trong Bảng 12 (ví dụ Naive Bayes đạt 93,79%) đều thuộc nhánh Python dùng 1.000 từ nhị phân để đối chiếu đồng nhất với `SpamAssassin`, nên khác nhẹ so với kết quả nhánh Weka dùng 500 từ đếm tần suất ở Bảng 7–9 (93,06%).

Bảng 12: Đối sánh kết quả 6 mô hình Python tự cài đặt (1.000 từ $\chi^2$) giữa tập Enron Test và nguồn ngoài SpamAssassin

| Mô hình (Python tự cài đặt) | Accuracy (Enron Test) | F-Measure (Enron Test) | Accuracy (SpamAssassin) | Precision (SA) | Recall (SA) | F-Measure (SA) |
|---|---|---|---|---|---|---|
| **Logistic Regression** | **96,66%** | **0,943** | 59,33% | 0,382 | 0,942 | 0,544 |
| **Random Forest** (50 cây) | 95,66% | 0,925 | 59,71% | 0,381 | 0,904 | 0,536 |
| **Linear SVM** | 95,39% | 0,923 | 55,82% | 0,361 | 0,931 | 0,520 |
| **k-NN ($k=5$, Cosine)** | 94,53% | 0,898 | **74,52%** | **0,504** | 0,622 | **0,557** |
| **Multinomial Naive Bayes** | 93,79% | 0,896 | 44,33% | 0,314 | **0,985** | 0,476 |
| **Cây quyết định (CART)** | 92,66% | 0,880 | 44,88% | 0,294 | 0,815 | 0,432 |

![Hình 32: Ma trận nhầm lẫn của mô hình cơ sở Naive Bayes trên bộ SpamAssassin ngoài nguồn](results/figures/confusion_nb_external.png)

➢ Phân tích hiện tượng lệch miền (*Domain Shift*): Trên SpamAssassin, Recall lớp spam của hầu hết mô hình vẫn rất cao (90,4%–98,5%), chứng tỏ từ vựng thư rác có tính phổ quát cao; tuy nhiên thư hợp lệ của SpamAssassin không chứa các từ nội bộ (`enron`, `hpl`, `gas`) nên bị Naive Bayes và Cây quyết định gắn nhầm thành spam hàng loạt (Accuracy ~44%). Đáng chú ý, **k-NN dùng độ tương đồng Cosine đạt tới 74,52% Accuracy (F-Measure cao nhất 0,557)** nhờ chỉ dự đoán spam khi văn bản mới thực sự chia sẻ nhiều từ khóa với các mẫu spam láng giềng thay vì bị chi phối bởi sự vắng mặt của từ nội bộ Enron.
