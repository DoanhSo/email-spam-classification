# IV. Triển khai thuật toán (Python)

## 1. Xây dựng và cài đặt mã nguồn 6 thuật toán phân lớp (NumPy)

Để nắm vững bản chất toán học thay vì phụ thuộc vào thư viện hộp đen, nhóm **tự cài đặt hoàn toàn cả 6 thuật toán phân lớp bằng ngôn ngữ Python (chỉ dùng thư viện tính toán mảng `NumPy`)** trong gói `src/spam_detector/models/`. Toàn bộ 6 lớp mô hình tuân thủ giao thức chung trong `models/base.py` (`fit`, `predict`, `predict_proba` hoặc `decision_function`, `explain`, `to_dict`/`from_dict`) và được kiểm thử tự động bằng 122 bài test `pytest`.

### 1.1. Multinomial Naive Bayes

Cài đặt chính xác công thức làm trơn Laplace của Weka, nhân ma trận vector hóa trong không gian logarit và chuẩn hóa bằng *log-sum-exp*:

```python
def fit(self, X, y):
    counts = count_matrix(X)
    labels = binary_labels(y, counts.shape[0], require_both=True)
    cls_n = np.bincount(labels, minlength=2).astype(np.float64)
    self.class_log_prior_ = np.log((cls_n + 1) / (cls_n.sum() + 2))
    wc = np.vstack([counts[labels == c].sum(axis=0) for c in (0, 1)])
    denom = wc.sum(axis=1, keepdims=True) + self.alpha * wc.shape[1]
    self.feature_log_prob_ = np.log((wc + self.alpha) / denom)
    return self

def predict_proba(self, X):
    counts = count_matrix(X, self.feature_log_prob_.shape[1])
    scores = counts @ self.feature_log_prob_.T + self.class_log_prior_
    scores -= scores.max(axis=1, keepdims=True)
    probs = np.exp(scores)
    return probs / probs.sum(axis=1, keepdims=True)
```

### 1.2. Cây quyết định CART và Rừng ngẫu nhiên

- **Cây quyết định nhị phân (`DecisionTreeClassifier`)**: Dựng cây bằng ngăn xếp lặp (tránh tràn đệ quy với cây sâu), vector hóa phép tính độ tạp chất Gini có trọng số trên toàn bộ các cột ứng viên và kiểm tra điều kiện dừng (`max_depth = 15`, `min_samples_split = 10`):

```python
p_left = left_spam[columns] / left_n[columns]
p_right = right_spam[columns] / right_n[columns]
impurity = (
    left_n[columns] * 2 * p_left * (1 - p_left)
    + right_n[columns] * 2 * p_right * (1 - p_right)
) / node.n_samples
best = int(np.argmin(impurity))
```

- **Rừng ngẫu nhiên (`RandomForestClassifier`)**: Huấn luyện $B = 50$ cây độc lập trên các mẫu *bootstrap* có hoàn lại; tại mỗi nút phân nhánh chỉ rút ngẫu nhiên không hoàn lại $k_{\text{sub}} = \lfloor\sqrt{D}\rfloor$ thuộc tính từ vựng rồi tích lũy độ giảm Gini chuẩn hóa thành `feature_importances_`:

```python
for _ in range(self.n_estimators):
    seed_i = int(master_rng.integers(0, 2**31 - 1))
    tree_rng = np.random.default_rng(seed_i)
    boot = tree_rng.integers(0, n_samples, size=n_samples)
    tree = self._fit_single_tree(
        matrix[boot], labels[boot], k_sub, tree_rng, importances
    )
    trees.append(tree)
```

### 1.3. Logistic Regression và Linear SVM

- **Logistic Regression (`LogisticRegressionClassifier`)**: Cài đặt hàm sigmoid tách miền âm/dương để chống tràn số `exp`, tối ưu hàm mất mát Binary Cross-Entropy có điều chuẩn $\frac{\lambda}{2}\|w\|_2^2$ ($\lambda = 10^{-3}$) bằng Gradient Descent kết hợp tìm bước nhảy đơn điệu Armijo:

```python
diff = probs - y_float
grad_w = (matrix.T @ diff) / n_samples + self.reg_lambda * w
grad_b = float(np.mean(diff))
cand_w, cand_b = w - step * grad_w, b - step * grad_b
```

- **Linear SVM (`LinearSVMClassifier`)**: Chuyển nhãn $\{0, 1\} \mapsto \{-1, +1\}$, tối ưu hàm mục tiêu lề mềm $\frac{\lambda}{2}\|w\|_2^2 + \frac{1}{N}\sum \max(0, 1 - \tilde{y}_i(w^\top x_i + b))$ bằng phương pháp dưới đạo hàm (*Subgradient Descent*) trên tập các mẫu vi phạm lề ($\tilde{y}_i f(x_i) < 1$):

```python
violated = margins < 1.0
active_y = np.where(violated, y_signed, 0.0)
grad_w = self.reg_lambda * w - (matrix.T @ active_y) / n_samples
grad_b = -float(np.mean(active_y))
eta = self.lr / np.sqrt(1.0 + step_idx / 40.0)
w, b = w - eta * grad_w, b - eta * grad_b
```

![Hình 33: Đường hội tụ hàm mục tiêu theo vòng lặp của Logistic Regression và Linear SVM tự cài đặt](results/figures/loss_curves_lr_svm.png)

### 1.4. k láng giềng gần nhất – k-NN

Cài đặt `KNNClassifier` ($k = 5$) tính ma trận độ tương đồng **Cosine** vector hóa giữa tập truy vấn và 3.495 mẫu nhớ huấn luyện, kết hợp bỏ phiếu trọng số theo độ tương đồng và cơ chế dự phòng an toàn khi vector truy vấn bằng $\mathbf{0}$:

```python
safe_q = np.where(zero_query, 1.0, q_norms)[:, None]
safe_t = np.where(
    self.train_norms_ <= 1e-12, 1.0, self.train_norms_
)[None, :]
sim = np.clip((matrix @ train_f64.T) / (safe_q * safe_t), -1.0, 1.0)
distances = 1.0 - sim
```

## 2. Chạy kiểm chứng mã nguồn và đối sánh thực nghiệm với Weka

Nhóm đóng gói toàn bộ quy trình thực nghiệm thành giao diện dòng lệnh `spam_detector.cli` (`compare-weka`, `report-run`, `predict-text`). Hình 34 ghi lại kết quả thực thi trực tiếp chương trình trên cửa sổ Windows PowerShell:

![Hình 34: Kết quả chạy thực tế mã nguồn kiểm chứng Weka và huấn luyện 6 thuật toán trên PowerShell](figures/cli-run-output.png)

Bảng 13: Kết quả đối chiếu Naive Bayes tự viết bằng Python với Weka trên cùng vector 500 từ (1.498 email)

| Tiêu chí kiểm chứng | Python (tự viết bằng NumPy) | Weka 3.8.7 (`NaiveBayesMultinomial`) |
|---|---|---|
| Số email kiểm thử | 1.498 | 1.498 |
| Số email cho dự đoán trùng khớp | **1.498 / 1.498 (100,00%)** | |
| Sai lệch xác suất tuyệt đối lớn nhất | 0,000498 (do Weka làm tròn 3 chữ số thập phân) | |
| Ma trận nhầm lẫn `[TN FP; FN TP]` | `[1009 60; 44 385]` | `[1009 60; 44 385]` |
| Accuracy / Precision / Recall / F-Measure | 93,06% / 0,865 / 0,897 / 0,881 | 93,06% / 0,865 / 0,897 / 0,881 |

➢ Kết quả trên từng email của chương trình Python tự viết **trùng khớp tuyệt đối 100% với Weka**, khẳng định công thức học và suy luận xác suất được cài đặt hoàn toàn chính xác.

Tiếp theo, cả 6 mô hình tự viết được huấn luyện trên cùng bộ đặc trưng nhị phân 1.000 từ chọn theo $\chi^2$ (*Chi-square*, học độc lập trên `train.arff`), đánh giá trên 1.498 email `test.arff` và đóng gói kèm mã băm SHA-256:

Bảng 14: Tổng hợp kết quả thực nghiệm 6 mô hình tự cài đặt (Python) và đối sánh với Weka

| Mô hình (NumPy) | Accuracy | Precision | Recall | F-Measure | Ma trận `[TN FP; FN TP]` | Học / Test | F1 Weka |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** | **96,66%** | 0,916 | **0,972** | **0,943** | `[1031 38; 12 417]` | 2,68s / 0,009s | 0,937 |
| **Random Forest (50)** | 95,66% | 0,914 | 0,937 | 0,925 | `[1031 38; 27 402]` | 3,66s / 0,109s | **0,955** |
| **Linear SVM** | 95,39% | 0,883 | 0,967 | 0,923 | `[1014 55; 14 415]` | 3,45s / 0,009s | 0,863 |
| **k-NN ($k=5$, Cosine)** | 94,53% | **0,960** | 0,844 | 0,898 | `[1054 15; 67 362]` | 0,11s / 0,404s | 0,857 |
| **Naive Bayes** | 93,79% | 0,859 | 0,937 | 0,896 | `[1003 66; 27 402]` | **0,07s** / 0,019s | 0,881 |
| **Cây quyết định** | 92,66% | 0,828 | 0,939 | 0,880 | `[985 84; 26 403]` | 0,11s / **0,005s** | 0,867 |

![Hình 35: Biểu đồ đối sánh 6 mô hình tự cài đặt bằng Python trên tập kiểm thử Enron (1.498 email)](results/figures/compare_6models_python.png)

![Hình 36: Lưới ma trận nhầm lẫn của cả 6 mô hình tự cài đặt trên tập kiểm thử 1.498 email](results/figures/confusion_grid_6models.png)

## 3. Phát triển ứng dụng Web kiểm tra và giải thích tường minh từ kết quả khai phá

Từ 6 gói mô hình đã nghiệm thu, nhóm phát triển ứng dụng web hoàn chỉnh bằng **Streamlit** để đưa kết quả khai phá dữ liệu vào sử dụng trực quan.

### 3.1. Kiến trúc phần mềm 3 tầng và xử lý đầu vào

- **Tầng lưu trữ mô hình bất biến**: Mỗi mô hình được lưu kèm bộ từ điển đặc trưng, trọng số/cấu trúc mô hình, số liệu kiểm thử và thông tin mã băm kiểm tra toàn vẹn `SHA-256`.
- **Tầng dịch vụ suy luận độc lập giao diện**: Xác thực cấu hình hệ thống, kiểm tra mã băm SHA-256 khi khởi tạo (nếu tệp mô hình bị sửa đổi sẽ từ chối nạp ngay), chuẩn hóa chuỗi đầu vào theo quy tắc thống nhất và trích xuất trọng số đóng góp của từng từ khớp từ điển:

```python
def prepare_email(self, subject: str, body: str) -> str:
    if not isinstance(subject, str) or not isinstance(body, str):
        raise ValueError("Dữ liệu đầu vào không hợp lệ.")
    if not body.strip():
        raise ValueError("Vui lòng nhập nội dung email.")
    subj = subject.strip()
    combined = f"Subject: {subj}\n{body}" if subj else body
    max_len = self.config["max_characters"]
    if len(combined) > max_len:
        raise ValueError(f"Email vượt giới hạn {max_len:,} ký tự.")
    return combined
```

- **Tầng giao diện tương tác 2 Tab**:
  - **Tab 1 – Kiểm tra & Giải thích tường minh**: Hỗ trợ 5 nút kịch bản mẫu 1-Click, tải tệp email từ máy, chuyển đổi tức thì giữa chế độ *Một mô hình* và *So sánh cả 6 mô hình*, hiển thị thước đo ngưỡng quyết định, **tô sáng trực tiếp từ vựng đóng góp ngay trên văn bản bức thư (Token X-Ray, có escape chống XSS)** và biểu đồ giải thích cơ chế toán học riêng của từng mô hình.
  - **Tab 2 – Thực nghiệm & Hồ sơ 6 mô hình**: Tích hợp bảng tra cứu kết quả thực nghiệm Enron Test, SpamAssassin, Weka `10×10 CV` và hồ sơ công thức của cả 6 thuật toán.

Bảng 15: Bảng ánh xạ kết quả đầu ra và xử lý ngoại lệ của ứng dụng dự đoán

| Đầu ra hiển thị | Điều kiện kích hoạt | Thông tin giải thích đi kèm trên giao diện |
|---|---|---|
| **Mô hình dự đoán: Spam (thư rác)** | Xác suất / Tỷ lệ lá $> 50\%$ hoặc `Margin > 0.000` | Thước đo vượt ngưỡng, tô đỏ các từ đẩy về Spam trên thư, biểu đồ trọng số / số cây / láng giềng bầu Spam |
| **Mô hình dự đoán: Thư thường (ham)** | Xác suất / Tỷ lệ lá $\le 50\%$ hoặc `Margin <= 0.000` | Thước đo vùng an toàn, tô xanh các từ đẩy về Ham trên thư, đường đi nút lá / láng giềng Ham |
| **Đồng thuận / Phân hóa `X/6` mô hình** | Chế độ *So sánh mô hình sẵn sàng* | Thanh tỷ lệ đồng thuận của 6 mô hình, bảng đối chiếu 6 dòng và thanh chọn soi chi tiết từng mô hình |
| **Không dự đoán được** | Email không khớp từ nào trong từ điển (`matched_features == 0`) | Cảnh báo rõ ràng email nằm ngoài phạm vi từ vựng đã học nên không đủ cơ sở kết luận |

### 3.2. Thực hành chạy ứng dụng trên các kịch bản thực tế

➢ **Kịch bản 1 – Phát hiện email quảng cáo dược phẩm (Spam)**: Ứng dụng dự đoán chính xác **Spam**, thanh thước đo đạt 100%, khung *Token X-Ray* tô đỏ trực tiếp các từ khóa rác ngay trong bức thư (`prescription`, `meds`, `pills`, `online`, `viagra`, `cialis`, `prices`) kèm biểu đồ mức đóng góp *log-odds*:

![Hình 37: Giao diện dự đoán email Spam với tô sáng từ vựng trực tiếp (Token X-Ray) và thước đo ngưỡng](figures/demo-spam.png)

➢ **Kịch bản 2 – Kiểm tra email công việc nội bộ (Thư thường / Ham)**: Mô hình nhận diện chính xác **Thư thường (ham)** nhờ các từ nghiệp vụ có trọng số âm mạnh (`enron`, `gas`, `meter`, `contract`, `attached`, `meeting`) được tô xanh trực tiếp trên văn bản:

![Hình 38: Giao diện dự đoán email hợp lệ (Ham) với các từ đóng góp âm được tô xanh tường minh](figures/demo-ham.png)

➢ **Kịch bản 3 – Đối sánh đồng thời cả 6 mô hình trên cùng một bức thư**: Chuyển sang chế độ *So sánh mô hình sẵn sàng*, ứng dụng chạy song song cả 6 thuật toán tự cài đặt, hiển thị thẻ đồng thuận, bảng đối chiếu loại điểm (xác suất, tỷ lệ lá, biên Margin SVM), độ phủ từ vựng và thời gian suy luận tính bằng mili-giây:

![Hình 39: Chế độ đối sánh trực tiếp cả 6 mô hình và soi chi tiết từng mô hình trên ứng dụng Web](figures/demo-compare-6models.png)

➢ **Kịch bản 4 – Dữ liệu nằm ngoài phạm vi từ vựng**: Khi nhập văn bản không chứa bất kỳ từ nào thuộc từ điển đã học (`zzzzzz qqqqqq xxxxxx`), mô hình cơ sở trả về thông báo tường minh **"Không dự đoán được: email không chứa từ nào trong bộ từ vựng của mô hình"**:

![Hình 40: Kết quả xử lý an toàn khi nhập dữ liệu ngoài phạm vi từ điển (Không dự đoán được)](figures/demo-khong-du-doan.png)

➢ **Kịch bản 5 – Tra cứu bảng thực nghiệm & hồ sơ kỹ thuật 6 mô hình**: Tại Tab 2 của ứng dụng, người dùng đối chiếu trực tiếp toàn bộ chỉ số đánh giá trên Enron, SpamAssassin và Weka cùng cảnh báo học thuật về lệch miền dữ liệu:

![Hình 41: Tab tra cứu kết quả thực nghiệm và hồ sơ công thức 6 mô hình tích hợp trên ứng dụng](figures/demo-benchmark-tab.png)
