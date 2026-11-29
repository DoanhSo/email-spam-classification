# Hệ thống phát hiện email spam/rác (6 Mô hình Khai phá dữ liệu)

Bài tập lớn môn **Khai phá dữ liệu**, Trường Đại học Thủy Lợi. Giảng viên: TS. Trần Mạnh Tuấn.

Phân loại email tiếng Anh thành **ham** (thư hợp lệ) và **spam** (thư rác) bằng **6 mô hình phân lớp**: **Multinomial Naive Bayes** (mô hình cơ sở), **Decision Tree (CART / J48)**, **Logistic Regression**, **Linear SVM (Hinge / SMO)**, **Random Forest** và **k-NN (Cosine / IBk)**. Quy trình khai phá dữ liệu và kiểm định giả thuyết `10×10 CV` thực hiện trên **Weka 3.8.7**; cả **6 thuật toán đều được tự cài đặt từ đầu bằng Python (NumPy)**, đóng gói kèm kiểm tra toàn vẹn SHA-256 và tích hợp lên ứng dụng Demo Streamlit.

## Nhóm 12 – Lớp 65CNTT

| STT | Họ tên | MSSV |
|---|---|---|
| 1 | Nguyễn Quốc Doanh (nhóm trưởng) | 2351060429 |
| 2 | Nguyễn Thái Dương | 2351060435 |
| 3 | Lê Hữu Hiệu | 2351060446 |
| 4 | Thân Đức Minh | 2351060467 |

## Sản phẩm

| Sản phẩm | Vị trí |
|---|---|
| Báo cáo Word | [reports/bao-cao/BaoCao_Nhom12_SpamEmail.docx](reports/bao-cao/BaoCao_Nhom12_SpamEmail.docx) |
| Đối chiếu với báo cáo mẫu | [reports/bao-cao/REVIEW.md](reports/bao-cao/REVIEW.md) |
| Hướng dẫn thao tác Weka | [reports/weka/CHECKLIST.md](reports/weka/CHECKLIST.md) |
| Số liệu 6 mô hình Weka & Kiểm định | [reports/weka/results/so-lieu.md](reports/weka/results/so-lieu.md) |
| Demo kiểm tra & so sánh 6 mô hình | [app/streamlit_app.py](app/streamlit_app.py) |

## Kết quả chính

Dữ liệu: bộ **Enron-Spam** (Kaggle, 5171 email). Sau khi loại 178 bản ghi trùng còn **4993 email** (3531 ham, 1462 spam), chia **70/30** thành 3495 email huấn luyện và 1498 email kiểm thử.

### 1. Trên Weka 3.8.7 (`FilteredClassifier`: `StringToWordVector` → `InfoGain 500`)

| Mô hình (Weka) | Use training set | Cross-validation 10 | Tập kiểm thử (1498) | F-Measure spam (kiểm thử) | Kiểm định 10×10 CV so với NB |
|---|---|---|---|---|---|
| **Random Forest** (`I=100`) | **99,71%** | **97,08%** | **97,40%** | **0,955** | Tốt hơn có ý nghĩa (`v`, $p = 3{,}0\text{e-}9$) |
| **Logistic Regression** (`R=1.0`) | 98,63% | 95,88% | 96,26% | 0,937 | Tốt hơn có ý nghĩa (`v`, $p = 2{,}9\text{e-}4$) |
| **Naive Bayes Multinomial** (base) | 94,71% | 94,25% | 93,06% | 0,881 | Mô hình cơ sở |
| **SMO – Linear SVM** (`C=1.0`) | 94,74% | 92,85% | 92,86% | 0,863 | Kém hơn về F1 (`*`), tốt hơn về Precision (`v`) |
| **J48 (C4.5)** | 95,54% | 93,05% | 91,86% | 0,867 | Chưa khác biệt F1 ($p = 0{,}072$) |
| **IBk (k-NN, k=5)** | 98,37% | 91,53% | 91,46% | 0,857 | Kém hơn có ý nghĩa (`*`, $p = 2{,}1\text{e-}5$) |

### 2. Trên Python tự cài đặt bằng NumPy (1.000 từ nhị phân Chi-square học trên `train.arff`)

| Mô hình (NumPy) | Accuracy (Enron Test) | Precision (spam) | Recall (spam) | F-Measure (spam) | SpamAssassin (Ngoài nguồn) |
|---|---|---|---|---|---|
| **Logistic Regression** | **96,66%** | 0,916 | **0,972** | **0,943** | 59,33% (F1 0,544) |
| **Random Forest (50 cây)** | 95,66% | 0,914 | 0,937 | 0,925 | 59,71% (F1 0,536) |
| **Linear SVM** | 95,39% | 0,883 | 0,967 | 0,923 | 55,82% (F1 0,520) |
| **k-NN (k=5, Cosine)** | 94,53% | **0,960** | 0,844 | 0,898 | **74,52% (F1 0,557)** |
| **Multinomial Naive Bayes** | 93,79% | 0,859 | 0,937 | 0,896 | 44,33% (F1 0,476) |
| **Decision Tree (CART)** | 92,66% | 0,828 | 0,939 | 0,880 | 44,88% (F1 0,432) |

- **Đối chiếu tuyệt đối:** Naive Bayes tự viết bằng Python cho **cùng dự đoán với Weka trên 1498/1498 email** kiểm thử khi dùng chung vector từ Weka batch filtering.

## Cấu trúc thư mục

```text
app/streamlit_app.py                  Demo kiểm tra & so sánh 6 mô hình
src/spam_detector/
  models/naive_bayes.py               Multinomial Naive Bayes tự viết (NumPy)
  models/decision_tree.py             Cây quyết định CART Gini tự viết (NumPy)
  models/logistic_regression.py       Logistic Regression L2 tự viết (NumPy)
  models/svm.py                       Linear SVM Hinge Loss tự viết (NumPy)
  models/random_forest.py             Random Forest (Bootstrap + Subspace, NumPy)
  models/knn.py                       k-NN Cosine / Euclidean tự viết (NumPy)
  model_releases.py, nb_release.py    Đóng gói SHA-256 và dự đoán văn bản cho 6 mô hình
  report_experiments.py               Thực nghiệm Python 6 mô hình trên Enron 70/30 & SpamAssassin
  weka_benchmark.py                   Tự động chạy 6 mô hình & kiểm định 10x10 CV trên Weka 3.8.7
  weka_io.py, weka_compare.py         Đọc/ghi ARFF và đối chiếu NB Python với Weka
  web_service.py, cli.py              Dịch vụ dự đoán 6 mô hình và giao diện dòng lệnh
artifacts/                            6 gói mô hình đã huấn luyện (*-weka7030-v1)
configs/web.yaml                      Cấu hình 6 mô hình cho ứng dụng Streamlit
reports/weka/                         Dữ liệu ARFF, 24 ảnh GUI và kết quả 6 mô hình Weka
reports/bao-cao/                      Nội dung báo cáo (Markdown), hình biểu đồ, script dựng Word
tests/                                Bộ kiểm thử tự động (pytest)
```

## Cài đặt & Chạy kiểm thử

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev,web,report]"
.venv\Scripts\python -m pytest -q
```

## Chạy demo 6 mô hình

```powershell
.venv\Scripts\python -m streamlit run app/streamlit_app.py --server.port 8501
```

Mở http://localhost:8501, nhập tiêu đề và nội dung email tiếng Anh, chọn **Một mô hình** (bất kỳ trong 6 mô hình) hoặc **So sánh mô hình sẵn sàng** để xem bảng đối chiếu cả 6 mô hình cùng giải thích chi tiết từng thuật toán.

## Tái lập toàn bộ kết quả & Báo cáo Word

```powershell
# 1. Thực nghiệm 6 mô hình Python & đóng gói artifacts/
.venv\Scripts\python -m spam_detector.cli report-run --train reports/weka/data/train.arff --test reports/weka/data/test.arff --external data/raw/spamassassin/completeSpamAssassin.csv --output reports/bao-cao/results --artifacts artifacts

# 2. Chạy đối chuẩn 6 mô hình & kiểm định 10x10 CV trên Weka 3.8.7
.venv\Scripts\python -m spam_detector.cli run-weka-benchmark

# 3. Xuất báo cáo Word (.docx)
.venv\Scripts\python reports/bao-cao/build_docx.py
```
