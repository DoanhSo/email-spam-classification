# Số liệu ghi từ Weka (đối chiếu với ảnh và kết quả 6 mô hình)

| Mục | Giá trị | Nguồn |
|---|---|---|
| Số bản ghi dữ liệu thô | 5171 (ham 3672, spam 1499) | hinh-01, hinh-03 |
| Thuộc tính bị loại | row_index, label_num | hinh-03, hinh-04 |
| Số bản ghi sau RemoveDuplicates | 4993 (loại 178 bản ghi trùng) | hinh-05 |
| Ham / spam sau khử trùng | 3531 / 1462 (loại 141 ham, 37 spam) | hinh-06 |
| Missing của text | 0 (0%), 4993 giá trị phân biệt | hinh-05 |
| Kiểm tra bằng Python trên enron_dedup.arff | 4993 = 3531 + 1462, khớp | read_text_arff |
| StringToWordVector (-P W_ -W 2000 -C -L -M 2, Rainbow) | 3321 thuộc tính = 3320 từ + class; class chuyển lên vị trí 1 | hinh-07, hinh-08 |
| AttributeSelection (InfoGain + Ranker -N 500) | 501 thuộc tính = 500 từ + class | hinh-09, hinh-10 |
| 2 từ Information Gain cao nhất | W_enron, W_2000 (tiếp theo: W_cc, W_hpl, W_daren, W_http, W_gas) | hinh-10, hinh-11 |
| W_enron | min 0, max 146, mean 1.29, std 4.503 | hinh-11 |
| Randomize | -S 42 | hinh-12 |
| Train (RemovePercentage -P 30) | 3495 (ham 2462, spam 1033) | hinh-13, train.arff |
| Test (RemovePercentage -P 30 -V) | 1498 (ham 1069, spam 429) | hinh-14, test.arff |
| Kiểm tra Python | train ∩ test = 0 email; train ∪ test = enron_dedup (4993) | read_text_arff |

## Kết quả 6 mô hình trên Weka 3.8.7 (cùng FilteredClassifier: StringToWordVector → AttributeSelection InfoGain 500)

### 1. Naive Bayes Multinomial (`bayes.NaiveBayesMultinomial`)
| Cách kiểm thử | Đúng | Accuracy | Kappa | MAE | RMSE | Spam P/R/F | ROC Area | Ma trận [TN FP; FN TP] | Nguồn |
|---|---|---|---|---|---|---|---|---|---|
| Use training set (3495) | 3310 | 94.7067% | 0.8745 | 0.0537 | 0.2087 | 0.893 / 0.933 / 0.912 | 0.979 | [2346 116; 69 964] | nb_training.txt, hinh-16 |
| 10-fold CV (3495) | 3294 | 94.2489% | 0.8636 | 0.0578 | 0.2176 | 0.886 / 0.924 / 0.905 | 0.977 | [2339 123; 78 955] | nb_cv.txt, hinh-17 |
| Supplied test set (1498) | 1394 | 93.0574% | 0.8320 | 0.0674 | 0.2326 | 0.865 / 0.897 / 0.881 | 0.974 | [1009 60; 44 385] | nb_test.txt, hinh-18 |

### 2. J48 (`trees.J48 -C 0.25 -M 2`) – cây 65 lá, 129 nút
| Cách kiểm thử | Đúng | Accuracy | Kappa | MAE | RMSE | Spam P/R/F | ROC Area | Ma trận [TN FP; FN TP] | Nguồn |
|---|---|---|---|---|---|---|---|---|---|
| Use training set (3495) | 3339 | 95.5365% | 0.8948 | 0.0654 | 0.1808 | 0.898 / 0.957 / 0.927 | 0.991 | [2350 112; 44 989] | j48_training.txt, hinh-19 |
| 10-fold CV (3495) | 3252 | 93.0472% | 0.8354 | 0.0838 | 0.2331 | 0.864 / 0.907 / 0.885 | 0.970 | [2315 147; 96 937] | j48_cv.txt, hinh-20 |
| Supplied test set (1498) | 1376 | 91.8558% | 0.8085 | 0.0971 | 0.2428 | 0.815 / 0.925 / 0.867 | 0.968 | [979 90; 32 397] | j48_test.txt, hinh-21 |

### 3. Logistic Regression (`functions.Logistic -R 1.0 -M 100`)
| Cách kiểm thử | Đúng | Accuracy | Kappa | MAE | RMSE | Spam P/R/F | ROC Area | Ma trận [TN FP; FN TP] | Nguồn |
|---|---|---|---|---|---|---|---|---|---|
| Use training set (3495) | 3447 | 98.6266% | 0.9674 | 0.0379 | 0.1149 | 0.959 / 0.996 / 0.977 | 0.999 | [2418 44; 4 1029] | logistic_training.txt |
| 10-fold CV (3495) | 3351 | 95.8798% | 0.9022 | 0.0629 | 0.1777 | 0.914 / 0.950 / 0.932 | 0.989 | [2370 92; 52 981] | logistic_cv.txt |
| Supplied test set (1498) | 1442 | 96.2617% | 0.9100 | 0.0651 | 0.1776 | 0.912 / 0.963 / 0.937 | 0.992 | [1029 40; 16 413] | logistic_test.txt |

### 4. SMO – Linear SVM (`functions.SMO -C 1.0`, PolyKernel `E=1.0`)
| Cách kiểm thử | Đúng | Accuracy | Kappa | MAE | RMSE | Spam P/R/F | ROC Area | Ma trận [TN FP; FN TP] | Nguồn |
|---|---|---|---|---|---|---|---|---|---|
| Use training set (3495) | 3311 | 94.7353% | 0.8682 | 0.0526 | 0.2294 | 0.979 / 0.840 / 0.904 | 0.916 | [2443 19; 165 868] | smo_training.txt |
| 10-fold CV (3495) | 3245 | 92.8469% | 0.8195 | 0.0715 | 0.2675 | 0.955 / 0.796 / 0.868 | 0.890 | [2423 39; 211 822] | smo_cv.txt |
| Supplied test set (1498) | 1391 | 92.8571% | 0.8156 | 0.0714 | 0.2673 | 0.955 / 0.788 / 0.863 | 0.886 | [1053 16; 91 338] | smo_test.txt |

### 5. Random Forest (`trees.RandomForest -I 100 -K 0 -S 1`)
| Cách kiểm thử | Đúng | Accuracy | Kappa | MAE | RMSE | Spam P/R/F | ROC Area | Ma trận [TN FP; FN TP] | Nguồn |
|---|---|---|---|---|---|---|---|---|---|
| Use training set (3495) | 3485 | 99.7139% | 0.9931 | 0.0327 | 0.0751 | 0.993 / 0.997 / 0.995 | 1.000 | [2455 7; 3 1030] | rf_training.txt |
| 10-fold CV (3495) | 3393 | 97.0815% | 0.9304 | 0.0857 | 0.1692 | 0.940 / 0.962 / 0.951 | 0.994 | [2399 63; 39 994] | rf_cv.txt |
| Supplied test set (1498) | 1459 | 97.3965% | 0.9364 | 0.0857 | 0.1699 | 0.951 / 0.958 / 0.955 | 0.992 | [1048 21; 18 411] | rf_test.txt |

### 6. IBk – k-NN (`lazy.IBk -K 5 -I`, khoảng cách Euclid)
| Cách kiểm thử | Đúng | Accuracy | Kappa | MAE | RMSE | Spam P/R/F | ROC Area | Ma trận [TN FP; FN TP] | Nguồn |
|---|---|---|---|---|---|---|---|---|---|
| Use training set (3495) | 3438 | 98.3691% | 0.9613 | 0.0323 | 0.1097 | 0.952 / 0.995 / 0.973 | 0.999 | [2410 52; 5 1028] | ibk_training.txt |
| 10-fold CV (3495) | 3199 | 91.5308% | 0.8027 | 0.1129 | 0.2476 | 0.822 / 0.910 / 0.864 | 0.971 | [2259 203; 93 940] | ibk_cv.txt |
| Supplied test set (1498) | 1370 | 91.4553% | 0.7966 | 0.1149 | 0.2498 | 0.821 / 0.897 / 0.857 | 0.966 | [985 84; 44 385] | ibk_test.txt |

## Kiểm định giả thuyết 6 mô hình (Weka Experimenter, train.arff, 10 lần × 10-fold CV = 100 fold, PairedCorrectedTTester, α = 0.05 hai phía, base = Naive Bayes, lớp spam `-C 2`)

| Độ đo | NB (base) | J48 | Logistic | SMO | RandomForest | IBk (k=5) |
|---|---|---|---|---|---|---|
| F_measure | 0.905 ± 0.017 | 0.888 ± 0.024 (p=0.072) | 0.932 ± 0.017 **v** (p=0.00029) | 0.867 ± 0.028 **\*** (p=0.00018) | **0.952 ± 0.014 v** (p=2.97e-9) | 0.868 ± 0.021 **\*** (p=2.08e-5) |
| Percent_correct | 94.27 ± 1.09 | 93.16 ± 1.49 (p=0.058) | 95.90 ± 1.04 **v** (p=0.00031) | 92.80 ± 1.39 **\*** (p=0.00569) | **97.13 ± 0.82 v** (p=1.78e-9) | 91.79 ± 1.37 **\*** (p=7.94e-6) |
| IR_precision | 0.887 ± 0.026 | 0.863 ± 0.030 **\*** (p=0.037) | 0.917 ± 0.029 **v** (p=0.00491) | **0.953 ± 0.025 v** (p=5.55e-9) | 0.943 ± 0.019 **v** (p=3.25e-9) | 0.830 ± 0.031 **\*** (p=3.00e-6) |
| IR_recall | 0.925 ± 0.021 | 0.914 ± 0.032 (p=0.426) | 0.949 ± 0.020 **v** (p=0.0169) | 0.796 ± 0.045 **\*** (p=8.49e-15) | **0.961 ± 0.018 v** (p=0.00042) | 0.911 ± 0.028 (p=0.227) |
| Area_under_ROC | 0.976 ± 0.007 | 0.968 ± 0.012 (p=0.079) | 0.990 ± 0.005 **v** (p=6.19e-7) | 0.890 ± 0.022 **\*** (p=4.91e-19) | **0.994 ± 0.003 v** (p=1.48e-10) | 0.970 ± 0.009 (p=0.119) |

Ký hiệu Weka: `v` = tốt hơn Naive Bayes có ý nghĩa thống kê (p < 0.05); `*` = kém hơn Naive Bayes có ý nghĩa thống kê (p < 0.05). Nguồn tổng hợp: `reports/weka/results/experiment_6models.arff` và `reports/bao-cao/results/weka_6models.json`.
