# Overfitting check

Macro-F1 averaged over the 15 LOSO folds. Train = the 12 training subjects the model was fitted on; validation = the 2 tuning subjects; test = the held-out subject.

| Task | Modality | Model | Train | Validation | Test (± SD) | Train − test | Best epoch |
|---|---|---|---|---|---|---|---|
| 3class | wrist | Random Forest | 1.000 | 0.668 | 0.570 ± 0.148 | +0.430 | – |
| 3class | wrist | XGBoost | 1.000 | 0.703 | 0.655 ± 0.152 | +0.345 | – |
| 3class | wrist | SVM | 0.993 | 0.668 | 0.624 ± 0.180 | +0.369 | – |
| 3class | wrist | 1D-CNN+BiLSTM | 0.873 | 0.728 | 0.695 ± 0.096 | +0.178 | 1 |
| 3class | wrist | TCN | 0.892 | 0.698 | 0.689 ± 0.115 | +0.203 | 1 |
| 3class | wrist | Conv-Transformer | 0.837 | 0.712 | 0.688 ± 0.101 | +0.149 | 2 |
| 3class | chest | Random Forest | 1.000 | 0.661 | 0.586 ± 0.138 | +0.414 | – |
| 3class | chest | XGBoost | 1.000 | 0.690 | 0.670 ± 0.097 | +0.330 | – |
| 3class | chest | SVM | 0.975 | 0.627 | 0.610 ± 0.163 | +0.365 | – |
| 3class | chest | 1D-CNN+BiLSTM | 0.936 | 0.659 | 0.548 ± 0.182 | +0.388 | 1 |
| 3class | chest | TCN | 0.950 | 0.738 | 0.630 ± 0.192 | +0.320 | 3 |
| 3class | chest | Conv-Transformer | 0.802 | 0.645 | 0.559 ± 0.170 | +0.243 | 1 |
| binary | wrist | Random Forest | 0.999 | 0.888 | 0.864 ± 0.116 | +0.135 | – |
| binary | wrist | XGBoost | 1.000 | 0.915 | 0.906 ± 0.091 | +0.094 | – |
| binary | wrist | SVM | 0.996 | 0.896 | 0.869 ± 0.140 | +0.126 | – |
| binary | wrist | 1D-CNN+BiLSTM | 0.990 | 0.948 | 0.907 ± 0.081 | +0.082 | 4 |
| binary | wrist | TCN | 0.990 | 0.954 | 0.900 ± 0.082 | +0.090 | 6 |
| binary | wrist | Conv-Transformer | 0.972 | 0.933 | 0.894 ± 0.098 | +0.078 | 4 |
| binary | chest | Random Forest | 1.000 | 0.908 | 0.893 ± 0.137 | +0.107 | – |
| binary | chest | XGBoost | 1.000 | 0.895 | 0.883 ± 0.139 | +0.117 | – |
| binary | chest | SVM | 0.989 | 0.866 | 0.851 ± 0.205 | +0.138 | – |
| binary | chest | 1D-CNN+BiLSTM | 0.985 | 0.892 | 0.800 ± 0.213 | +0.185 | 4 |
| binary | chest | TCN | 0.990 | 0.949 | 0.855 ± 0.189 | +0.135 | 9 |
| binary | chest | Conv-Transformer | 0.944 | 0.873 | 0.758 ± 0.239 | +0.187 | 1 |
