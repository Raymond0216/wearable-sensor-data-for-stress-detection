# Overfitting check

Macro-F1 averaged over the 15 LOSO folds. Train = the 12 training subjects the model was fitted on; validation = the 2 tuning subjects; test = the held-out subject.

| Task | Modality | Model | Train | Validation | Test (± SD) | Train − test | Best epoch |
|---|---|---|---|---|---|---|---|
| 3class | wrist | 1D-CNN+BiLSTM | 0.911 | 0.731 | 0.701 ± 0.080 | +0.210 | 2 |
| 3class | wrist | TCN | 0.895 | 0.703 | 0.682 ± 0.069 | +0.214 | 2 |
| 3class | wrist | Conv-Transformer | 0.878 | 0.740 | 0.732 ± 0.077 | +0.147 | 3 |
| 3class | chest | 1D-CNN+BiLSTM | 0.823 | 0.626 | 0.556 ± 0.198 | +0.267 | 0 |
| 3class | chest | TCN | 0.942 | 0.722 | 0.668 ± 0.194 | +0.274 | 1 |
| 3class | chest | Conv-Transformer | 0.775 | 0.637 | 0.553 ± 0.186 | +0.222 | 1 |
| binary | wrist | 1D-CNN+BiLSTM | 0.984 | 0.955 | 0.901 ± 0.089 | +0.084 | 8 |
| binary | wrist | TCN | 0.988 | 0.951 | 0.909 ± 0.102 | +0.079 | 6 |
| binary | wrist | Conv-Transformer | 0.981 | 0.942 | 0.919 ± 0.054 | +0.061 | 5 |
| binary | chest | 1D-CNN+BiLSTM | 0.984 | 0.895 | 0.835 ± 0.182 | +0.149 | 6 |
| binary | chest | TCN | 0.982 | 0.943 | 0.886 ± 0.146 | +0.096 | 8 |
| binary | chest | Conv-Transformer | 0.934 | 0.872 | 0.733 ± 0.231 | +0.201 | 2 |
