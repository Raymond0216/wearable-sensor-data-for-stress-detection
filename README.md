# wearable-sensor-data-for-stress-detection
Build predictive models from wearable sensor data for stress detection

**SDSC6018 Health Data Analytics — Final Project, Team 18**

**Research question.** How well can multimodal signals from a consumer wrist wearable (Empatica E4)
detect acute stress in *unseen* people (leave-one-subject-out), comparing end-to-end deep learning
with classical feature-engineered baselines and a research-grade chest sensor (RespiBAN)?

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate                     # Windows  (source .venv/bin/activate on Linux/macOS)
pip install torch --index-url https://download.pytorch.org/whl/cu124   # or the CPU wheel
pip install -r requirements.txt
```

Place the WESAD dataset ([Kaggle](https://www.kaggle.com/datasets/orvile/wesad-wearable-stress-affect-detection-dataset))
so that `data/WESAD/S2/S2.pkl` … `data/WESAD/S17/S17.pkl` exist.

## Running

```bash
python main.py all            # preprocess -> eda -> classical -> deep -> evaluate
python main.py preprocess     # ~1 min, caches windows/features in data/processed/
python main.py eda
python main.py classical      # RF / XGBoost / SVM, ~10 min on 12 cores
python main.py deep           # 1D-CNN+BiLSTM / TCN / Transformer, GPU recommended
python main.py evaluate       # tables + figures in results/
```

Useful options: `--tasks binary 3class`, `--modalities wrist chest combined`,
`--models xgb cnn_bilstm`, `--no-ablation`, `--epochs 30`.

## Pipeline

| Stage | What it does | Code |
|---|---|---|
| Preprocessing | Align 700 Hz labels to every signal; keep baseline / stress / amusement (drop 0, 4–7); E4 ACC 1/64 g → g; ignore E4 HR/IBI; BVP band-pass 0.5–4 Hz; EDA low-pass 1 Hz + NeuroKit2 tonic/phasic split; chest ECG cleaning + R-peaks, EMG high-pass, respiration band-pass; 60 s windows, 5 s step, never crossing a condition boundary (6,122 windows) | `src/preprocessing.py` |
| Features | 49 wrist + 56 chest features per window: ACC statistics, HR/HRV (from BVP peaks or ECG R-peaks), SCL/SCR, temperature, EMG, respiration | `src/features.py` |
| EDA | Class balance, session traces, subject variability, effect sizes, PCA, wrist-vs-chest HR agreement, STAI/SAM manipulation check | `src/eda.py` |
| Classical | RF, XGBoost, SVM (class-weighted) with median imputation + scaling fitted on training subjects | `src/classical.py` |
| Deep | 1D-CNN+BiLSTM (attention pooling), dilated TCN, Transformer encoder on raw 32 Hz channels; per-window z-scoring, class-weighted loss, augmentation, early stopping | `src/deep.py` |
| Evaluation | Macro-F1 (primary), balanced accuracy, AUROC, AUPRC, ECE, Brier, reliability diagrams, temperature scaling, selective prediction, paired Wilcoxon + Holm, wrist/chest/early/late fusion, leave-one-signal-out ablation, XGBoost SHAP, error analysis | `src/evaluation.py`, `src/report.py` |

**Validation protocol.** Strict 15-fold leave-one-subject-out CV. In each fold, 2 of the 14 training subjects
are held out for hyper-parameter selection, early stopping and temperature-scaling calibration, so the test
subject never influences training. Tasks: 3-class (baseline / stress / amusement) and binary (stress vs non-stress).

## Outputs

- `results/results_summary.md` — main results table (mean ± SD over the 15 held-out subjects)
- `results/tables/` — per-subject metrics, Wilcoxon-Holm tests, ablations, selective prediction, SHAP importance, EDA tables
- `results/figures/` — EDA and results figures
- `results/predictions/` — out-of-fold probabilities for every model / task / modality
