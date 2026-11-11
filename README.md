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
pip install -r requirements.txt            # installs PyTorch with CUDA 12.8 (see requirements.txt for CPU-only)
```

Place the WESAD dataset ([Kaggle](https://www.kaggle.com/datasets/orvile/wesad-wearable-stress-affect-detection-dataset))
so that `data/WESAD/S2/S2.pkl` … `data/WESAD/S17/S17.pkl` exist.

## Running

```bash
python main.py all            # preprocess -> eda -> classical -> deep -> evaluate
python main.py preprocess     # ~1 min, caches windows/features in data/processed/
python main.py eda
python main.py classical      # RF / XGBoost / SVM, ~20 min on 12 cores (incl. per-subject normalisation runs)
python main.py deep           # 1D-CNN+BiLSTM / TCN / Transformer, GPU recommended
python main.py evaluate       # tables + figures in results/
```

Useful options: `--tasks binary 3class`, `--modalities wrist chest combined`,
`--models xgb cnn_bilstm`, `--no-ablation`, `--no-subject-norm`, `--epochs 30`.

## Pipeline

| Stage | What it does | Code |
|---|---|---|
| Preprocessing | Align 700 Hz labels to every signal; keep baseline / stress / amusement (drop 0, 4–7); E4 ACC 1/64 g → g; ignore E4 HR/IBI; BVP band-pass 0.5–4 Hz; EDA low-pass 1 Hz + NeuroKit2 tonic/phasic split; chest ECG cleaning + R-peaks, EMG high-pass, respiration band-pass; 60 s windows, 5 s step, never crossing a condition boundary (6,122 windows) | `src/preprocessing.py` |
| Features | 49 wrist + 56 chest features per window: ACC statistics, HR/HRV (from BVP peaks or ECG R-peaks), SCL/SCR, temperature, EMG, respiration | `src/features.py` |
| EDA | Class balance, session traces, subject variability, effect sizes, PCA, wrist-vs-chest HR agreement, STAI/SAM manipulation check | `src/eda.py` |
| Classical | RF, XGBoost, SVM (class-weighted) with median imputation + scaling fitted on training subjects; every model × modality is also run with per-subject feature normalisation (see below) | `src/classical.py` |
| Deep | 1D-CNN+BiLSTM (attention pooling), dilated TCN, Transformer encoder on raw 32 Hz channels; per-window z-scoring, class-weighted loss, augmentation, early stopping; the 1D-CNN+BiLSTM is also run with per-subject channel normalisation | `src/deep.py` |
| Evaluation | Macro-F1 (primary), balanced accuracy, AUROC, AUPRC, ECE, Brier, reliability diagrams, temperature scaling, selective prediction, paired Wilcoxon + Holm, wrist/chest/early/late fusion, leave-one-signal-out ablation, per-subject normalisation comparison, XGBoost SHAP, error analysis | `src/evaluation.py`, `src/report.py` |

**Validation protocol.** Strict 15-fold leave-one-subject-out CV. In each fold, 2 of the 14 training subjects
are held out for hyper-parameter selection, early stopping and temperature-scaling calibration, so the test
subject never influences training. Tasks: 3-class (baseline / stress / amusement) and binary (stress vs non-stress).

## Per-subject normalisation

People differ a lot in their resting physiology (e.g. skin-conductance level varies several-fold between
subjects), and the EDA shows that within-subject stress effects are 2–3× larger than pooled effects. The
per-subject variant removes these offsets by z-scoring each feature (classical) or raw channel (deep)
**within each subject**, using all of that subject's windows. Modalities with this variant end in
`-subjnorm` (e.g. `wrist-subjnorm`, `late-fusion-subjnorm`).

| Normalisation | Statistics from | Used by |
|---|---|---|
| Training-set (default, classical) | all training subjects, inside the scikit-learn pipeline | `wrist`, `chest`, `combined` |
| Per-window (default, deep) | each 60 s window on its own (`DL_CONFIG["window_norm"]`) | `wrist`, `chest`, `combined` |
| **Per-subject** | each subject's own windows, **no labels** | `*-subjnorm` |

**How to report it.** The held-out subject's *labels* are never used, but its *unlabelled* signals are, so
this corresponds to a new user who first wears the device for a short calibration period. Report these
results **separately** from the main LOSO results, not as a replacement. Because the statistics include all
of the subject's windows, the subject's own mix of conditions slightly affects its mean, which is worth
noting as a limitation.

- Classical: every model × modality is also run with `-subjnorm` (the pipeline's imputer and scaler are still fitted on training subjects).
- Deep: only the models in `SUBJECT_NORM_DEEP_MODELS` (default: 1D-CNN+BiLSTM), to limit GPU time. The per-subject
  z-score replaces the per-window / training-set normalisation for these runs.
- `--no-subject-norm` skips all of these runs.

## Outputs

- `results/results_summary.md` — main results table (mean ± SD over the 15 held-out subjects)
- `results/tables/` — per-subject metrics, Wilcoxon-Holm tests, ablations, selective prediction, SHAP importance, EDA tables
  - `subject_norm_comparison.csv` — Δ macro-F1 of per-subject normalisation vs default, and how many subjects improved
  - `wilcoxon_holm_tests.csv` — includes the family `subjnorm-vs-default@each-model`
- `results/figures/` — EDA and results figures, including `results_subject_norm.png`
- `results/predictions/` — out-of-fold probabilities for every model / task / modality
