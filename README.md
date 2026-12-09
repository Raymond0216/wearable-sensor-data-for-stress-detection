# wearable-sensor-data-for-stress-detection
Build predictive models from wearable sensor data for stress detection

**DSC6018 Health Data Analytics — Final Project, Team 18**

| Member | Responsibilities |
|---|---|
| Ip Ho Man | Data preprocessing, EDA, XGBoost, TCN |
| Leung Yam Ming (Leo) | Random Forest, 1D-CNN+BiLSTM |
| Law Tak Hung (Randolph) | SVM, Conv-Transformer |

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
python main.py deep           # BiLSTM / 1D-CNN+BiLSTM / TCN / Transformer / Conv-Transformer (± SSL), GPU recommended
python main.py evaluate       # tables + figures in results/
python check_overfit.py       # training vs validation vs test macro-F1 per fold (overfitting check)
```

Useful options: `--tasks binary 3class`, `--modalities wrist chest combined`,
`--models xgb cnn_bilstm`, `--norms hybrid trainnorm`, `--seeds 3`, `--no-ablation`, `--only-ablation`,
`--no-subject-norm`, `--epochs 30`, `--results-dir results_trial`.

### Running only part of the experiments

Re-running an experiment **overwrites** its files in `results/predictions/` (the file name is
`{model}__{task}__{modality}.csv`), and deep models do not give bit-identical numbers on a GPU. To add
new experiments without touching finished ones:

```bash
python main.py deep --models conv_transformer                       # only the new model
python main.py deep --models cnn_bilstm --norms hybrid trainnorm    # only these normalisation variants
python main.py deep --models tcn transformer --norms subjnorm       # -subjnorm for the other deep models
python main.py deep --models bilstm                                 # only the BiLSTM (all modalities)
python main.py deep --models conv_transformer_ssl --no-ablation     # Conv-Transformer with SSL pre-training
python main.py deep --models conv_transformer --only-ablation       # only the wrist-no<SIGNAL> ablations
python main.py deep --models conv_transformer cnn_bilstm tcn --modalities wrist \
               --norms default --no-ablation --seeds 3              # 3-seed ensembles ("<model>-ens3")
python main.py evaluate                                             # rebuild all tables and figures
```

- `--models` limits the stage to those models; ablations run only for a selected model.
- `--norms` runs exactly the listed normalisations (`default` is the plain `wrist` / `chest` / `combined` run).
  Without `default` in the list, the default runs and the ablations are not repeated.
- `--only-ablation` runs just the leave-one-wrist-signal-out ablations of the selected models
  (`ABLATION_CLASSICAL_MODELS` / `ABLATION_DEEP_MODELS` in `src/config.py`: XGBoost, 1D-CNN+BiLSTM, Conv-Transformer).
- `--seeds N` trains a seed ensemble for the deep models (see *Seed ensembles*); the result is saved under a
  different name, so the single-seed run is not overwritten.
- `--results-dir DIR` reads and writes predictions, tables and figures in `DIR` instead of `results/`. Use it
  for trials that change a setting without changing the file name (e.g. editing `DL_CONFIG`), and pass the
  same option to `evaluate`.

## Pipeline

| Stage | What it does | Code |
|---|---|---|
| Preprocessing | Align 700 Hz labels to every signal; keep baseline / stress / amusement (drop 0, 4–7); E4 ACC 1/64 g → g; ignore E4 HR/IBI; BVP band-pass 0.5–4 Hz; EDA low-pass 1 Hz + NeuroKit2 tonic/phasic split; chest ECG cleaning + R-peaks, EMG high-pass, respiration band-pass; 60 s windows, 5 s step, never crossing a condition boundary (6,122 windows) | `src/preprocessing.py` |
| Features | 49 wrist + 56 chest features per window: ACC statistics, HR/HRV (from BVP peaks or ECG R-peaks), SCL/SCR, temperature, EMG, respiration | `src/features.py` |
| EDA | Class balance, session traces, subject variability, effect sizes, PCA, wrist-vs-chest HR agreement, STAI/SAM manipulation check | `src/eda.py` |
| Classical | RF, XGBoost, SVM (class-weighted) with median imputation + scaling fitted on training subjects; every model × modality is also run with per-subject feature normalisation (see below) | `src/classical.py` |
| Deep | BiLSTM (no convolution), 1D-CNN+BiLSTM (attention pooling), dilated TCN, Transformer encoder and Conv-Transformer (also with self-supervised pre-training) on raw 32 Hz channels; per-window z-scoring, class-weighted loss, augmentation, early stopping; the 1D-CNN+BiLSTM and Conv-Transformer are also run with per-subject channel normalisation and the wrist-signal ablation; further normalisation variants and seed ensembles on request (see below) | `src/deep.py` |
| Evaluation | Macro-F1 (primary), balanced accuracy, AUROC, AUPRC, ECE, Brier, reliability diagrams, temperature scaling, selective prediction, paired Wilcoxon + Holm, wrist/chest/early/late fusion, leave-one-signal-out ablation, normalisation-variant comparison, validation summary, XGBoost SHAP, error analysis | `src/evaluation.py`, `src/report.py` |

**Validation protocol.** Strict 15-fold leave-one-subject-out CV. In each fold, 2 of the 14 training subjects
are held out for hyper-parameter selection, early stopping and temperature-scaling calibration, so the test
subject never influences training. Tasks: 3-class (baseline / stress / amusement) and binary (stress vs non-stress).

## Normalisation variants

People differ a lot in their resting physiology (e.g. skin-conductance level varies several-fold between
subjects), and the EDA shows that within-subject stress effects are 2–3× larger than pooled effects.
How the inputs are normalised decides how much of this between-person difference the model sees. A variant
is selected by a suffix on the modality name (e.g. `wrist-subjnorm`, `late-fusion-hybrid`).

| Name | What is normalised, with which statistics | Models | Uses the test subject's unlabelled signals |
|---|---|---|---|
| default (classical) | features, statistics of all training subjects (inside the scikit-learn pipeline) | RF, XGBoost, SVM | no |
| default (deep) | every 60 s window on its own (`DL_CONFIG["window_norm"]`): keeps signal shape, removes level | all deep | no |
| `-trainnorm` | raw channels, statistics of the training subjects: keeps level, including between-person offsets | deep | no |
| `-subjnorm` | every feature / raw channel z-scored within each subject (all its windows) | classical + deep | **yes** |
| `-robustnorm` | as `-subjnorm` with median / IQR and clipping to ±5, so artefacts cannot inflate a subject's scale | deep | **yes** |
| `-hybrid` | per-window z-scored signal **plus** constant channels holding each window's mean and log-SD, z-scored within the subject (3× the channels) | deep | **yes** |

For deep models the fair three-way comparison is `-trainnorm` (no handling of between-person differences)
vs `-subjnorm` / `-robustnorm` (level relative to the person) vs default per-window (shape only);
`-hybrid` gives the model both shape and person-relative level.

**How to report it.** The held-out subject's *labels* are never used. The three variants marked **yes** do use
its *unlabelled* signals, which corresponds to a new user who first wears the device for a calibration
period. Report these results **separately** from the main LOSO results, not as a replacement. Because the
statistics include all of the subject's windows, the subject's own mix of conditions slightly affects them,
which is worth noting as a limitation.

**What runs by default.** `python main.py classical` runs every model × modality with the default and
`-subjnorm`. `python main.py deep` runs the default for every model and `-subjnorm` only for the models in
`SUBJECT_NORM_DEEP_MODELS` (1D-CNN+BiLSTM and Conv-Transformer), to limit GPU time. `--no-subject-norm` skips `-subjnorm`;
`--norms` chooses the list explicitly (see *Running only part of the experiments*).

## Conv-Transformer

`conv_transformer` is a second Transformer that is easier to train on 15 subjects. The original
`transformer` (patch embedding, CLS token, learned positions, 3 layers, shared training settings) is kept
unchanged, so both appear in the results and can be compared.

| | `transformer` | `conv_transformer` |
|---|---|---|
| Tokens | conv + 0.5 s patches → 120 tokens | the 3-block conv stem of the 1D-CNN+BiLSTM → 60 one-second tokens |
| Positions / pooling | learned positions, CLS token | fixed sinusoidal positions, mean pooling |
| Encoder | 3 pre-norm layers | 2 pre-norm layers |
| Training | lr 1e-3, cosine decay, ≤ 60 epochs, patience 10 | lr 3e-4, 5 warm-up epochs then cosine decay, ≤ 100 epochs, patience 15, no weight decay on normalisation weights and biases |

The training settings are in `DL_CONFIG["model_overrides"]` (`src/config.py`); models without an entry there
train exactly as before, so existing 1D-CNN+BiLSTM / TCN / Transformer results stay valid.

Like the 1D-CNN+BiLSTM, the Conv-Transformer gets the leave-one-wrist-signal-out ablation and the `-subjnorm`
variant in a default `python main.py deep` run.

## BiLSTM (no convolution)

`bilstm` is the 1D-CNN+BiLSTM without its conv stem. The learned convolutions are replaced by a fixed
summary: the mean and SD of every channel in each 0.25 s segment (1920 samples → 240 steps at 4 Hz),
followed by a 2-layer BiLSTM and the same attention pooling. It uses the same training settings as the
1D-CNN+BiLSTM, so the difference between the two shows what the learned conv stem contributes. It gets
no `-subjnorm` variant and no wrist-signal ablation by default.

## Self-supervised pre-training (`conv_transformer_ssl`)

`conv_transformer_ssl` is the Conv-Transformer with one extra step before the usual supervised training.
In every LOSO fold the stem and encoder are first trained for 30 epochs to reconstruct hidden parts of the
windows: random 4-second blocks covering about 40 % of each window are set to zero in all channels, and a
temporary linear decoder predicts the hidden samples (mean squared error on the hidden part only). The
classifier head and all supervised settings are the same as for `conv_transformer`, so the difference
between the two models is the effect of the pre-training.

- Pre-training uses only the windows of the fold's 12 training subjects, without their labels. The 2
  validation subjects choose the best pre-training epoch; the test subject is never used.
- It sees the same windows as the supervised training (the unlabelled parts of the recordings are not
  included), so it adds a training objective, not new data.
- Each fold prints `pretrain-MSE`, the validation reconstruction error after pre-training (also stored in
  `*__folds.json` together with the error before, `pretrain_val_mse_start`). A constant-zero guess scores
  about 1 on z-scored windows, so a value clearly below 1 means the pre-training learned something.
- The settings are in `DL_CONFIG["model_overrides"]["conv_transformer_ssl"]["pretrain"]`. `--epochs N`
  also caps the pre-training at N epochs. It gets no `-subjnorm` variant and no wrist-signal ablation by
  default; `--norms` and `--seeds` work as for the other models.

## Seed ensembles

Deep models are trained once per fold by default (seed = `SEED` + test subject). With `--seeds N` (N > 1)
every fold trains N copies with different seeds and averages their predicted probabilities; temperature
scaling is then fitted on the averaged validation probabilities. The run is saved as `<model>-ens<N>`
(e.g. `conv_transformer-ens3`, shown as "Conv-Transformer ×3"), next to the single-seed run. The
`*__folds.json` file of an ensemble also stores each member's test macro-F1 (`test_macro_f1_per_seed`),
which shows how much a single run varies with the seed.

An ensemble is a different (usually slightly better and more stable) method than a single model, so compare
ensembles with ensembles: run `--seeds N` for every deep model that is compared.

## Choosing between variants

With 15 subjects, picking the variant with the best LOSO *test* score amounts to tuning on the test set.
`results/tables/validation_summary.csv` lists, for every run, the macro-F1 on the two validation subjects of
each fold (and, for deep models, the epoch at which training stopped). Choose variants with that table,
report every variant that was tried, and keep the test scores for the final comparison.

## Outputs

- `results/results_summary.md` — main results table (mean ± SD over the 15 held-out subjects)
- `results/tables/` — per-subject metrics, Wilcoxon-Holm tests, ablations, selective prediction, SHAP importance, EDA tables
  - `normalisation_comparison.csv` — Δ macro-F1 of every normalisation variant vs the default, and how many subjects improved
    (replaces `subject_norm_comparison.csv`)
  - `validation_summary.csv` — validation-subject macro-F1 and stopping epoch of every run
  - `wilcoxon_holm_tests.csv` — includes one family per variant, e.g. `subjnorm-vs-default@each-model`
- `results/figures/` — EDA and results figures, including `results_normalisation.png` (replaces `results_subject_norm.png`)
- `results/predictions/` — out-of-fold probabilities for every model / task / modality
  (file name `{model}__{task}__{modality}.csv`; seed ensembles use `{model}-ens{N}`)
- `results_overfit/` — output of `check_overfit.py`: `overfit_summary.md`, per-fold and summary tables in
  `tables/overfit_folds.csv` and `tables/overfit_summary.csv`, and the figure `figures/overfit_train_vs_test.png`.
  Options: `--models`, `--tasks`, `--modalities`, `--epochs`, `--n-jobs`, `--results-dir` (default `results_overfit`)

## Data licence

WESAD may be used for scientific, non-commercial purposes only, with credit to the authors.
**Do not commit the dataset or the processed arrays to this repository** (keep `data/` in `.gitignore`).

Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018). Introducing WESAD, a multimodal
dataset for wearable stress and affect detection. *Proceedings of the 20th ACM International Conference on
Multimodal Interaction (ICMI '18)*, 400–408. https://doi.org/10.1145/3242969.3242985

## Main results (wrist only, mean over 15 held-out subjects)

| Model | Binary Macro-F1 | Binary AUROC | Binary AUPRC | 3-class Macro-F1 | 3-class AUROC | 3-class AUPRC | 3-class ECE (calibrated) |
|---|---|---|---|---|---|---|---|
| Random Forest | 0.864 | **0.992** | **0.979** | 0.570 | 0.887 | 0.777 | 0.152 |
| XGBoost | 0.906 | 0.989 | 0.975 | 0.655 | 0.878 | 0.782 | 0.128 |
| SVM | 0.869 | 0.960 | 0.908 | 0.624 | 0.832 | 0.730 | 0.175 |
| 1D-CNN+BiLSTM | 0.910 | 0.980 | 0.967 | 0.701 | 0.890 | 0.766 | 0.084 |
| TCN | 0.913 | 0.981 | 0.961 | 0.700 | **0.908** | **0.791** | **0.077** |
| Conv-Transformer (main model) | **0.920** | 0.982 | 0.965 | **0.734** | 0.898 | 0.785 | 0.084 |

Best value per column in bold (lowest for ECE). No pairwise difference among these six models is significant after Holm correction (paired Wilcoxon,
n = 15 subjects). Full tables, the chest and fusion results, and all figures are in `results/`.
