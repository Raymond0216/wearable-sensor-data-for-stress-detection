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
python main.py deep           # 1D-CNN+BiLSTM / TCN / Transformer / Conv-Transformer, GPU recommended
python main.py evaluate       # tables + figures in results/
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
| Deep | 1D-CNN+BiLSTM (attention pooling), dilated TCN, Transformer encoder and Conv-Transformer on raw 32 Hz channels; per-window z-scoring, class-weighted loss, augmentation, early stopping; the 1D-CNN+BiLSTM and Conv-Transformer are also run with per-subject channel normalisation and the wrist-signal ablation; further normalisation variants and seed ensembles on request (see below) | `src/deep.py` |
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
