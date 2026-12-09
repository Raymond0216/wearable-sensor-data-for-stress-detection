"""Global configuration for the WESAD stress-detection project (SDSC6018, Team 18)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "WESAD"
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
PRED_DIR = RESULTS_DIR / "predictions"

SUBJECTS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]

SEED = 42

# Native sampling rates
FS_LABEL = 700
FS_CHEST = 700
FS_WRIST = {"ACC": 32, "BVP": 64, "EDA": 4, "TEMP": 4}

# Protocol labels kept (1 = baseline, 2 = stress, 3 = amusement); 0, 4, 5-7 discarded
KEEP_LABELS = (1, 2, 3)
CLASS_NAMES = {
    "3class": ["Baseline", "Stress", "Amusement"],
    "binary": ["Non-stress", "Stress"],
}
TASKS = ("3class", "binary")

# Windowing
WINDOW_SEC = 60
STEP_SEC = 5

# Common rate for deep-learning inputs
FS_DL = 32
WIN_DL = WINDOW_SEC * FS_DL

# Raw-signal channels fed to the deep models, grouped by sensor for ablations
WRIST_CHANNELS = ["ACC_x", "ACC_y", "ACC_z", "BVP", "EDA_tonic", "EDA_phasic", "TEMP"]
CHEST_CHANNELS = ["c_ACC_x", "c_ACC_y", "c_ACC_z", "c_ECG", "c_EDA", "c_EMG_env", "c_Resp", "c_Temp"]
WRIST_SIGNAL_GROUPS = {
    "ACC": ["ACC_x", "ACC_y", "ACC_z"],
    "BVP": ["BVP"],
    "EDA": ["EDA_tonic", "EDA_phasic"],
    "TEMP": ["TEMP"],
}

# Validation: subjects held out from each LOSO training fold for tuning / early stopping / calibration
N_VAL_SUBJECTS = 2

# Normalisation variants: a modality name ending in "-<variant>" (e.g. "wrist-subjnorm") selects it.
#   subjnorm    z-score every feature / raw channel within each subject (all its windows, no labels)
#   robustnorm  deep only: as subjnorm but median / IQR and clipping, robust to motion artefacts
#   hybrid      deep only: per-window z-scored shape + per-subject z-scored window level as extra channels
#   trainnorm   deep only: channel z-score with training-subject statistics (no test-subject data)
# subjnorm, robustnorm and hybrid use the held-out subject's *unlabelled* signals, i.e. they assume a
# calibration period on a new user, so they are reported separately from the main LOSO results.
NORM_VARIANTS = ("subjnorm", "robustnorm", "hybrid", "trainnorm")
CALIBRATION_VARIANTS = ("subjnorm", "robustnorm", "hybrid")
CLASSICAL_NORM_VARIANTS = ("subjnorm",)
SUBJECT_NORM_SUFFIX = "-subjnorm"
# Deep models that get "-subjnorm" in a default run (the others only on request, to limit compute)
SUBJECT_NORM_DEEP_MODELS = ("cnn_bilstm", "conv_transformer")

# Models that get the leave-one-wrist-signal-out ablation
ABLATION_CLASSICAL_MODELS = ("xgb",)
ABLATION_DEEP_MODELS = ("cnn_bilstm", "conv_transformer")

# Seed ensembles: with --seeds N (N > 1) every LOSO fold trains N copies of a deep model with
# different seeds and averages their probabilities. The run is saved under "<model>-ens<N>"
# (e.g. "conv_transformer-ens3"), so single-seed results are kept and both appear in the tables.
ENSEMBLE_TAG = "-ens"

# Deep-learning hyper-parameters
DL_CONFIG = {
    "batch_size": 64,
    "lr": 1e-3,
    "weight_decay": 1e-2,
    "max_epochs": 60,
    "patience": 10,
    "dropout": 0.3,
    "augment": True,
    # Per-window z-scoring removes subject-specific signal offsets; with False, channel
    # statistics from the training subjects are used instead.
    "window_norm": True,
    "early_stop": "loss",   # "loss" or "f1" on the validation subjects
    # Per-model overrides of the settings above. Models not listed here train exactly as before.
    #   warmup_epochs       linear learning-rate warm-up before the cosine decay
    #   no_decay_norm_bias  no weight decay on normalisation weights and biases
    #   pretrain            self-supervised masked-reconstruction pre-training before the supervised
    #                       training (training subjects of the fold only, no labels): number of
    #                       epochs, learning rate, share of the window that is masked, and the
    #                       length of a masked block in one-second tokens
    "model_overrides": {
        "conv_transformer": {"lr": 3e-4, "warmup_epochs": 5, "max_epochs": 100, "patience": 15,
                             "no_decay_norm_bias": True},
        # the same model and supervised settings, started from pre-trained weights
        "conv_transformer_ssl": {"lr": 3e-4, "warmup_epochs": 5, "max_epochs": 100, "patience": 15,
                                 "no_decay_norm_bias": True,
                                 "pretrain": {"epochs": 30, "lr": 1e-3, "mask_ratio": 0.4, "span": 4}},
    },
}

# Evaluation
ECE_BINS = 15


def set_results_dir(path):
    """Write predictions / tables / figures somewhere else (e.g. to try a setting without
    overwriting results/). Relative paths are taken from the project root."""
    global RESULTS_DIR, FIG_DIR, TABLE_DIR, PRED_DIR
    path = Path(path)
    RESULTS_DIR = path if path.is_absolute() else ROOT / path
    FIG_DIR, TABLE_DIR, PRED_DIR = RESULTS_DIR / "figures", RESULTS_DIR / "tables", RESULTS_DIR / "predictions"


def ensure_dirs():
    for d in (PROCESSED_DIR, RESULTS_DIR, FIG_DIR, TABLE_DIR, PRED_DIR):
        d.mkdir(parents=True, exist_ok=True)
