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

# Per-subject normalisation variant: a modality name ending in this suffix (e.g. "wrist-subjnorm")
# z-scores every feature / raw channel within each subject, using all of that subject's windows
# and no labels. For the held-out subject this assumes an unlabelled calibration period, so these
# results are reported separately from the main LOSO results.
SUBJECT_NORM_SUFFIX = "-subjnorm"
SUBJECT_NORM_DEEP_MODELS = ("cnn_bilstm",)   # deep models that also get the variant (compute cost)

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
}

# Evaluation
ECE_BINS = 15


def ensure_dirs():
    for d in (PROCESSED_DIR, RESULTS_DIR, FIG_DIR, TABLE_DIR, PRED_DIR):
        d.mkdir(parents=True, exist_ok=True)
