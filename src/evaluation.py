"""Metrics, calibration, selective prediction and statistical tests."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from scipy.stats import wilcoxon
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)

from . import config as C


# --------------------------------------------------------------------------- #
# Cross-validation splits
# --------------------------------------------------------------------------- #
def loso_folds(subjects=C.SUBJECTS, n_val=C.N_VAL_SUBJECTS, seed=C.SEED):
    """Leave-one-subject-out folds; n_val training subjects are held out for
    tuning / early stopping / calibration so the test subject is never touched."""
    for test in subjects:
        rest = [s for s in subjects if s != test]
        rng = np.random.RandomState(seed + test)
        val = sorted(rng.choice(rest, n_val, replace=False).tolist())
        train = [s for s in rest if s not in val]
        yield test, train, val


def prediction_path(model, task, modality):
    return C.PRED_DIR / f"{model}__{task}__{modality}.csv"


def save_predictions(records, model, task, modality):
    """records: list of per-fold dicts with subject, t_start, y_true, proba_raw, proba_cal."""
    frames = []
    for r in records:
        df = pd.DataFrame({"subject": r["subject"], "t_start": r["t_start"], "y_true": r["y_true"]})
        for j in range(r["proba_raw"].shape[1]):
            df[f"p_raw_{j}"] = r["proba_raw"][:, j]
            df[f"p_cal_{j}"] = r["proba_cal"][:, j]
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(prediction_path(model, task, modality), index=False)
    return out


def class_weights(y, n_classes):
    counts = np.bincount(y, minlength=n_classes).astype(float)
    return len(y) / (n_classes * np.maximum(counts, 1))


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def fit_temperature(logits, y):
    """Temperature scaling (Guo et al., 2017) fitted by NLL on held-out data."""
    def nll(log_t):
        lp = log_softmax(logits / np.exp(log_t), axis=1)
        return -lp[np.arange(len(y)), y].mean()
    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def apply_temperature(logits, t):
    return softmax(logits / t, axis=1)


def proba_to_logits(proba, eps=1e-7):
    return np.log(np.clip(proba, eps, 1.0))


def expected_calibration_error(y, proba, n_bins=C.ECE_BINS):
    conf = proba.max(1)
    correct = (proba.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return ece


def reliability_bins(y, proba, n_bins=10):
    conf = proba.max(1)
    correct = (proba.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, bins[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append((bins[b] + 0.5 / n_bins, conf[m].mean() if m.any() else np.nan,
                     correct[m].mean() if m.any() else np.nan, m.sum()))
    return pd.DataFrame(rows, columns=["bin_center", "confidence", "accuracy", "count"])


def brier_score(y, proba):
    onehot = np.eye(proba.shape[1])[y]
    return np.mean(np.sum((proba - onehot) ** 2, axis=1))


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(y, proba):
    y = np.asarray(y)
    k = proba.shape[1]
    pred = proba.argmax(1)
    out = {
        "macro_f1": f1_score(y, pred, average="macro", labels=list(range(k)), zero_division=0),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
        "ece": expected_calibration_error(y, proba),
        "brier": brier_score(y, proba),
        "nll": -np.mean(np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1))),
    }
    try:
        if k == 2:
            out["auroc"] = roc_auc_score(y, proba[:, 1])
            out["auprc"] = average_precision_score(y, proba[:, 1])
        else:
            onehot = np.eye(k)[y]
            present = onehot.sum(0) > 0
            out["auroc"] = roc_auc_score(onehot[:, present], proba[:, present], average="macro")
            out["auprc"] = average_precision_score(onehot[:, present], proba[:, present], average="macro")
    except ValueError:
        out["auroc"] = out["auprc"] = np.nan
    return out


def selective_curve(y, proba, coverages=np.linspace(0.3, 1.0, 15)):
    """Macro-F1 / accuracy when only the most confident fraction of windows is kept."""
    k = proba.shape[1]
    order = np.argsort(-proba.max(1))
    rows = []
    for c in coverages:
        n = max(int(round(c * len(y))), 1)
        keep = order[:n]
        pred = proba[keep].argmax(1)
        rows.append({"coverage": c,
                     "macro_f1": f1_score(y[keep], pred, average="macro", labels=list(range(k)),
                                          zero_division=0),
                     "accuracy": accuracy_score(y[keep], pred)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def holm_correction(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def paired_wilcoxon(per_subject, metric="macro_f1", group_col="experiment"):
    """All pairwise two-sided Wilcoxon signed-rank tests across subjects, Holm-corrected."""
    wide = per_subject.pivot(index="subject", columns=group_col, values=metric).dropna()
    rows = []
    for a, b in combinations(wide.columns, 2):
        diff = wide[a] - wide[b]
        if np.allclose(diff, 0):
            stat, p = np.nan, 1.0
        else:
            stat, p = wilcoxon(wide[a], wide[b])
        rows.append({"A": a, "B": b, "mean_A": wide[a].mean(), "mean_B": wide[b].mean(),
                     "mean_diff": diff.mean(), "W": stat, "p": p, "n_subjects": len(wide)})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm_correction(df.p.values)
        df["significant"] = df.p_holm < 0.05
    return df
