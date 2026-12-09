"""Overfitting check: training vs validation vs test macro-F1 in every LOSO fold.

Re-runs the selected models with the same folds, seeds and settings as the main pipeline and
records, per fold, the macro-F1 on
  * the 12 training subjects (what the model was fitted on),
  * the 2 validation subjects (used for tuning / early stopping),
  * the held-out test subject (the score reported in the paper).
A large train - test gap means the model fits patterns that do not carry over to new people.

Nothing in src/ is changed: classical models repeat the fold logic of classical.run_fold, and
for deep models deep.train_model is wrapped so the trained network is also scored on its own
training windows. Results go to a separate folder (default results_overfit/), so results/ is
never touched.

Usage (from the repository root):
  python check_overfit.py                                   # default models, wrist + chest, both tasks
  python check_overfit.py --models xgb conv_transformer --modalities wrist --tasks 3class
  python check_overfit.py --epochs 3                        # quick trial run
"""
import argparse
import copy
import json
from itertools import product

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score

from src import config as C, evaluation as E, preprocessing as P

CLASSICAL = ("rf", "xgb", "svm")
NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "svm": "SVM", "cnn_bilstm": "1D-CNN+BiLSTM",
         "tcn": "TCN", "transformer": "Transformer", "conv_transformer": "Conv-Transformer",
         "bilstm": "BiLSTM", "conv_transformer_ssl": "Conv-Transformer (SSL)"}


def macro_f1(y, pred):
    return float(f1_score(y, pred, average="macro"))


def set_results_dir(path):
    """Point every output folder at `path` (works with or without C.set_results_dir)."""
    if hasattr(C, "set_results_dir"):
        C.set_results_dir(path)
    else:
        from pathlib import Path
        root = Path(path)
        if not root.is_absolute():
            root = C.ROOT / root
        C.RESULTS_DIR, C.FIG_DIR = root, root / "figures"
        C.TABLE_DIR, C.PRED_DIR = root / "tables", root / "predictions"
    for d in (C.RESULTS_DIR, C.FIG_DIR, C.TABLE_DIR, C.PRED_DIR):
        d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- classical models
def classical_fold(name, X, y, subj, test, train, val, n_classes):
    """Same hyper-parameter search as classical.run_fold, plus the training-set score."""
    from src import classical
    tr, va, te = np.isin(subj, train), np.isin(subj, val), subj == test
    keys = list(classical.GRIDS[name])
    best = (-1, None, None)
    for values in product(*classical.GRIDS[name].values()):
        params = dict(zip(keys, values))
        pipe = classical._fit(classical.build(name, params, n_classes), name, X[tr], y[tr], n_classes)
        score = f1_score(y[va], pipe.predict(X[va]), average="macro")
        if score > best[0]:
            best = (score, params, pipe)
    val_f1, params, pipe = best
    # the main pipeline scores the arg-max of predict_proba (for SVM this can differ from predict)
    pred = lambda mask: pipe.predict_proba(X[mask]).argmax(1)
    return {"test": int(test), "train_f1": macro_f1(y[tr], pred(tr)),
            "val_f1": float(val_f1), "test_f1": macro_f1(y[te], pred(te)),
            "best_epoch": np.nan, "params": json.dumps(params)}


def run_classical(name, task, modality, df, n_jobs):
    cols = P.feature_columns(df, modality)
    X = df[cols].values.astype(float)
    y = P.task_labels(df.label.values, task)
    subj = df.subject.values
    n_classes = len(np.unique(y))
    rows = Parallel(n_jobs=n_jobs)(
        delayed(classical_fold)(name, X, y, subj, test, train, val, n_classes)
        for test, train, val in E.loso_folds())
    return rows


# --------------------------------------------------------------------------- deep models
def run_deep(name, task, modality, data, cfg):
    import torch
    from src import deep
    captured = []
    original = deep.train_model

    def train_and_score(mname, Xtr, ytr, Xva, yva, n_classes, *args, **kwargs):
        model, val_f1, epoch = original(mname, Xtr, ytr, Xva, yva, n_classes, *args, **kwargs)
        with torch.no_grad():
            pred = deep.predict_logits(model, Xtr).argmax(1)
        y_np = ytr.cpu().numpy() if hasattr(ytr, "cpu") else np.asarray(ytr)
        captured.append({"train_f1": macro_f1(y_np, pred), "best_epoch": epoch})
        return model, val_f1, epoch

    deep.train_model = train_and_score
    try:
        deep.run_experiment(name, task, modality, data, cfg)
    finally:
        deep.train_model = original
    with open(C.PRED_DIR / f"{name}__{task}__{modality}__folds.json") as f:
        folds = json.load(f)
    assert len(folds) == len(captured), "expected one training run per fold"
    return [{"test": int(fo["test"]), "train_f1": ca["train_f1"], "val_f1": float(fo["val_macro_f1"]),
             "test_f1": float(fo["test_macro_f1"]), "best_epoch": ca["best_epoch"], "params": ""}
            for fo, ca in zip(folds, captured)]


# --------------------------------------------------------------------------- report
def summarise(df):
    g = df.groupby(["task", "modality", "model"], sort=False)
    s = g.agg(train_f1=("train_f1", "mean"), val_f1=("val_f1", "mean"), test_f1=("test_f1", "mean"),
              test_sd=("test_f1", "std"), best_epoch=("best_epoch", "median")).reset_index()
    s["gap_train_test"] = s.train_f1 - s.test_f1
    s.insert(3, "name", s.model.map(lambda m: NAMES.get(m, m)))
    return s


def plot(summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = summary[["task", "modality"]].drop_duplicates().values.tolist()
    fig, axes = plt.subplots(1, len(panels), figsize=(max(7.0, 5.2 * len(panels)), 4.2), squeeze=False)
    for ax, (task, modality) in zip(axes[0], panels):
        s = summary[(summary.task == task) & (summary.modality == modality)]
        x = np.arange(len(s)); w = 0.27
        for k, (col, label, colour) in enumerate((("train_f1", "Train (12 subjects)", "#C44E52"),
                                                  ("val_f1", "Validation (2 subjects)", "#DD8452"),
                                                  ("test_f1", "Test (unseen subject)", "#4C72B0"))):
            ax.bar(x + (k - 1) * w, s[col], w, label=label, color=colour)
        ax.set_xticks(x, s.name, rotation=25, ha="right")
        ax.set_ylim(0, 1.05); ax.set_ylabel("Macro-F1")
        ax.set_title(f"{task}, {modality}")
        ax.yaxis.grid(True, color="#dce6f0"); ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=False)
    fig.suptitle("Macro-F1 on training, validation and test subjects (LOSO mean)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = C.FIG_DIR / "overfit_train_vs_test.png"
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


def write_markdown(summary):
    lines = ["# Overfitting check", "",
             "Macro-F1 averaged over the 15 LOSO folds. Train = the 12 training subjects the model was "
             "fitted on; validation = the 2 tuning subjects; test = the held-out subject.", "",
             "| Task | Modality | Model | Train | Validation | Test (± SD) | Train − test | Best epoch |",
             "|---|---|---|---|---|---|---|---|"]
    for r in summary.itertuples():
        ep = "–" if pd.isna(r.best_epoch) else f"{r.best_epoch:.0f}"
        lines.append(f"| {r.task} | {r.modality} | {r.name} | {r.train_f1:.3f} | {r.val_f1:.3f} | "
                     f"{r.test_f1:.3f} ± {r.test_sd:.3f} | {r.gap_train_test:+.3f} | {ep} |")
    path = C.RESULTS_DIR / "overfit_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["rf", "xgb", "svm", "cnn_bilstm", "tcn", "conv_transformer"])
    ap.add_argument("--tasks", nargs="+", default=list(C.TASKS))
    ap.add_argument("--modalities", nargs="+", default=["wrist", "chest"])
    ap.add_argument("--results-dir", default="results_overfit")
    ap.add_argument("--epochs", type=int, default=None, help="cap deep-model epochs (quick trial runs)")
    ap.add_argument("--n-jobs", type=int, default=-1, help="parallel folds for classical models")
    args = ap.parse_args()

    set_results_dir(args.results_dir)
    cfg = copy.deepcopy(C.DL_CONFIG)
    if args.epochs:
        cfg["max_epochs"] = args.epochs
        for override in cfg.get("model_overrides", {}).values():
            override.pop("max_epochs", None)
            if "pretrain" in override:
                override["pretrain"]["epochs"] = min(override["pretrain"]["epochs"], args.epochs)

    classical_models = [m for m in args.models if m in CLASSICAL]
    deep_models = [m for m in args.models if m not in CLASSICAL]
    df = P.load_features() if classical_models else None
    data = None
    if deep_models:
        from src import deep
        data = deep.load_data()

    rows = []
    for task in args.tasks:
        for modality in args.modalities:
            for m in args.models:
                print(f"[overfit] {m} / {task} / {modality}")
                fold_rows = (run_classical(m, task, modality, df, args.n_jobs) if m in CLASSICAL
                             else run_deep(m, task, modality, data, cfg))
                for r in fold_rows:
                    rows.append({"task": task, "modality": modality, "model": m, **r})
                last = pd.DataFrame(fold_rows)
                print(f"[overfit]   train {last.train_f1.mean():.3f}  val {last.val_f1.mean():.3f}  "
                      f"test {last.test_f1.mean():.3f}")
                folds = pd.DataFrame(rows)
                folds.to_csv(C.TABLE_DIR / "overfit_folds.csv", index=False)   # saved after every model

    summary = summarise(folds)
    summary.to_csv(C.TABLE_DIR / "overfit_summary.csv", index=False)
    print(f"[overfit] {C.TABLE_DIR / 'overfit_summary.csv'}")
    print(f"[overfit] {plot(summary)}")
    print(f"[overfit] {write_markdown(summary)}")


if __name__ == "__main__":
    main()
