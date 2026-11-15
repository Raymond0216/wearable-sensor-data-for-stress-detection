"""Classical feature-engineered baselines (Random Forest, XGBoost, SVM) under strict LOSO-CV.

A modality ending in '-subjnorm' (e.g. 'wrist-subjnorm') first z-scores every feature within each
subject (no labels used) - see preprocessing.per_subject_zscore."""
import json
import time
from itertools import product

import numpy as np
import xgboost as xgb
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config as C
from . import evaluation as E
from . import preprocessing as P

GRIDS = {
    "rf": {"max_depth": [None, 10], "min_samples_leaf": [1, 5]},
    "xgb": {"max_depth": [3, 5], "learning_rate": [0.05, 0.1]},
    "svm": {"C": [0.1, 1.0, 10.0]},
}


def build(name, params, n_classes):
    if name == "rf":
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                     n_jobs=1, random_state=C.SEED, **params)
    elif name == "xgb":
        clf = xgb.XGBClassifier(n_estimators=300, subsample=0.8, colsample_bytree=0.8,
                                tree_method="hist", n_jobs=1, random_state=C.SEED,
                                eval_metric="mlogloss" if n_classes > 2 else "logloss", **params)
    elif name == "svm":
        clf = SVC(kernel="rbf", gamma="scale", class_weight="balanced", probability=True,
                  random_state=C.SEED, **params)
    else:
        raise ValueError(name)
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()), ("clf", clf)])


def _fit(pipe, name, X, y, n_classes):
    if name == "xgb":
        w = E.class_weights(y, n_classes)[y]
        pipe.fit(X, y, clf__sample_weight=w)
    else:
        pipe.fit(X, y)
    return pipe


def run_fold(name, X, y, subj, t_start, test, train, val, n_classes, feature_names, want_shap):
    tr, va, te = np.isin(subj, train), np.isin(subj, val), subj == test
    keys = list(GRIDS[name])
    best = (-1, None, None)
    for values in product(*GRIDS[name].values()):
        params = dict(zip(keys, values))
        pipe = _fit(build(name, params, n_classes), name, X[tr], y[tr], n_classes)
        score = f1_score(y[va], pipe.predict(X[va]), average="macro")
        if score > best[0]:
            best = (score, params, pipe)
    val_f1, params, pipe = best
    temp = E.fit_temperature(E.proba_to_logits(pipe.predict_proba(X[va])), y[va])
    p_raw = pipe.predict_proba(X[te])
    p_cal = E.apply_temperature(E.proba_to_logits(p_raw), temp)
    rec = {"subject": subj[te], "t_start": t_start[te], "y_true": y[te],
           "proba_raw": p_raw, "proba_cal": p_cal}
    info = {"test": int(test), "val": [int(v) for v in val], "params": params,
            "val_macro_f1": float(val_f1), "temperature": temp}
    if want_shap and name == "xgb":
        Xt = pipe[:-1].transform(X[te])
        contrib = pipe[-1].get_booster().predict(xgb.DMatrix(Xt, feature_names=feature_names),
                                                  pred_contribs=True)
        rec["shap"] = contrib[..., :-1]
        rec["X_raw"] = pipe[0].transform(X[te])
    return rec, info


def run_experiment(name, task, modality, df, n_jobs=-1):
    cols = P.feature_columns(df, modality)
    X = df[cols].values.astype(float)
    y = P.task_labels(df.label.values, task)
    subj, t_start = df.subject.values, df.t_start.values
    n_classes = len(C.CLASS_NAMES[task])
    variant = P.split_modality(modality)[1]
    if variant == "subjnorm":
        # per-subject z-score before the pipeline (whose imputer + scaler still use training subjects)
        X = P.per_subject_zscore(X, subj)
    elif variant:
        raise ValueError(f"normalisation variant '{variant}' is only implemented for the deep models")
    want_shap = modality in ("wrist", "combined")
    t0 = time.time()
    out = Parallel(n_jobs=n_jobs)(
        delayed(run_fold)(name, X, y, subj, t_start, test, train, val, n_classes, cols, want_shap)
        for test, train, val in E.loso_folds())
    records, infos = zip(*out)
    preds = E.save_predictions(records, name, task, modality)
    with open(C.PRED_DIR / f"{name}__{task}__{modality}__folds.json", "w") as f:
        json.dump(infos, f, indent=1)
    if want_shap and name == "xgb":
        np.savez_compressed(C.PRED_DIR / f"shap__xgb__{task}__{modality}.npz",
                            shap=np.concatenate([r["shap"] for r in records]),
                            X=np.concatenate([r["X_raw"] for r in records]),
                            y=np.concatenate([r["y_true"] for r in records]),
                            features=np.array(cols))
    pcols = [c for c in preds.columns if c.startswith("p_cal_")]
    m = E.compute_metrics(preds.y_true.values, preds[pcols].values)
    print(f"[classical] {name:4s} {task:6s} {modality:13s} pooled macro-F1={m['macro_f1']:.3f} "
          f"bal-acc={m['balanced_acc']:.3f} ({time.time() - t0:.0f}s)")
    return preds


def run(models=("rf", "xgb", "svm"), tasks=C.TASKS, modalities=("wrist", "chest", "combined"),
        ablation_models=C.ABLATION_CLASSICAL_MODELS, n_jobs=-1, subject_norm=True, norms=None,
        only_ablation=False):
    """norms: which normalisations to run, e.g. ("default", "subjnorm") or ("subjnorm",).
    None keeps the standard behaviour: "default", plus "subjnorm" when subject_norm=True.
    Ablations belong to the default normalisation and run only when it is included;
    only_ablation runs nothing but the ablations."""
    C.ensure_dirs()
    if only_ablation:
        df = P.load_features()
        for task in tasks:
            for name in ablation_models:
                for sig in C.WRIST_SIGNAL_GROUPS:
                    run_experiment(name, task, f"wrist-no{sig}", df, n_jobs)
        return
    if norms is None:
        norms = ["default"] + (["subjnorm"] if subject_norm else [])
    skipped = [n for n in norms if n != "default" and n not in C.CLASSICAL_NORM_VARIANTS]
    if skipped:
        print(f"[classical] skipping {skipped}: only implemented for the deep models")
    suffixes = ["" if n == "default" else f"-{n}" for n in norms if n not in skipped]
    if not suffixes:
        return
    df = P.load_features()
    for task in tasks:
        for name in models:
            for modality in modalities:
                for suffix in suffixes:
                    run_experiment(name, task, modality + suffix, df, n_jobs)
        if "" in suffixes:
            for name in ablation_models:
                for sig in C.WRIST_SIGNAL_GROUPS:
                    run_experiment(name, task, f"wrist-no{sig}", df, n_jobs)
