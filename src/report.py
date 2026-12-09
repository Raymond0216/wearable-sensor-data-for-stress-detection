"""Final evaluation: aggregates LOSO predictions of all models into tables, figures and tests."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from . import config as C
from . import evaluation as E
from . import preprocessing as P

NAMES = {"rf": "Random Forest", "xgb": "XGBoost", "svm": "SVM",
         "bilstm": "BiLSTM", "cnn_bilstm": "1D-CNN+BiLSTM", "tcn": "TCN", "transformer": "Transformer",
         "conv_transformer": "Conv-Transformer", "conv_transformer_ssl": "Conv-Transformer (SSL)"}
FAMILY = {"rf": "classical", "xgb": "classical", "svm": "classical",
          "bilstm": "deep", "cnn_bilstm": "deep", "tcn": "deep", "transformer": "deep",
          "conv_transformer": "deep", "conv_transformer_ssl": "deep"}
MAIN_MODALITIES = ["wrist", "chest", "combined", "late-fusion"]


def _base(model):
    """'conv_transformer-ens3' -> 'conv_transformer' (seed ensembles are saved as '<model>-ens<N>')."""
    return model.split(C.ENSEMBLE_TAG)[0]


def _label(model):
    """Display name, e.g. 'Conv-Transformer' or 'Conv-Transformer ×3' for a 3-seed ensemble."""
    base, _, n = model.partition(C.ENSEMBLE_TAG)
    return NAMES[base] + (f" ×{n}" if n else "")


def _order(model):
    """Sort key: the order of NAMES, an ensemble directly after its single model."""
    base, _, n = model.partition(C.ENSEMBLE_TAG)
    return list(NAMES).index(base) + (int(n) / 1000 if n else 0.0)
METRICS = ["macro_f1", "balanced_acc", "accuracy", "auroc", "auprc", "ece", "brier"]


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _proba(df, kind="cal"):
    return df[sorted([c for c in df.columns if c.startswith(f"p_{kind}_")])].values


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_predictions():
    exps = {}
    for f in sorted(C.PRED_DIR.glob("*__*__*.csv")):
        model, task, modality = f.stem.split("__")
        if _base(model) in NAMES:
            exps[(model, task, modality)] = pd.read_csv(f)
    # late fusion = average of wrist-only and chest-only probabilities (also within each
    # normalisation variant, e.g. wrist-subjnorm + chest-subjnorm -> late-fusion-subjnorm)
    for (model, task, modality) in list(exps):
        base, variant = P.split_modality(modality)
        suffix = f"-{variant}" if variant else ""
        if base == "wrist" and (model, task, "chest" + suffix) in exps:
            m = exps[(model, task, modality)].merge(exps[(model, task, "chest" + suffix)],
                                                    on=["subject", "t_start", "y_true"], suffixes=("_w", "_c"))
            out = m[["subject", "t_start", "y_true"]].copy()
            k = len([c for c in m.columns if c.startswith("p_cal_") and c.endswith("_w")])
            for kind in ("raw", "cal"):
                for j in range(k):
                    out[f"p_{kind}_{j}"] = (m[f"p_{kind}_{j}_w"] + m[f"p_{kind}_{j}_c"]) / 2
            exps[(model, task, "late-fusion" + suffix)] = out
    return exps


# --------------------------------------------------------------------------- #
# Tables
# --------------------------------------------------------------------------- #
def per_subject_metrics(exps):
    rows = []
    for (model, task, modality), df in exps.items():
        for s, g in df.groupby("subject"):
            y = g.y_true.values
            m = E.compute_metrics(y, _proba(g, "cal"))
            m["ece_uncalibrated"] = E.expected_calibration_error(y, _proba(g, "raw"))
            rows.append({"model": model, "family": FAMILY[_base(model)], "task": task,
                         "modality": modality, "subject": s, **m})
    ps = pd.DataFrame(rows)
    ps["experiment"] = ps.model + "|" + ps.modality
    return ps


def summary_table(exps, ps):
    agg = ps.groupby(["task", "modality", "family", "model"])[METRICS + ["ece_uncalibrated"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    pooled = []
    for (model, task, modality), df in exps.items():
        m = E.compute_metrics(df.y_true.values, _proba(df, "cal"))
        pooled.append({"task": task, "modality": modality, "family": FAMILY[_base(model)], "model": model,
                       **{f"pooled_{k}": v for k, v in m.items() if k in METRICS}})
    out = agg.reset_index().merge(pd.DataFrame(pooled), on=["task", "modality", "family", "model"])
    out.to_csv(C.TABLE_DIR / "results_summary.csv", index=False)
    return out


def write_markdown(summary, path):
    lines = []
    for task in C.TASKS:
        s = summary[summary.task == task]
        if s.empty:
            continue
        lines += [f"\n## Task: {task}  (LOSO, mean ± SD over 15 test subjects; calibrated probabilities)\n",
                  "| Modality | Model | Macro-F1 | Bal. acc | AUROC | AUPRC | ECE (raw→cal) | Brier |",
                  "|---|---|---|---|---|---|---|---|"]
        order = {m: i for i, m in enumerate(MAIN_MODALITIES)}
        s = s.assign(_o=s.modality.map(lambda m: order.get(m, 10)), _n=s.model.map(_order))
        for _, r in s.sort_values(["_o", "modality", "_n"]).iterrows():
            f = lambda k: f"{r[k + '_mean']:.3f} ± {r[k + '_std']:.3f}"
            lines.append(f"| {r.modality} | {_label(r.model)} | {f('macro_f1')} | {f('balanced_acc')} | "
                         f"{f('auroc')} | {f('auprc')} | {r.ece_uncalibrated_mean:.3f}→{r.ece_mean:.3f} | "
                         f"{r.brier_mean:.3f} |")
    path.write_text("# Results summary\n" + "\n".join(lines) + "\n", encoding="utf-8")


def statistical_tests(ps):
    out = []
    for task in C.TASKS:
        # model comparison on the wrist (consumer device) modality
        w = ps[(ps.task == task) & (ps.modality == "wrist")]
        if w.model.nunique() > 1:
            t = E.paired_wilcoxon(w, group_col="model").assign(task=task, family_of_tests="models@wrist")
            out.append(t)
        # sensor comparison for each model: wrist vs chest vs combined vs late fusion
        mods = ps[(ps.task == task) & ps.modality.isin(MAIN_MODALITIES)]
        frames = [E.paired_wilcoxon(g, group_col="modality").assign(model=m)
                  for m, g in mods.groupby("model") if g.modality.nunique() > 1]
        if frames:
            t = pd.concat(frames, ignore_index=True)
            t["p_holm"] = E.holm_correction(t.p.values)
            t["significant"] = t.p_holm < 0.05
            out.append(t.assign(task=task, family_of_tests="modalities@each-model"))
        # each normalisation variant vs the same model / modality with the default normalisation
        d = ps[ps.task == task]
        for v in C.NORM_VARIANTS:
            frames = []
            for (model, mod), _ in d.groupby(["model", "modality"]):
                base, variant = P.split_modality(mod)
                pair = d[(d.model == model) & d.modality.isin([base, mod])]
                if variant == v and pair.modality.nunique() == 2:
                    frames.append(E.paired_wilcoxon(pair, group_col="modality").assign(model=model))
            if frames:
                t = pd.concat(frames, ignore_index=True)
                t["p_holm"] = E.holm_correction(t.p.values)
                t["significant"] = t.p_holm < 0.05
                out.append(t.assign(task=task, family_of_tests=f"{v}-vs-default@each-model"))
    if out:
        res = pd.concat(out, ignore_index=True)
        res.to_csv(C.TABLE_DIR / "wilcoxon_holm_tests.csv", index=False)
        return res
    return pd.DataFrame()


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_main_comparison(ps):
    for task in C.TASKS:
        d = ps[(ps.task == task) & ps.modality.isin(MAIN_MODALITIES)].copy()
        if d.empty:
            continue
        d["Model"] = d.model.map(_label)
        order = [_label(m) for m in sorted(d.model.unique(), key=_order)]
        fig, ax = plt.subplots(figsize=(11, 4.5))
        sns.barplot(data=d, x="Model", y="macro_f1", hue="modality", order=order,
                    hue_order=[m for m in MAIN_MODALITIES if m in d.modality.unique()],
                    errorbar="se", capsize=0.05, ax=ax, palette="Set2")
        ax.set_ylabel("Macro-F1 (mean ± SE over LOSO folds)")
        ax.set_ylim(0, 1); ax.set_xlabel("")
        ax.set_title(f"{task}: wrist (Empatica E4) vs chest (RespiBAN) vs fusion")
        ax.legend(title="Sensor", loc="lower right")
        _save(fig, f"results_main_comparison_{task}.png")


def plot_confusions(exps, modality="wrist"):
    for task in C.TASKS:
        keys = [k for k in exps if k[1] == task and k[2] == modality]
        keys.sort(key=lambda k: _order(k[0]))
        if not keys:
            continue
        labels = C.CLASS_NAMES[task]
        fig, axes = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 3.4), squeeze=False)
        for ax, k in zip(axes[0], keys):
            df = exps[k]
            cm = confusion_matrix(df.y_true, _proba(df).argmax(1), labels=range(len(labels)), normalize="true")
            sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, cbar=False, ax=ax,
                        xticklabels=labels, yticklabels=labels)
            ax.set_title(_label(k[0]), fontsize=10); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        fig.suptitle(f"Pooled LOSO confusion matrices (row-normalised) — {task}, {modality}")
        _save(fig, f"results_confusion_{task}_{modality}.png")


def plot_reliability(exps, modality="wrist"):
    for task in C.TASKS:
        keys = sorted([k for k in exps if k[1] == task and k[2] == modality], key=lambda k: _order(k[0]))
        if not keys:
            continue
        fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.4), squeeze=False)
        for ax, k in zip(axes[0], keys):
            df = exps[k]
            for kind, color in (("raw", "#C44E52"), ("cal", "#4C72B0")):
                p = _proba(df, kind)
                rb = E.reliability_bins(df.y_true.values, p)
                ece = E.expected_calibration_error(df.y_true.values, p)
                ax.plot(rb.confidence, rb.accuracy, "o-", color=color, ms=3,
                        label=f"{'uncalibrated' if kind == 'raw' else 'temp-scaled'} ECE={ece:.3f}")
            ax.plot([0, 1], [0, 1], "k--", lw=0.8)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_title(_label(k[0]), fontsize=10); ax.set_xlabel("Confidence"); ax.set_ylabel("Accuracy")
            ax.legend(fontsize=7, loc="upper left")
        fig.suptitle(f"Reliability diagrams — {task}, {modality}")
        _save(fig, f"results_reliability_{task}_{modality}.png")


def selective_prediction(exps, modality="wrist"):
    rows = []
    for task in C.TASKS:
        keys = sorted([k for k in exps if k[1] == task and k[2] == modality], key=lambda k: _order(k[0]))
        if not keys:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        for k in keys:
            df = exps[k]
            cur = E.selective_curve(df.y_true.values, _proba(df))
            ax.plot(cur.coverage, cur.macro_f1, "o-", ms=3, label=_label(k[0]),
                    ls="-" if FAMILY[_base(k[0])] == "classical" else "--")
            rows.append(cur.assign(model=k[0], task=task, modality=modality))
        ax.invert_xaxis()
        ax.set_xlabel("Coverage (fraction of windows not deferred)"); ax.set_ylabel("Macro-F1 on retained windows")
        ax.set_title(f"Selective prediction — {task}, {modality}")
        ax.legend(fontsize=8)
        _save(fig, f"results_selective_{task}_{modality}.png")
    if rows:
        out = pd.concat(rows, ignore_index=True)
        out.to_csv(C.TABLE_DIR / "selective_prediction.csv", index=False)
        return out


def plot_per_subject(ps):
    for task in C.TASKS:
        d = ps[(ps.task == task) & ps.modality.isin(["wrist", "chest"])]
        if d.empty:
            continue
        d = d.assign(exp=d.model.map(_label) + " (" + d.modality + ")")
        wide = d.pivot(index="exp", columns="subject", values="macro_f1")
        wide = wide.loc[wide.mean(1).sort_values(ascending=False).index]
        fig, ax = plt.subplots(figsize=(12, 0.45 * len(wide) + 1.5))
        sns.heatmap(wide, annot=True, fmt=".2f", cmap="RdYlGn", vmin=0.3, vmax=1, ax=ax,
                    annot_kws={"fontsize": 7}, cbar_kws={"label": "Macro-F1"})
        ax.set_xlabel("Held-out test subject"); ax.set_ylabel("")
        ax.set_title(f"Per-subject LOSO macro-F1 — {task}")
        _save(fig, f"results_per_subject_{task}.png")


def plot_ablation(ps):
    rows = []
    for task in C.TASKS:
        d = ps[ps.task == task]
        for model in d.model.unique():
            full = d[(d.model == model) & (d.modality == "wrist")].set_index("subject").macro_f1
            for sig in C.WRIST_SIGNAL_GROUPS:
                abl = d[(d.model == model) & (d.modality == f"wrist-no{sig}")].set_index("subject").macro_f1
                if len(abl) and len(full):
                    delta = (abl - full).dropna()
                    rows.append({"task": task, "model": model, "dropped": sig, "delta_mean": delta.mean(),
                                 "delta_se": delta.std() / np.sqrt(len(delta)),
                                 "macro_f1_without": abl.mean(), "macro_f1_full": full.mean()})
    if not rows:
        return None
    ab = pd.DataFrame(rows)
    ab.to_csv(C.TABLE_DIR / "ablation_wrist_signals.csv", index=False)
    tasks = ab.task.unique()
    fig, axes = plt.subplots(1, len(tasks), figsize=(6 * len(tasks), 4), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        a = ab[ab.task == task].assign(Model=lambda x: x.model.map(_label))
        sns.barplot(data=a, x="dropped", y="delta_mean", hue="Model", ax=ax, palette="Set1",
                    hue_order=[_label(m) for m in sorted(a.model.unique(), key=_order)])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xlabel("Wrist signal removed"); ax.set_ylabel("Δ macro-F1 vs all wrist signals")
        ax.set_title(f"Leave-one-signal-out ablation — {task}")
    _save(fig, "results_ablation_wrist.png")
    return ab


def plot_normalisation(ps):
    """Δ macro-F1 of every normalisation variant vs the default normalisation of the same model
    and sensor (default = training-set scaling for classical models, per-window for deep models)."""
    rows = []
    for task in C.TASKS:
        d = ps[ps.task == task]
        for (model, mod), g in d.groupby(["model", "modality"]):
            base, variant = P.split_modality(mod)
            if not variant:
                continue
            ref = d[(d.model == model) & (d.modality == base)].set_index("subject").macro_f1
            new = g.set_index("subject").macro_f1
            delta = (new - ref).dropna()
            if len(delta):
                rows.append({"task": task, "model": model, "modality": base, "variant": variant,
                             "uses_test_subject_signals": variant in C.CALIBRATION_VARIANTS,
                             "macro_f1_default": ref.mean(), "macro_f1_variant": new.mean(),
                             "delta_mean": delta.mean(), "delta_se": delta.std() / np.sqrt(len(delta)),
                             "n_subjects_improved": int((delta > 0).sum()), "n_subjects": len(delta)})
    if not rows:
        return None
    nc = pd.DataFrame(rows)
    nc.to_csv(C.TABLE_DIR / "normalisation_comparison.csv", index=False)
    tasks = list(nc.task.unique())
    variants = [v for v in C.NORM_VARIANTS if v in nc.variant.unique()]
    models = sorted(nc.model.unique(), key=_order)
    palette = dict(zip([_label(m) for m in models], sns.color_palette("Set2", len(models))))   # same colour per model
    fig, axes = plt.subplots(len(variants), len(tasks), figsize=(6 * len(tasks), 3.6 * len(variants)),
                             squeeze=False)
    for i, v in enumerate(variants):
        for j, task in enumerate(tasks):
            ax = axes[i, j]
            s = nc[(nc.task == task) & (nc.variant == v)].assign(Model=lambda x: x.model.map(_label))
            if s.empty:
                ax.set_axis_off()
                continue
            order = [m for m in MAIN_MODALITIES if m in s.modality.unique()]
            hue_order = [_label(m) for m in models if m in s.model.unique()]
            sns.barplot(data=s, x="modality", y="delta_mean", hue="Model", order=order,
                        hue_order=hue_order, ax=ax, palette=palette)
            ax.axhline(0, color="k", lw=0.8)
            ax.set_xlabel("Sensor"); ax.set_ylabel(f"Δ macro-F1 ({v} − default)")
            ax.set_title(f"{v} — {task}")
            ax.legend(fontsize=7, title=None)
    _save(fig, "results_normalisation.png")
    return nc


def validation_summary():
    """Validation-subject scores of every run, read from the *__folds.json files. Use these (not the
    test scores) to choose between variants of a model; for deep models best_epoch shows whether
    training stopped almost immediately."""
    rows = []
    for f in sorted(C.PRED_DIR.glob("*__*__*__folds.json")):
        model, task, modality, _ = f.stem.split("__")
        if _base(model) not in NAMES:
            continue
        d = pd.DataFrame(json.loads(f.read_text()))
        row = {"task": task, "model": model, "modality": modality, "n_folds": len(d),
               "val_macro_f1_mean": d.val_macro_f1.mean(), "val_macro_f1_sd": d.val_macro_f1.std()}
        if "best_epoch" in d:
            row.update(best_epoch_mean=d.best_epoch.mean(), best_epoch_min=int(d.best_epoch.min()),
                       best_epoch_max=int(d.best_epoch.max()))
        rows.append(row)
    if not rows:
        return None
    vs = pd.DataFrame(rows).sort_values(["task", "modality", "model"])
    vs.to_csv(C.TABLE_DIR / "validation_summary.csv", index=False)
    return vs


def plot_shap(top=20):
    try:
        import shap
    except ImportError:
        shap = None
    for f in sorted(C.PRED_DIR.glob("shap__xgb__*.npz")):
        _, _, task, modality = f.stem.split("__")
        z = np.load(f, allow_pickle=True)
        sv, X, feats = z["shap"], z["X"], list(z["features"])
        if sv.ndim == 3:                         # multi-class: explain the stress class
            sv = sv[:, 1, :]
        imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
        imp.to_csv(C.TABLE_DIR / f"shap_importance_xgb_{task}_{modality}.csv", header=["mean_abs_shap"])
        if shap is not None:
            plt.figure()
            shap.summary_plot(sv, X, feature_names=feats, max_display=top, show=False)
            plt.title(f"SHAP (XGBoost, LOSO test folds) — {task}, {modality}, stress class")
            fig = plt.gcf()
        else:
            fig, ax = plt.subplots(figsize=(7, 6))
            imp.head(top)[::-1].plot.barh(ax=ax)
            ax.set_xlabel("mean |SHAP|")
        _save(fig, f"results_shap_xgb_{task}_{modality}.png")


def error_analysis(exps, ps, modality="wrist"):
    """Per-class recall and error rate as a function of position inside the condition block."""
    rows, pos_rows = [], []
    for (model, task, mod), df in exps.items():
        if mod != modality:
            continue
        pred = _proba(df).argmax(1)
        for c, name in enumerate(C.CLASS_NAMES[task]):
            m = df.y_true.values == c
            rows.append({"model": model, "task": task, "class": name, "recall": (pred[m] == c).mean(),
                         "n": int(m.sum()),
                         **{f"pred_as_{n2}": (pred[m] == c2).mean() for c2, n2 in enumerate(C.CLASS_NAMES[task])}})
        d = df.assign(err=(pred != df.y_true.values).astype(float))
        rel = d.groupby(["subject", "y_true"]).t_start.transform(lambda t: (t - t.min()) / max(t.max() - t.min(), 1))
        d = d.assign(position=pd.cut(rel, [-0.01, 0.25, 0.5, 0.75, 1.0], labels=["0-25%", "25-50%", "50-75%", "75-100%"]))
        g = d.groupby(["y_true", "position"], observed=True).err.mean().reset_index()
        pos_rows.append(g.assign(model=model, task=task,
                                 condition=g.y_true.map(dict(enumerate(C.CLASS_NAMES[task])))))
    if not rows:
        return
    pd.DataFrame(rows).to_csv(C.TABLE_DIR / f"error_per_class_{modality}.csv", index=False)
    pos = pd.concat(pos_rows, ignore_index=True)
    pos.to_csv(C.TABLE_DIR / f"error_by_position_{modality}.csv", index=False)
    for task in pos.task.unique():
        p = pos[pos.task == task].assign(Model=lambda x: x.model.map(_label))
        g = sns.catplot(data=p, x="position", y="err", hue="Model", col="condition", kind="point",
                        height=3.5, aspect=1.1, dodge=0.3 if p.Model.nunique() > 1 else False)
        g.set_axis_labels("Position of window within condition block", "Error rate")
        g.figure.suptitle(f"Where do errors happen? — {task}, {modality}", y=1.04)
        g.figure.savefig(C.FIG_DIR / f"results_error_by_position_{task}_{modality}.png", dpi=150, bbox_inches="tight")
        plt.close(g.figure)

    worst = ps[(ps.modality == modality)].groupby(["task", "subject"]).macro_f1.mean().reset_index()
    worst.sort_values(["task", "macro_f1"]).to_csv(C.TABLE_DIR / f"subject_difficulty_{modality}.csv", index=False)


# --------------------------------------------------------------------------- #
def run():
    C.ensure_dirs()
    exps = load_predictions()
    if not exps:
        print("[report] no predictions found — run the classical / deep stages first")
        return
    print(f"[report] {len(exps)} experiments (incl. late fusion)")
    ps = per_subject_metrics(exps)
    ps.to_csv(C.TABLE_DIR / "results_per_subject.csv", index=False)
    summary = summary_table(exps, ps)
    write_markdown(summary, C.RESULTS_DIR / "results_summary.md")
    tests = statistical_tests(ps)
    plot_main_comparison(ps)
    for modality in ("wrist", "combined"):
        plot_confusions(exps, modality)
    plot_reliability(exps)
    selective_prediction(exps)
    plot_per_subject(ps)
    plot_ablation(ps)
    nc = plot_normalisation(ps)
    validation_summary()
    plot_shap()
    error_analysis(exps, ps)

    cols = ["task", "modality", "model", "macro_f1_mean", "macro_f1_std", "balanced_acc_mean",
            "auroc_mean", "ece_uncalibrated_mean", "ece_mean"]
    print(summary[cols].sort_values(["task", "modality", "macro_f1_mean"], ascending=[True, True, False])
          .round(3).to_string(index=False))
    if len(tests):
        sig = tests[tests.significant]
        print(f"[report] {len(sig)}/{len(tests)} pairwise Wilcoxon tests significant after Holm correction")
    if nc is not None:
        print("[report] normalisation variants, Δ macro-F1 vs the default normalisation:")
        print(nc[["task", "variant", "modality", "model", "macro_f1_default", "macro_f1_variant", "delta_mean",
                  "n_subjects_improved"]].sort_values(["task", "variant", "modality"]).round(3).to_string(index=False))
    print(f"[report] tables -> {C.TABLE_DIR}\n[report] figures -> {C.FIG_DIR}\n"
          f"[report] summary -> {C.RESULTS_DIR / 'results_summary.md'}")
