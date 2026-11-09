"""Exploratory data analysis: class balance, signal traces, subject variability,
feature effect sizes, wrist-vs-chest agreement and self-report manipulation check."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kruskal
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from . import config as C
from . import preprocessing as P

LABEL_NAMES = {1: "Baseline", 2: "Stress", 3: "Amusement"}
PALETTE = {"Baseline": "#4C72B0", "Stress": "#C44E52", "Amusement": "#55A868"}
KEY_FEATURES = {
    "w_EDA_SCL_mean": "Wrist SCL (µS)", "w_EDA_SCR_count": "Wrist SCR count / min",
    "w_BVP_HR_mean": "Wrist HR from BVP (bpm)", "w_TEMP_mean": "Wrist temperature (°C)",
    "w_ACC_mag_std": "Wrist ACC magnitude SD (g)", "c_ECG_HR_mean": "Chest HR from ECG (bpm)",
    "c_ECG_RMSSD": "Chest RMSSD (s)", "c_Resp_rate": "Respiration rate (br/min)",
}


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- #
def dataset_summary(df):
    counts = df.groupby(["subject", "label"]).size().unstack(fill_value=0).rename(columns=LABEL_NAMES)
    counts["Total"] = counts.sum(1)
    counts.loc["All"] = counts.sum()
    counts.to_csv(C.TABLE_DIR / "eda_window_counts.csv")

    durations = []
    for s in C.SUBJECTS:
        z = np.load(C.PROCESSED_DIR / f"S{s}_session.npz")
        row = {"subject": s}
        for lab, name in LABEL_NAMES.items():
            row[f"{name}_min"] = (z["label"] == lab).sum() / 4 / 60
        durations.append(row)
    pd.DataFrame(durations).to_csv(C.TABLE_DIR / "eda_condition_durations.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 4))
    counts.drop("All")[list(LABEL_NAMES.values())].plot.bar(
        stacked=True, ax=ax, color=[PALETTE[n] for n in LABEL_NAMES.values()])
    ax.set_xlabel("Subject"); ax.set_ylabel("# 60-s windows")
    ax.set_title("Windows per subject and condition (60 s window, 5 s step)")
    _save(fig, "eda_class_distribution.png")
    print(counts.loc["All"].to_string())


def session_plot(sid=2):
    z = np.load(C.PROCESSED_DIR / f"S{sid}_session.npz")
    t = z["t"] / 60
    panels = [("w_eda", "Wrist EDA (µS)"), ("w_hr", "Wrist HR, BVP (bpm)"),
              ("c_hr", "Chest HR, ECG (bpm)"), ("w_temp", "Wrist TEMP (°C)"),
              ("w_accmag", "Wrist |ACC| (g)")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 10), sharex=True)
    segs = P.find_segments(np.repeat(z["label"], C.FS_LABEL // 4))
    for ax, (key, title) in zip(axes, panels):
        x = z[key]
        if key.endswith("hr"):
            x = pd.Series(x).rolling(20, center=True, min_periods=1).median().values
        ax.plot(t, x, lw=0.6, color="k")
        for lab, s, e in segs:
            ax.axvspan(s / 60, e / 60, color=PALETTE[LABEL_NAMES[lab]], alpha=0.2)
        ax.set_ylabel(title, fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.3) for c in PALETTE.values()]
    axes[0].legend(handles, PALETTE.keys(), loc="upper right", ncol=3, fontsize=8)
    axes[-1].set_xlabel("Time since start of recording (min)")
    axes[0].set_title(f"S{sid}: wearable signals across the protocol")
    _save(fig, f"eda_session_S{sid}.png")


def subject_variability(df):
    d = df.assign(condition=df.label.map(LABEL_NAMES))
    means = d.groupby(["subject", "condition"])[list(KEY_FEATURES)].mean().reset_index()
    order = list(LABEL_NAMES.values())
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, (feat, title) in zip(axes.ravel(), KEY_FEATURES.items()):
        for s, g in means.groupby("subject"):
            g = g.set_index("condition").reindex(order)
            ax.plot(order, g[feat], marker="o", lw=0.8, alpha=0.6)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Per-subject condition means (one line per subject): large between-subject offsets")
    _save(fig, "eda_subject_variability.png")


def feature_distributions(df):
    d = df.assign(condition=df.label.map(LABEL_NAMES))
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, (feat, title) in zip(axes.ravel(), KEY_FEATURES.items()):
        sns.violinplot(data=d, x="condition", y=feat, hue="condition", palette=PALETTE,
                       order=list(LABEL_NAMES.values()), ax=ax, cut=0, inner="quartile", legend=False)
        ax.set_title(title, fontsize=9); ax.set_xlabel(""); ax.set_ylabel("")
    fig.suptitle("Pooled window-level feature distributions by condition")
    _save(fig, "eda_feature_violins.png")


def effect_sizes(df):
    """Cohen's d (stress vs non-stress) pooled and averaged within subject; Kruskal-Wallis H (3 classes)."""
    cols = P.feature_columns(df, "combined")
    rows = []
    for c in cols:
        x = df[c]
        st, ns = x[df.label == 2].dropna(), x[df.label != 2].dropna()
        sp = np.sqrt((st.var() + ns.var()) / 2)
        d_pooled = (st.mean() - ns.mean()) / sp if sp > 0 else np.nan
        within = []
        for s, g in df.groupby("subject"):
            a, b = g.loc[g.label == 2, c].dropna(), g.loc[g.label != 2, c].dropna()
            sp_s = np.sqrt((a.var() + b.var()) / 2)
            if len(a) > 1 and len(b) > 1 and sp_s > 0:
                within.append((a.mean() - b.mean()) / sp_s)
        groups = [x[df.label == k].dropna() for k in (1, 2, 3)]
        h = kruskal(*groups).statistic if all(len(g) > 1 for g in groups) else np.nan
        rows.append({"feature": c, "device": "wrist" if c.startswith("w_") else "chest",
                     "cohen_d_pooled": d_pooled, "cohen_d_within_subject_mean": np.nanmean(within),
                     "sign_consistency": np.mean(np.sign(within) == np.sign(np.nanmean(within))),
                     "kruskal_H_3class": h})
    es = pd.DataFrame(rows).sort_values("cohen_d_pooled", key=np.abs, ascending=False)
    es.to_csv(C.TABLE_DIR / "eda_feature_effect_sizes.csv", index=False)

    top = es.head(20)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top.feature[::-1], top.cohen_d_pooled[::-1],
            color=["#DD8452" if d == "wrist" else "#8172B3" for d in top.device[::-1]], label="pooled")
    ax.scatter(top.cohen_d_within_subject_mean[::-1], top.feature[::-1], color="k", s=12,
               zorder=3, label="mean within-subject")
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Cohen's d (stress vs non-stress)")
    ax.set_title("Top-20 features by effect size (orange = wrist, purple = chest)")
    ax.legend(loc="lower right")
    _save(fig, "eda_effect_sizes.png")
    return es


def correlation_heatmap(df):
    cols = P.feature_columns(df, "wrist")
    corr = df[cols].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr, cmap="vlag", center=0, ax=ax, xticklabels=True, yticklabels=True,
                cbar_kws={"label": "Spearman ρ"})
    ax.tick_params(labelsize=6)
    ax.set_title("Wrist feature correlation (Spearman)")
    _save(fig, "eda_wrist_feature_correlation.png")


def pca_plot(df):
    cols = P.feature_columns(df, "wrist")
    X = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[cols]))
    pca = PCA(2, random_state=C.SEED).fit(X)
    Z = pca.transform(X)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for lab, name in LABEL_NAMES.items():
        m = df.label.values == lab
        axes[0].scatter(Z[m, 0], Z[m, 1], s=4, alpha=0.5, color=PALETTE[name], label=name)
    axes[0].legend(markerscale=3); axes[0].set_title("Wrist features, PCA — coloured by condition")
    sc = axes[1].scatter(Z[:, 0], Z[:, 1], s=4, alpha=0.6, c=df.subject.values, cmap="tab20")
    axes[1].legend(*sc.legend_elements(num=None), title="Subject", fontsize=6, ncol=2, loc="best")
    axes[1].set_title("Same projection — coloured by subject")
    for ax in axes:
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    _save(fig, "eda_pca_condition_vs_subject.png")


def hr_agreement(df):
    """Wrist PPG heart rate vs chest ECG heart rate per window — a wrist signal-quality check."""
    d = df[["subject", "label", "w_BVP_HR_mean", "c_ECG_HR_mean", "w_ACC_mag_std"]].dropna()
    d = d.assign(abs_err=(d.w_BVP_HR_mean - d.c_ECG_HR_mean).abs(), condition=d.label.map(LABEL_NAMES))
    summary = d.groupby("condition").abs_err.describe()
    summary.loc["All"] = d.abs_err.describe()
    summary.to_csv(C.TABLE_DIR / "eda_hr_agreement.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, g in d.groupby("condition"):
        axes[0].scatter(g.c_ECG_HR_mean, g.w_BVP_HR_mean, s=4, alpha=0.4, color=PALETTE[name], label=name)
    lim = [d[["c_ECG_HR_mean", "w_BVP_HR_mean"]].min().min(), d[["c_ECG_HR_mean", "w_BVP_HR_mean"]].max().max()]
    axes[0].plot(lim, lim, "k--", lw=0.8)
    axes[0].set_xlabel("Chest ECG HR (bpm)"); axes[0].set_ylabel("Wrist BVP HR (bpm)")
    axes[0].legend(markerscale=3); axes[0].set_title(f"Per-window HR agreement (r = {d.c_ECG_HR_mean.corr(d.w_BVP_HR_mean):.2f})")
    sns.boxplot(data=d, x="subject", y="abs_err", ax=axes[1], color="#bbbbbb", fliersize=1)
    axes[1].set_ylabel("|HR_wrist − HR_chest| (bpm)"); axes[1].set_title("Wrist HR error by subject")
    _save(fig, "eda_hr_agreement.png")


# --------------------------------------------------------------------------- #
def parse_questionnaire(sid):
    rows = [l.split(";") for l in (C.DATA_DIR / f"S{sid}" / f"S{sid}_quest.csv").read_text().splitlines()]
    order = [x.strip() for x in rows[1][1:] if x.strip()]
    conds = [c for c in order if "Read" not in c]
    names = {"Base": "Baseline", "TSST": "Stress", "Fun": "Amusement"}
    stai = [list(map(float, r[1:7])) for r in rows if r[0].startswith("# STAI")]
    dim = [list(map(float, r[1:3])) for r in rows if r[0].startswith("# DIM")]
    out = []
    for c, s, d in zip(conds, stai, dim):
        s = np.array(s)
        # items: at ease(+), nervous(-), jittery(-), relaxed(+), worried(-), pleasant(+)
        s[[0, 3, 5]] = 5 - s[[0, 3, 5]]
        out.append({"subject": sid, "condition": names.get(c, "Meditation"),
                    "STAI_anxiety": s.sum() * 20 / 6, "SAM_valence": d[0], "SAM_arousal": d[1]})
    return out


def questionnaire_plot():
    q = pd.DataFrame([r for s in C.SUBJECTS for r in parse_questionnaire(s)])
    q.to_csv(C.TABLE_DIR / "eda_questionnaires.csv", index=False)
    order = ["Baseline", "Stress", "Amusement", "Meditation"]
    pal = dict(PALETTE, Meditation="#8C8C8C")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, ["STAI_anxiety", "SAM_valence", "SAM_arousal"]):
        sns.boxplot(data=q, x="condition", y=col, order=order, hue="condition", palette=pal, ax=ax, legend=False)
        sns.stripplot(data=q, x="condition", y=col, order=order, color="k", size=3, ax=ax)
        ax.set_xlabel("")
    fig.suptitle("Self-report manipulation check (higher STAI = more anxious)")
    _save(fig, "eda_questionnaires.png")
    print(q.groupby("condition")[["STAI_anxiety", "SAM_valence", "SAM_arousal"]].mean().round(2).to_string())


def run(example_subject=2):
    C.ensure_dirs()
    df = P.load_features()
    print(f"[eda] {len(df)} windows, {df.subject.nunique()} subjects, "
          f"{len(P.feature_columns(df, 'wrist'))} wrist + {len(P.feature_columns(df, 'chest'))} chest features")
    dataset_summary(df)
    session_plot(example_subject)
    subject_variability(df)
    feature_distributions(df)
    es = effect_sizes(df)
    print("[eda] top features by |Cohen's d| (stress vs non-stress):")
    print(es.head(10)[["feature", "cohen_d_pooled", "cohen_d_within_subject_mean"]].round(2).to_string(index=False))
    correlation_heatmap(df)
    pca_plot(df)
    hr_agreement(df)
    questionnaire_plot()
    print(f"[eda] figures -> {C.FIG_DIR}")
