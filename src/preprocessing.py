"""Signal loading, filtering, resampling and windowing for WESAD.

For every subject this produces
  * raw-signal windows at a common 32 Hz for the deep models (wrist and chest),
  * a table of hand-crafted features per window for the classical models,
  * a 4 Hz session summary used for exploratory plots.
Windows are 60 s long with a 5 s step and never cross a condition boundary.
"""
import pickle
import warnings
from fractions import Fraction

import neurokit2 as nk
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import signal as sps

from . import config as C
from . import features as F


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #
def load_subject(sid):
    with open(C.DATA_DIR / f"S{sid}" / f"S{sid}.pkl", "rb") as f:
        return pickle.load(f, encoding="latin1")


def butter(x, fs, low=None, high=None, order=4):
    """Zero-phase Butterworth filter. low/high are the pass-band edges in Hz."""
    if low and high:
        sos = sps.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    elif high:
        sos = sps.butter(order, high, btype="lowpass", fs=fs, output="sos")
    else:
        sos = sps.butter(order, low, btype="highpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x)


def resample(x, fs_in, fs_out, n_out):
    """Resample a 1-D signal to fs_out and force length n_out."""
    if fs_in == fs_out:
        y = x
    elif fs_out < fs_in:
        frac = Fraction(fs_out, fs_in).limit_denominator(1000)
        y = sps.resample_poly(x, frac.numerator, frac.denominator)
    else:
        t_in = np.arange(len(x)) / fs_in
        t_out = np.arange(int(len(x) * fs_out / fs_in)) / fs_out
        y = np.interp(t_out, t_in, x)
    if len(y) >= n_out:
        return y[:n_out]
    return np.pad(y, (0, n_out - len(y)), mode="edge")


def find_segments(labels):
    """Contiguous runs of kept protocol labels -> list of (label, start_s, end_s)."""
    change = np.flatnonzero(np.diff(labels)) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(labels)]
    segs = []
    for s, e in zip(starts, ends):
        lab = int(labels[s])
        if lab in C.KEEP_LABELS:
            segs.append((lab, s / C.FS_LABEL, e / C.FS_LABEL))
    return segs


def make_windows(segments):
    """Window start times (s) that lie fully inside a single condition segment."""
    rows = []
    for seg_id, (lab, s, e) in enumerate(segments):
        n = int(np.floor((e - s - C.WINDOW_SEC) / C.STEP_SEC)) + 1
        for k in range(max(n, 0)):
            rows.append((lab, seg_id, s + k * C.STEP_SEC))
    return pd.DataFrame(rows, columns=["label", "segment", "t_start"])


def cut(x, fs, t0, win_sec=C.WINDOW_SEC):
    i0 = int(round(t0 * fs))
    return x[i0:i0 + int(win_sec * fs)]


def instantaneous_hr(peaks, fs, n_out, fs_out=4):
    """Interpolated heart-rate trace (bpm) from peak indices, for plotting."""
    t = peaks / fs
    ibi = np.diff(t)
    ok = (ibi > 0.3) & (ibi < 2.0)
    if ok.sum() < 2:
        return np.full(n_out, np.nan)
    t_mid, hr = t[1:][ok], 60.0 / ibi[ok]
    return np.interp(np.arange(n_out) / fs_out, t_mid, hr)


# --------------------------------------------------------------------------- #
# Per-subject pipeline
# --------------------------------------------------------------------------- #
def process_subject(sid):
    d = load_subject(sid)
    labels = d["label"].astype(int)
    wrist, chest = d["signal"]["wrist"], d["signal"]["chest"]
    dur = len(labels) / C.FS_LABEL
    n32, n4 = int(dur * C.FS_DL), int(dur * 4)

    # ---------------- wrist (Empatica E4) ---------------- #
    w_acc = wrist["ACC"].astype(float) / 64.0                       # 1/64 g -> g, 32 Hz
    w_bvp = butter(wrist["BVP"].ravel().astype(float), 64, 0.5, 4.0, order=3)
    w_eda = butter(wrist["EDA"].ravel().astype(float), 4, high=1.0)
    eda_dec = nk.eda_phasic(w_eda, sampling_rate=4, method="highpass")
    w_tonic, w_phasic = eda_dec["EDA_Tonic"].values, eda_dec["EDA_Phasic"].values
    w_temp = wrist["TEMP"].ravel().astype(float)
    w_bvp_peaks = nk.ppg_findpeaks(w_bvp, sampling_rate=64, method="elgendi")["PPG_Peaks"]

    # ---------------- chest (RespiBAN, 700 Hz) ---------------- #
    fs = C.FS_CHEST
    c_acc32 = np.stack([resample(chest["ACC"][:, i].astype(float), fs, 32, n32) for i in range(3)], 1)
    c_ecg = nk.ecg_clean(chest["ECG"].ravel().astype(float), sampling_rate=fs)
    _, info = nk.ecg_peaks(c_ecg, sampling_rate=fs)
    c_rpeaks = np.asarray(info["ECG_R_Peaks"])
    c_eda4 = resample(butter(chest["EDA"].ravel().astype(float), fs, high=1.0), fs, 4, n4)
    c_eda_dec = nk.eda_phasic(c_eda4, sampling_rate=4, method="highpass")
    c_tonic, c_phasic = c_eda_dec["EDA_Tonic"].values, c_eda_dec["EDA_Phasic"].values
    c_emg = butter(chest["EMG"].ravel().astype(float), fs, low=20.0)
    c_resp32 = resample(butter(chest["Resp"].ravel().astype(float), fs, 0.1, 0.7, order=2), fs, 32, n32)
    c_temp4 = resample(butter(chest["Temp"].ravel().astype(float), fs, high=1.0), fs, 4, n4)

    # ---------------- windows ---------------- #
    segments = find_segments(labels)
    win = make_windows(segments)
    win = win[win.t_start + C.WINDOW_SEC <= dur - 1e-6].reset_index(drop=True)

    # ---------------- 32 Hz channels for deep learning ---------------- #
    wrist32 = np.stack([
        resample(w_acc[:, 0], 32, 32, n32),
        resample(w_acc[:, 1], 32, 32, n32),
        resample(w_acc[:, 2], 32, 32, n32),
        resample(w_bvp, 64, 32, n32),
        resample(w_tonic, 4, 32, n32),
        resample(w_phasic, 4, 32, n32),
        resample(w_temp, 4, 32, n32),
    ], 0)
    emg_env = butter(np.abs(c_emg), fs, high=2.0, order=2)
    chest32 = np.stack([
        c_acc32[:, 0], c_acc32[:, 1], c_acc32[:, 2],
        resample(butter(c_ecg, fs, 0.5, 15.0, order=3), fs, 32, n32),
        resample(c_eda4, 4, 32, n32),
        resample(emg_env, fs, 32, n32),
        c_resp32,
        resample(c_temp4, 4, 32, n32),
    ], 0)

    X_wrist = np.empty((len(win), len(C.WRIST_CHANNELS), C.WIN_DL), np.float32)
    X_chest = np.empty((len(win), len(C.CHEST_CHANNELS), C.WIN_DL), np.float32)
    feat_rows = []
    for i, t0 in enumerate(win.t_start.values):
        X_wrist[i] = cut(wrist32.T, C.FS_DL, t0).T
        X_chest[i] = cut(chest32.T, C.FS_DL, t0).T
        t1 = t0 + C.WINDOW_SEC
        row = {}
        # wrist features
        row.update(F.acc_features(cut(w_acc, 32, t0), 32, "w_ACC"))
        row.update(F.bvp_features(cut(w_bvp, 64, t0), "w_BVP"))
        pk = w_bvp_peaks[(w_bvp_peaks >= t0 * 64) & (w_bvp_peaks < t1 * 64)] / 64.0
        row.update(F.hrv_features(pk, "w_BVP"))
        row.update(F.eda_features(cut(w_eda, 4, t0), cut(w_tonic, 4, t0), cut(w_phasic, 4, t0), 4, "w_EDA"))
        row.update(F.temp_features(cut(w_temp, 4, t0), 4, "w_TEMP"))
        # chest features
        row.update(F.acc_features(cut(c_acc32, 32, t0), 32, "c_ACC"))
        rp = c_rpeaks[(c_rpeaks >= t0 * fs) & (c_rpeaks < t1 * fs)] / fs
        row.update(F.hrv_features(rp, "c_ECG"))
        row.update(F.eda_features(cut(c_eda4, 4, t0), cut(c_tonic, 4, t0), cut(c_phasic, 4, t0), 4, "c_EDA"))
        row.update(F.emg_features(cut(c_emg, fs, t0), fs, "c_EMG"))
        row.update(F.resp_features(cut(c_resp32, 32, t0), 32, "c_Resp"))
        row.update(F.temp_features(cut(c_temp4, 4, t0), 4, "c_Temp"))
        feat_rows.append(row)

    feats = pd.DataFrame(feat_rows)
    meta = win.assign(subject=sid)[["subject", "label", "segment", "t_start"]]
    feats = pd.concat([meta, feats], axis=1)

    # ---------------- 4 Hz session summary for EDA plots ---------------- #
    lab4 = labels[(np.arange(n4) * C.FS_LABEL / 4).astype(int)]
    acc_mag = np.linalg.norm(w_acc, axis=1)
    session = dict(
        t=np.arange(n4) / 4.0, label=lab4,
        w_eda=resample(w_eda, 4, 4, n4), w_tonic=resample(w_tonic, 4, 4, n4),
        w_phasic=resample(w_phasic, 4, 4, n4), w_temp=resample(w_temp, 4, 4, n4),
        w_accmag=resample(acc_mag, 32, 4, n4),
        w_hr=instantaneous_hr(w_bvp_peaks, 64, n4), c_hr=instantaneous_hr(c_rpeaks, fs, n4),
        c_eda=c_eda4, c_temp=c_temp4,
    )

    np.savez_compressed(C.PROCESSED_DIR / f"S{sid}_windows.npz", X_wrist=X_wrist, X_chest=X_chest,
                        y=win.label.values, t_start=win.t_start.values, segment=win.segment.values)
    np.savez_compressed(C.PROCESSED_DIR / f"S{sid}_session.npz", **session)
    feats.to_csv(C.PROCESSED_DIR / f"S{sid}_features.csv", index=False)
    return sid, len(win), win.label.value_counts().to_dict()


def run(subjects=C.SUBJECTS, n_jobs=4, force=False):
    C.ensure_dirs()
    todo = [s for s in subjects if force or not (C.PROCESSED_DIR / f"S{s}_features.csv").exists()]
    print(f"[preprocess] {len(subjects) - len(todo)} subjects cached, processing {todo}")
    if todo:
        out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(process_subject)(s) for s in todo)
        for sid, n, counts in out:
            print(f"  S{sid}: {n} windows {counts}")
    feats = pd.concat([pd.read_csv(C.PROCESSED_DIR / f"S{s}_features.csv") for s in subjects],
                      ignore_index=True)
    feats.to_csv(C.PROCESSED_DIR / "features_all.csv", index=False)
    print(f"[preprocess] feature table: {feats.shape}")
    return feats


# --------------------------------------------------------------------------- #
# Loaders used by the modelling stages
# --------------------------------------------------------------------------- #
def task_labels(y, task):
    """Map protocol labels {1,2,3} to class indices for a task."""
    y = np.asarray(y)
    if task == "3class":
        return y - 1
    return (y == 2).astype(int)


def load_features(subjects=C.SUBJECTS):
    path = C.PROCESSED_DIR / "features_all.csv"
    df = pd.read_csv(path)
    return df[df.subject.isin(subjects)].reset_index(drop=True)


def split_modality(modality):
    """'wrist-subjnorm' -> ('wrist', 'subjnorm'); 'wrist' -> ('wrist', '').
    The second element is the normalisation variant (see config.NORM_VARIANTS), '' for the default."""
    for v in C.NORM_VARIANTS:
        if modality.endswith("-" + v):
            return modality[: -len(v) - 1], v
    return modality, ""


def per_subject_zscore(X, subjects, inplace=False):
    """Z-score every feature (2-D: windows x features) or raw channel (3-D: windows x channels x
    time) within each subject, using all of that subject's windows. No labels are used, so for the
    held-out subject this corresponds to an unlabelled calibration period on a new user."""
    X = X if inplace else X.copy()
    axes = (0,) if X.ndim == 2 else (0, 2)
    subjects = np.asarray(subjects)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # all-NaN feature for one subject
        for s in np.unique(subjects):
            m = subjects == s
            xs = X[m]
            mu = np.nanmean(xs, axis=axes, keepdims=True)
            sd = np.nanstd(xs, axis=axes, keepdims=True)
            sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
            X[m] = (xs - mu) / sd
    return X


def per_subject_robust_scale(X, subjects, clip=5.0):
    """Raw channels (windows x channels x time): subtract each subject's median, divide by its
    inter-quartile range and clip to +-clip. Like per_subject_zscore (no labels used) but a few
    large motion artefacts cannot inflate a subject's scale."""
    X = X.copy()
    subjects = np.asarray(subjects)
    for s in np.unique(subjects):
        m = subjects == s
        xs = X[m]
        med = np.median(xs, axis=(0, 2), keepdims=True)
        q1, q3 = np.percentile(xs, [25, 75], axis=(0, 2), keepdims=True)
        iqr = np.where((q3 - q1) > 1e-8, q3 - q1, 1.0)
        X[m] = np.clip((xs - med) / iqr, -clip, clip)
    return X


def hybrid_normalise(X, subjects):
    """Raw channels (windows x C x time) -> (windows x 3C x time):
      * C channels of per-window z-scored signal (the shape, as in the default deep normalisation),
      * 2C constant channels with the window's mean and log-SD of every channel, z-scored within
        the subject (the level relative to that person's own average, which per-window z-scoring
        throws away). No labels are used."""
    mu, sd = X.mean(2, keepdims=True), X.std(2, keepdims=True)
    shape = ((X - mu) / (sd + 1e-6)).astype(np.float32)
    level = np.concatenate([mu[:, :, 0], np.log(sd[:, :, 0] + 1e-6)], axis=1)
    level = per_subject_zscore(level, subjects).astype(np.float32)
    level = np.broadcast_to(level[:, :, None], (len(X), level.shape[1], X.shape[2]))
    return np.concatenate([shape, level], axis=1)


def feature_columns(df, modality):
    """Feature columns for a modality: wrist, chest, combined or wrist-no<SIGNAL> ablations
    (an optional normalisation suffix such as '-subjnorm' selects the same columns)."""
    modality, _ = split_modality(modality)
    cols = [c for c in df.columns if c[:2] in ("w_", "c_")]
    if modality == "wrist":
        return [c for c in cols if c.startswith("w_")]
    if modality == "chest":
        return [c for c in cols if c.startswith("c_")]
    if modality == "combined":
        return cols
    if modality.startswith("wrist-no"):
        dropped = modality.split("wrist-no")[1]
        return [c for c in cols if c.startswith("w_") and not c.startswith(f"w_{dropped}_")]
    raise ValueError(f"unknown modality {modality}")


def channel_indices(modality):
    """Indices into the concatenated [wrist, chest] raw-signal channels for a modality."""
    modality, _ = split_modality(modality)
    nw = len(C.WRIST_CHANNELS)
    if modality == "wrist":
        return list(range(nw))
    if modality == "chest":
        return list(range(nw, nw + len(C.CHEST_CHANNELS)))
    if modality == "combined":
        return list(range(nw + len(C.CHEST_CHANNELS)))
    if modality.startswith("wrist-no"):
        dropped = set(C.WRIST_SIGNAL_GROUPS[modality.split("wrist-no")[1]])
        return [i for i, ch in enumerate(C.WRIST_CHANNELS) if ch not in dropped]
    raise ValueError(f"unknown modality {modality}")


def load_windows(subjects=C.SUBJECTS):
    Xw, Xc, y, subj, t = [], [], [], [], []
    for s in subjects:
        z = np.load(C.PROCESSED_DIR / f"S{s}_windows.npz")
        Xw.append(z["X_wrist"]); Xc.append(z["X_chest"]); y.append(z["y"])
        t.append(z["t_start"]); subj.append(np.full(len(z["y"]), s))
    return (np.concatenate(Xw), np.concatenate(Xc), np.concatenate(y),
            np.concatenate(subj), np.concatenate(t))
