"""Hand-crafted per-window features (after Schmidt et al., 2018) for the classical baselines."""
import numpy as np
from scipy import signal as sps
from scipy.integrate import trapezoid


def _slope(x, fs):
    if len(x) < 2:
        return np.nan
    t = np.arange(len(x)) / fs
    return np.polyfit(t, x, 1)[0]


def _dominant_freq(x, fs, fmin=0.0, fmax=None):
    if len(x) < 8:
        return np.nan
    f, p = sps.welch(x - np.mean(x), fs=fs, nperseg=min(len(x), 256 if fs < 100 else 1024))
    mask = (f >= fmin) & (f <= (fmax or fs / 2))
    return f[mask][np.argmax(p[mask])] if mask.any() else np.nan


def stat_features(x, fs, p):
    x = np.asarray(x, float)
    return {
        f"{p}_mean": x.mean(), f"{p}_std": x.std(), f"{p}_min": x.min(), f"{p}_max": x.max(),
        f"{p}_range": np.ptp(x), f"{p}_slope": _slope(x, fs),
    }


def acc_features(acc, fs, p):
    out = {}
    for i, ax in enumerate("xyz"):
        a = acc[:, i]
        out[f"{p}_{ax}_mean"] = a.mean()
        out[f"{p}_{ax}_std"] = a.std()
        out[f"{p}_{ax}_absint"] = np.abs(a).mean()
    mag = np.linalg.norm(acc, axis=1)
    out[f"{p}_mag_mean"] = mag.mean()
    out[f"{p}_mag_std"] = mag.std()
    out[f"{p}_mag_max"] = mag.max()
    out[f"{p}_mag_peakfreq"] = _dominant_freq(mag, fs, 0.1)
    return out


def bvp_features(bvp, p):
    x = np.asarray(bvp, float)
    return {f"{p}_mean": x.mean(), f"{p}_std": x.std(), f"{p}_min": x.min(), f"{p}_max": x.max()}


def hrv_features(peak_times, p, min_beats=10):
    """Heart-rate / HRV features from beat times (s) within one window."""
    keys = ["HR_mean", "HR_std", "HR_min", "HR_max", "IBI_mean", "SDNN", "RMSSD", "pNN50",
            "LF", "HF", "LF_HF", "n_beats"]
    out = {f"{p}_{k}": np.nan for k in keys}
    peak_times = np.asarray(peak_times, float)
    if len(peak_times) < min_beats:
        out[f"{p}_n_beats"] = len(peak_times)
        return out
    ibi = np.diff(peak_times)
    t_ibi = peak_times[1:]
    ok = (ibi > 0.3) & (ibi < 2.0)
    ibi, t_ibi = ibi[ok], t_ibi[ok]
    if len(ibi) >= 3:
        med = np.median(ibi)
        ok = np.abs(ibi - med) < 0.3 * med
        ibi, t_ibi = ibi[ok], t_ibi[ok]
    if len(ibi) < min_beats - 1:
        out[f"{p}_n_beats"] = len(ibi)
        return out
    hr = 60.0 / ibi
    d = np.diff(ibi)
    out.update({
        f"{p}_HR_mean": hr.mean(), f"{p}_HR_std": hr.std(), f"{p}_HR_min": hr.min(),
        f"{p}_HR_max": hr.max(), f"{p}_IBI_mean": ibi.mean(), f"{p}_SDNN": ibi.std(),
        f"{p}_RMSSD": np.sqrt(np.mean(d ** 2)), f"{p}_pNN50": np.mean(np.abs(d) > 0.05),
        f"{p}_n_beats": len(ibi) + 1,
    })
    # Frequency-domain HRV on the IBI series interpolated at 4 Hz
    fs_i = 4.0
    t_grid = np.arange(t_ibi[0], t_ibi[-1], 1 / fs_i)
    if len(t_grid) > 32:
        ibi_i = np.interp(t_grid, t_ibi, ibi)
        f, pw = sps.welch(ibi_i - ibi_i.mean(), fs=fs_i, nperseg=min(len(ibi_i), 128))
        lf = trapezoid(pw[(f >= 0.04) & (f < 0.15)], f[(f >= 0.04) & (f < 0.15)])
        hf = trapezoid(pw[(f >= 0.15) & (f < 0.4)], f[(f >= 0.15) & (f < 0.4)])
        out[f"{p}_LF"], out[f"{p}_HF"] = lf, hf
        out[f"{p}_LF_HF"] = lf / hf if hf > 0 else np.nan
    return out


def eda_features(eda, tonic, phasic, fs, p, scr_min_amp=0.01):
    out = stat_features(eda, fs, p)
    out[f"{p}_SCL_mean"] = np.mean(tonic)
    out[f"{p}_SCL_std"] = np.std(tonic)
    out[f"{p}_SCL_slope"] = _slope(tonic, fs)
    out[f"{p}_SCR_std"] = np.std(phasic)
    peaks, prop = sps.find_peaks(phasic, prominence=scr_min_amp, distance=max(int(fs), 1))
    amps = prop["prominences"] if len(peaks) else np.array([])
    out[f"{p}_SCR_count"] = len(peaks)
    out[f"{p}_SCR_amp_mean"] = amps.mean() if len(amps) else 0.0
    out[f"{p}_SCR_amp_sum"] = amps.sum() if len(amps) else 0.0
    out[f"{p}_SCR_auc"] = np.clip(phasic, 0, None).sum() / fs
    return out


def temp_features(temp, fs, p):
    return stat_features(temp, fs, p)


def emg_features(emg, fs, p):
    a = np.abs(emg)
    f, pw = sps.welch(emg, fs=fs, nperseg=1024)
    cum = np.cumsum(pw)
    return {
        f"{p}_mean_abs": a.mean(), f"{p}_std": np.std(emg), f"{p}_rms": np.sqrt(np.mean(emg ** 2)),
        f"{p}_p50_abs": np.percentile(a, 50), f"{p}_p90_abs": np.percentile(a, 90),
        f"{p}_median_freq": f[np.searchsorted(cum, cum[-1] / 2)],
    }


def resp_features(resp, fs, p):
    out = {f"{p}_std": np.std(resp), f"{p}_peakfreq": _dominant_freq(resp, fs, 0.1, 0.7)}
    peaks, _ = sps.find_peaks(resp, distance=int(1.5 * fs), prominence=0.3 * np.std(resp))
    troughs, _ = sps.find_peaks(-resp, distance=int(1.5 * fs), prominence=0.3 * np.std(resp))
    if len(peaks) >= 3:
        br = np.diff(peaks) / fs
        out[f"{p}_rate"] = 60.0 / br.mean()
        out[f"{p}_interval_std"] = br.std()
    else:
        out[f"{p}_rate"] = out[f"{p}_interval_std"] = np.nan
    if len(peaks) and len(troughs):
        out[f"{p}_amp"] = resp[peaks].mean() - resp[troughs].mean()
    else:
        out[f"{p}_amp"] = np.nan
    return out
