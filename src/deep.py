"""End-to-end deep models (BiLSTM, 1D-CNN+BiLSTM, TCN, Transformer, Conv-Transformer) on raw 32 Hz
signals, LOSO-CV.

Normalisation of the raw channels (see config.NORM_VARIANTS):
  * default modalities ('wrist', ...): per-window z-score (DL_CONFIG['window_norm']=True) or
    channel z-score with training-subject statistics (window_norm=False);
  * '-trainnorm':  channel z-score with training-subject statistics, whatever window_norm says;
  * '-subjnorm':   channel z-score within each subject (all of its windows, no labels);
  * '-robustnorm': as -subjnorm with median / IQR and clipping;
  * '-hybrid':     per-window z-scored shape + per-subject z-scored window level as extra channels.

Seed ensembles: run_experiment(..., n_seeds=N) trains N copies per fold (different seeds), averages
their probabilities and saves the run as '<model>-ens<N>'. n_seeds=1 is the plain single model.

Self-supervised pre-training: 'conv_transformer_ssl' is the Conv-Transformer whose stem and encoder
are first trained to reconstruct masked parts of the training subjects' windows (no labels), see
pretrain()."""
import copy
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn
from sklearn.metrics import f1_score

from . import config as C
from . import evaluation as E
from . import preprocessing as P

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #
def conv_block(c_in, c_out, k, pool, dropout=0.1):
    return nn.Sequential(nn.Conv1d(c_in, c_out, k, padding=k // 2), nn.BatchNorm1d(c_out),
                         nn.ReLU(), nn.MaxPool1d(pool), nn.Dropout(dropout))


class BiLSTM(nn.Module):
    """A BiLSTM without any convolution: the 1D-CNN+BiLSTM with its learned conv stem replaced by a
    fixed summary - the mean and SD of every channel in each 0.25 s segment (1920 samples -> 240
    steps at 4 Hz, the native rate of EDA / TEMP) - then a 2-layer BiLSTM and the same attention
    pooling. Comparing it with the 1D-CNN+BiLSTM shows what the conv stem contributes."""

    def __init__(self, c_in, n_classes, dropout=0.3, hidden=64, seg=8, n_layers=2):
        super().__init__()
        self.seg = seg
        self.lstm = nn.LSTM(2 * c_in, hidden, num_layers=n_layers, batch_first=True,
                            bidirectional=True, dropout=0.1)
        self.attn = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        seg = x.unfold(-1, self.seg, self.seg)                     # (batch, channels, 240, seg)
        h, _ = self.lstm(torch.cat([seg.mean(-1), seg.std(-1)], 1).transpose(1, 2))
        w = torch.softmax(self.attn(h), dim=1)
        return self.head((w * h).sum(1))


class CNNBiLSTM(nn.Module):
    """Conv layers learn local cross-channel patterns; a BiLSTM models their evolution."""

    def __init__(self, c_in, n_classes, dropout=0.3, hidden=64):
        super().__init__()
        self.cnn = nn.Sequential(conv_block(c_in, 32, 7, 4), conv_block(32, 64, 7, 4),
                                 conv_block(64, 64, 5, 2))                  # 1920 -> 60 steps
        self.lstm = nn.LSTM(64, hidden, batch_first=True, bidirectional=True)
        self.attn = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        h, _ = self.lstm(self.cnn(x).transpose(1, 2))
        w = torch.softmax(self.attn(h), dim=1)
        return self.head((w * h).sum(1))


class TemporalBlock(nn.Module):
    def __init__(self, c_in, c_out, k, dilation, dropout):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, k, padding=pad, dilation=dilation), nn.BatchNorm1d(c_out),
            nn.ReLU(), nn.Dropout(dropout),
            nn.Conv1d(c_out, c_out, k, padding=pad, dilation=dilation), nn.BatchNorm1d(c_out),
            nn.ReLU(), nn.Dropout(dropout))
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return Fnn.relu(self.net(x) + self.res(x))


class TCN(nn.Module):
    """Dilated residual convolutions; receptive field covers the full 60 s window."""

    def __init__(self, c_in, n_classes, dropout=0.3, width=64, k=5, dilations=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(c_in, width, 8, stride=4, padding=2),
                                  nn.BatchNorm1d(width), nn.ReLU())           # 1920 -> 480 steps
        self.blocks = nn.Sequential(*[TemporalBlock(width, width, k, d, 0.1) for d in dilations])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width, n_classes))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)).mean(-1))


class TransformerEncoderNet(nn.Module):
    """Conv patch embedding + Transformer encoder with a CLS token."""

    def __init__(self, c_in, n_classes, dropout=0.3, d_model=64, n_heads=4, n_layers=3, patch=16):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(c_in, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(),
                                  nn.Conv1d(32, d_model, patch, stride=patch))  # 1920 -> 120 tokens
        n_tok = C.WIN_DL // patch
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, n_tok + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def forward(self, x):
        tok = self.stem(x).transpose(1, 2)
        tok = torch.cat([self.cls.expand(len(tok), -1, -1), tok], 1) + self.pos
        return self.head(self.norm(self.encoder(tok)[:, 0]))


class ConvTransformer(nn.Module):
    """The conv stem of the 1D-CNN+BiLSTM (local patterns, 1920 samples -> 60 one-second tokens)
    followed by a small pre-norm Transformer encoder with fixed sinusoidal positions and mean
    pooling. Compared with TransformerEncoderNet it has fewer things to learn from 15 subjects:
    no learned positions, no CLS token, half as many tokens, 2 layers instead of 3."""

    patch = 32          # input samples per token (the stem pools 4 * 4 * 2)

    def __init__(self, c_in, n_classes, dropout=0.3, d_model=64, n_heads=4, n_layers=2, max_len=512):
        super().__init__()
        self.stem = nn.Sequential(conv_block(c_in, 32, 7, 4), conv_block(32, d_model, 7, 4),
                                  conv_block(d_model, d_model, 5, 2))        # 1920 -> 60 tokens
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pos", pe.unsqueeze(0))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def tokens(self, x):
        """Encoded tokens (batch, 60, d_model) - everything except pooling and the classifier."""
        tok = self.stem(x).transpose(1, 2)
        tok = tok + self.pos[:, :tok.shape[1]]
        return self.norm(self.encoder(tok))

    def forward(self, x):
        return self.head(self.tokens(x).mean(1))


# "conv_transformer_ssl" is the same network; its config adds self-supervised pre-training.
MODELS = {"cnn_bilstm": CNNBiLSTM, "tcn": TCN, "transformer": TransformerEncoderNet,
          "conv_transformer": ConvTransformer, "bilstm": BiLSTM,
          "conv_transformer_ssl": ConvTransformer}


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_logits(model, X, batch=512):
    model.eval()
    return torch.cat([model(X[i:i + batch]) for i in range(0, len(X), batch)]).float().cpu().numpy()


def augment(xb):
    """Per-channel amplitude scaling and additive Gaussian noise (in z-scored units)."""
    scale = 1 + 0.1 * torch.randn(xb.shape[0], xb.shape[1], 1, device=xb.device)
    return xb * scale + 0.05 * torch.randn_like(xb)


def _time_mask(n, n_tok, ratio, span, patch):
    """Random time masks (n, 1, n_tok * patch): blocks of `span` tokens are hidden with probability
    `ratio`, in all channels at once, so a hidden stretch must be inferred from its surroundings."""
    blocks = torch.rand(n, int(np.ceil(n_tok / span)), device=DEVICE) < ratio
    return blocks.repeat_interleave(span, 1)[:, :n_tok].repeat_interleave(patch, 1).unsqueeze(1).float()


def pretrain(model, Xtr, Xva, pcfg, cfg):
    """Self-supervised masked reconstruction. Random blocks of each window are set to zero and the
    stem + encoder, with a temporary linear decoder, learn to reconstruct the hidden samples (MSE on
    the hidden part only). Uses the windows of the fold's training subjects without their labels; the
    validation subjects only choose the best epoch. The classifier head is not touched. Returns the
    validation reconstruction error before / after (a constant-zero guess scores about 1 on
    z-scored windows)."""
    c_in, patch = Xtr.shape[1], model.patch
    n_tok = Xtr.shape[2] // patch
    decoder = nn.Linear(model.norm.normalized_shape[0], c_in * patch).to(DEVICE)
    body = [p for n, p in model.named_parameters() if not n.startswith("head.")]
    opt = torch.optim.AdamW(body + list(decoder.parameters()), lr=pcfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=pcfg["epochs"])

    def mse(x, m):
        rec = decoder(model.tokens(x * (1 - m)))                              # (batch, tokens, c_in * patch)
        rec = rec.view(len(x), n_tok, c_in, patch).permute(0, 2, 1, 3).reshape(x.shape)
        return (((rec - x) ** 2) * m).sum() / (m.sum() * c_in).clamp(min=1.0)

    @torch.no_grad()
    def val_mse():
        model.eval()
        tot = sum(mse(Xva[i:i + 512], m_va[i:i + 512]).item() * len(Xva[i:i + 512])
                  for i in range(0, len(Xva), 512))
        return tot / len(Xva)

    m_va = _time_mask(len(Xva), n_tok, pcfg["mask_ratio"], pcfg["span"], patch)   # fixed validation masks
    first = best = val_mse()
    best_state = copy.deepcopy(model.state_dict())
    for _ in range(pcfg["epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr), device=DEVICE)
        for i in range(0, len(perm), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            if len(idx) < 2:
                continue
            loss = mse(Xtr[idx], _time_mask(len(idx), n_tok, pcfg["mask_ratio"], pcfg["span"], patch))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(body, 1.0)
            opt.step()
        sched.step()
        v = val_mse()
        if v < best:
            best, best_state = v, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return {"pretrain_val_mse_start": float(first), "pretrain_val_mse": float(best)}


def train_model(name, Xtr, ytr, Xva, yva, n_classes, cfg=C.DL_CONFIG, seed=C.SEED):
    cfg = {**cfg, **cfg.get("model_overrides", {}).get(name, {})}    # per-model settings, if any
    set_seed(seed)
    model = MODELS[name](Xtr.shape[1], n_classes, dropout=cfg["dropout"]).to(DEVICE)
    if cfg.get("pretrain"):
        model.pretrain_info = pretrain(model, Xtr, Xva, cfg["pretrain"], cfg)
    if cfg.get("no_decay_norm_bias", False):
        groups = [{"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": cfg["weight_decay"]},
                  {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0}]
        opt = torch.optim.AdamW(groups, lr=cfg["lr"])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    warm, total = cfg.get("warmup_epochs", 0), cfg["max_epochs"]
    if warm:
        # linear warm-up, then cosine decay to zero at max_epochs
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda e: (e + 1) / warm if e < warm
            else 0.5 * (1 + np.cos(np.pi * (e - warm) / max(1, total - warm))))
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total)
    w = torch.tensor(E.class_weights(ytr.cpu().numpy(), n_classes), dtype=torch.float32, device=DEVICE)
    yva_np = yva.cpu().numpy()
    best_score, best_f1, best_state, best_epoch, bad = -np.inf, -1.0, None, 0, 0
    for epoch in range(cfg["max_epochs"]):
        model.train()
        perm = torch.randperm(len(Xtr), device=DEVICE)
        for i in range(0, len(perm), cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            if len(idx) < 2:
                continue
            xb = augment(Xtr[idx]) if cfg["augment"] else Xtr[idx]
            loss = Fnn.cross_entropy(model(xb), ytr[idx], weight=w,
                                     label_smoothing=cfg.get("label_smoothing", 0.0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        lv = predict_logits(model, Xva)
        f1 = f1_score(yva_np, lv.argmax(1), average="macro")
        if cfg.get("early_stop", "f1") == "loss":
            score = -Fnn.cross_entropy(torch.tensor(lv), torch.tensor(yva_np)).item()
        else:
            score = f1
        if score > best_score:
            best_score, best_f1 = score, f1
            best_state, best_epoch, bad = copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, best_f1, best_epoch


def run_experiment(name, task, modality, data, cfg=C.DL_CONFIG, n_seeds=1):
    X_all, y_lab, subj, t_start = data
    save_name = name if n_seeds == 1 else f"{name}{C.ENSEMBLE_TAG}{n_seeds}"
    X = X_all[:, P.channel_indices(modality)]          # fancy indexing -> a copy, safe to modify
    variant = P.split_modality(modality)[1]
    # The three variants below normalise with each subject's own windows (no labels) and replace
    # the window / training-set normalisation further down, which would otherwise undo them.
    if variant == "subjnorm":
        X = P.per_subject_zscore(X, subj, inplace=True)
    elif variant == "robustnorm":
        X = P.per_subject_robust_scale(X, subj)
    elif variant == "hybrid":
        X = P.hybrid_normalise(X, subj)
    subj_norm = variant in C.CALIBRATION_VARIANTS
    window_norm = cfg.get("window_norm", False) and variant != "trainnorm"
    y = P.task_labels(y_lab, task)
    n_classes = len(C.CLASS_NAMES[task])
    records, infos = [], []
    t0 = time.time()
    for test, train, val in E.loso_folds():
        tr, va, te = np.isin(subj, train), np.isin(subj, val), subj == test
        if subj_norm:
            to_t = lambda a: torch.tensor(a, dtype=torch.float32, device=DEVICE)
        elif window_norm:
            # per-window z-score: removes subject-specific offsets, uses no cross-subject statistics
            to_t = lambda a: torch.tensor((a - a.mean(2, keepdims=True)) / (a.std(2, keepdims=True) + 1e-6),
                                          dtype=torch.float32, device=DEVICE)
        else:
            # channel-wise z-score with statistics from training subjects only
            mu = X[tr].mean(axis=(0, 2), keepdims=True)
            sd = X[tr].std(axis=(0, 2), keepdims=True) + 1e-6
            to_t = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32, device=DEVICE)
        Xtr, Xva, Xte = to_t(X[tr]), to_t(X[va]), to_t(X[te])
        ytr = torch.tensor(y[tr], device=DEVICE)
        yva = torch.tensor(y[va], device=DEVICE)
        if n_seeds == 1:
            model, val_f1, epoch = train_model(name, Xtr, ytr, Xva, yva, n_classes, cfg, seed=C.SEED + test)
            logits_va, logits = predict_logits(model, Xva), predict_logits(model, Xte)
            extra = dict(getattr(model, "pretrain_info", {}))
            del model
        else:
            # seed ensemble: member 0 uses the single-model seed; average the members' probabilities
            p_va, p_te, epochs, f1_members, pre_mse = [], [], [], [], []
            for k in range(n_seeds):
                model, _, ep = train_model(name, Xtr, ytr, Xva, yva, n_classes, cfg,
                                           seed=C.SEED + test + 1000 * k)
                lv, lt = predict_logits(model, Xva), predict_logits(model, Xte)
                p_va.append(E.apply_temperature(lv, 1.0)); p_te.append(E.apply_temperature(lt, 1.0))
                epochs.append(int(ep))
                f1_members.append(float(f1_score(y[te], lt.argmax(1), average="macro")))
                if hasattr(model, "pretrain_info"):
                    pre_mse.append(model.pretrain_info["pretrain_val_mse"])
                del model
            logits_va = E.proba_to_logits(np.mean(p_va, axis=0))
            logits = E.proba_to_logits(np.mean(p_te, axis=0))
            val_f1 = f1_score(y[va], logits_va.argmax(1), average="macro")
            epoch = float(np.mean(epochs))
            extra = {"best_epoch_per_seed": epochs, "test_macro_f1_per_seed": f1_members}
            if pre_mse:
                extra["pretrain_val_mse"] = float(np.mean(pre_mse))
        temp = E.fit_temperature(logits_va, y[va])
        records.append({"subject": subj[te], "t_start": t_start[te], "y_true": y[te],
                        "proba_raw": E.apply_temperature(logits, 1.0),
                        "proba_cal": E.apply_temperature(logits, temp)})
        f1_te = f1_score(y[te], logits.argmax(1), average="macro")
        infos.append({"test": int(test), "val": [int(v) for v in val], "best_epoch": epoch,
                      "val_macro_f1": float(val_f1), "test_macro_f1": float(f1_te), "temperature": temp,
                      **extra})
        pre = f" pretrain-MSE={extra['pretrain_val_mse']:.3f}" if "pretrain_val_mse" in extra else ""
        print(f"    S{test:<2d} best_epoch={epoch:4.3g} val-F1={val_f1:.3f} test-F1={f1_te:.3f} T={temp:.2f}{pre}")
        del Xtr, Xva, Xte
        torch.cuda.empty_cache()
    preds = E.save_predictions(records, save_name, task, modality)
    with open(C.PRED_DIR / f"{save_name}__{task}__{modality}__folds.json", "w") as f:
        json.dump(infos, f, indent=1)
    pcols = [c for c in preds.columns if c.startswith("p_cal_")]
    m = E.compute_metrics(preds.y_true.values, preds[pcols].values)
    print(f"[deep] {save_name:11s} {task:6s} {modality:13s} pooled macro-F1={m['macro_f1']:.3f} "
          f"bal-acc={m['balanced_acc']:.3f} ({time.time() - t0:.0f}s)")
    return preds


def load_data(log_eda=True):
    """Concatenated [wrist, chest] windows. Skin-conductance level spans orders of magnitude
    across people, so it is log-compressed before z-scoring."""
    Xw, Xc, y, subj, t = P.load_windows()
    X = np.concatenate([Xw, Xc], axis=1)
    if log_eda:
        channels = C.WRIST_CHANNELS + C.CHEST_CHANNELS
        for name in ("EDA_tonic", "c_EDA"):
            i = channels.index(name)
            X[:, i] = np.log1p(np.clip(X[:, i], 0, None))
    return X, y, subj, t


def run(models=tuple(MODELS), tasks=C.TASKS, modalities=("wrist", "chest", "combined"),
        ablation_models=C.ABLATION_DEEP_MODELS, cfg=C.DL_CONFIG,
        subject_norm_models=C.SUBJECT_NORM_DEEP_MODELS, norms=None, n_seeds=1, only_ablation=False):
    """norms: which normalisations to run for every model, e.g. ("hybrid",) or ("default", "trainnorm").
    None keeps the standard behaviour: "default" for every model plus "subjnorm" for the models in
    subject_norm_models. Ablations belong to the default normalisation and run only when it is included.
    n_seeds > 1 trains a seed ensemble (saved as "<model>-ens<N>"); only_ablation skips everything
    except the leave-one-wrist-signal-out runs."""
    C.ensure_dirs()
    print(f"[deep] device: {DEVICE}")
    data = load_data()
    for task in tasks:
        for name in models:
            if only_ablation:
                suffixes = []
            elif norms is None:
                suffixes = [""] + ([C.SUBJECT_NORM_SUFFIX] if name in subject_norm_models else [])
            else:
                suffixes = ["" if n == "default" else f"-{n}" for n in norms]
            for suffix in suffixes:
                for modality in modalities:
                    print(f"[deep] {name} / {task} / {modality}{suffix}")
                    run_experiment(name, task, modality + suffix, data, cfg, n_seeds)
        if only_ablation or norms is None or "default" in norms:
            for name in ablation_models:
                for sig in C.WRIST_SIGNAL_GROUPS:
                    print(f"[deep] {name} / {task} / wrist-no{sig}")
                    run_experiment(name, task, f"wrist-no{sig}", data, cfg, n_seeds)
