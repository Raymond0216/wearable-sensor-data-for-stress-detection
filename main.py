"""SDSC6018 Health Data Analytics — Final Project, Team 18
Build predictive models from wearable sensor data for stress detection (WESAD).

Team: Leung Yam Ming (56214691), Ip Ho Man (57750461), Law Tak Hung (50679944)

Pipeline stages
  preprocess  filter / decompose / resample signals, cut 60 s windows (5 s step), extract features
  eda         exploratory data analysis figures and tables
  classical   Random Forest, XGBoost, SVM on hand-crafted features (strict 15-fold LOSO)
  deep        BiLSTM, 1D-CNN+BiLSTM, TCN, Transformer, Conv-Transformer (with / without self-supervised
              pre-training) on raw 32 Hz signals (strict 15-fold LOSO)
  evaluate    metrics, calibration, selective prediction, Wilcoxon-Holm tests, ablations, SHAP
  all         run every stage in order

Normalisation variants (results are saved under modality names such as "wrist-subjnorm")
  By default every classical model x modality, and the 1D-CNN+BiLSTM, are also run with
  per-subject z-scoring ("-subjnorm"). Use --no-subject-norm to skip.
  --norms chooses exactly which normalisations to run instead:
    default     classical: training-set scaling | deep: per-window z-score
    subjnorm    z-score within each subject (no labels)
    robustnorm  deep only: median / IQR within each subject, clipped
    hybrid      deep only: per-window shape + per-subject level channels
    trainnorm   deep only: training-subject statistics

Examples
  python main.py all
  python main.py classical --models xgb rf --tasks binary
  python main.py deep --models cnn_bilstm --modalities wrist --no-ablation
  python main.py classical --no-subject-norm
  python main.py deep --models conv_transformer --modalities wrist          # only the new model
  python main.py deep --models cnn_bilstm --norms hybrid trainnorm          # only new variants
  python main.py deep --models tcn --results-dir results_trial --epochs 30  # leave results/ untouched
  python main.py deep --models bilstm                                       # only the BiLSTM (no conv stem)
  python main.py deep --models conv_transformer --only-ablation             # only wrist-no<SIGNAL> runs
  python main.py deep --models conv_transformer --modalities wrist --seeds 3 --no-ablation --norms default
                                                # 3-seed ensemble, saved as "conv_transformer-ens3"
  python main.py deep --models conv_transformer_ssl --modalities wrist --no-ablation
                                                # Conv-Transformer with self-supervised pre-training
"""
import argparse
import copy
import warnings

from src import config as C

warnings.filterwarnings("ignore", category=UserWarning)

ALL_MODALITIES = ["wrist", "chest", "combined"]
ALL_NORMS = ["default", *C.NORM_VARIANTS]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["preprocess", "eda", "classical", "deep", "evaluate", "all"])
    p.add_argument("--tasks", nargs="+", default=list(C.TASKS), choices=list(C.TASKS))
    p.add_argument("--modalities", nargs="+", default=ALL_MODALITIES, choices=ALL_MODALITIES)
    p.add_argument("--models", nargs="+", default=None,
                   help="classical: rf xgb svm | deep: cnn_bilstm tcn transformer conv_transformer "
                        "bilstm conv_transformer_ssl")
    p.add_argument("--no-ablation", action="store_true", help="skip leave-one-wrist-signal-out runs")
    p.add_argument("--only-ablation", action="store_true",
                   help="run only the leave-one-wrist-signal-out runs of the selected models")
    p.add_argument("--seeds", type=int, default=1,
                   help="deep: train N seeds per fold and average them (saved as '<model>-ens<N>')")
    p.add_argument("--no-subject-norm", action="store_true",
                   help="skip the per-subject normalisation ('-subjnorm') runs")
    p.add_argument("--norms", nargs="+", default=None, choices=ALL_NORMS,
                   help="run exactly these normalisations (ablations only run with 'default')")
    p.add_argument("--results-dir", default=None,
                   help="write predictions / tables / figures here instead of results/")
    p.add_argument("--n-jobs", type=int, default=-1, help="parallel LOSO folds for classical models")
    p.add_argument("--preprocess-jobs", type=int, default=4, help="subjects processed in parallel")
    p.add_argument("--force", action="store_true", help="re-run preprocessing even if cached")
    p.add_argument("--epochs", type=int, default=None, help="override max training epochs (deep)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.results_dir:
        C.set_results_dir(args.results_dir)
    C.ensure_dirs()
    norms = args.norms
    if norms and args.no_subject_norm:
        norms = [n for n in norms if n != "subjnorm"]
    stages = ["preprocess", "eda", "classical", "deep", "evaluate"] if args.stage == "all" else [args.stage]

    if "preprocess" in stages:
        from src import preprocessing
        preprocessing.run(n_jobs=args.preprocess_jobs, force=args.force)

    if "eda" in stages:
        from src import eda
        eda.run()

    if "classical" in stages:
        from src import classical
        models = [m for m in (args.models or classical.GRIDS) if m in classical.GRIDS]
        ablation = () if args.no_ablation else tuple(m for m in C.ABLATION_CLASSICAL_MODELS if m in models)
        classical.run(models=models, tasks=args.tasks, modalities=args.modalities,
                      ablation_models=ablation, n_jobs=args.n_jobs,
                      subject_norm=not args.no_subject_norm, norms=norms,
                      only_ablation=args.only_ablation)

    if "deep" in stages:
        from src import deep
        models = [m for m in (args.models or deep.MODELS) if m in deep.MODELS]
        cfg = copy.deepcopy(C.DL_CONFIG)
        if args.epochs:
            cfg["max_epochs"] = args.epochs
            for override in cfg.get("model_overrides", {}).values():     # --epochs wins for every model
                override.pop("max_epochs", None)
                if "pretrain" in override:                               # ... and caps the pre-training
                    override["pretrain"]["epochs"] = min(override["pretrain"]["epochs"], args.epochs)
        sn_models = () if args.no_subject_norm else tuple(m for m in C.SUBJECT_NORM_DEEP_MODELS if m in models)
        ablation = () if args.no_ablation else tuple(m for m in C.ABLATION_DEEP_MODELS if m in models)
        deep.run(models=models, tasks=args.tasks, modalities=args.modalities,
                 ablation_models=ablation, cfg=cfg, subject_norm_models=sn_models, norms=norms,
                 n_seeds=args.seeds, only_ablation=args.only_ablation)

    if "evaluate" in stages:
        from src import report
        report.run()


if __name__ == "__main__":
    main()
