"""SDSC6018 Health Data Analytics — Final Project, Team 18
Build predictive models from wearable sensor data for stress detection (WESAD).

Team: Leung Yam Ming (56214691), Ip Ho Man (57750461), Law Tak Hung (50679944)

Pipeline stages
  preprocess  filter / decompose / resample signals, cut 60 s windows (5 s step), extract features
  eda         exploratory data analysis figures and tables
  classical   Random Forest, XGBoost, SVM on hand-crafted features (strict 15-fold LOSO)
  deep        1D-CNN+BiLSTM, TCN, Transformer on raw 32 Hz signals (strict 15-fold LOSO)
  evaluate    metrics, calibration, selective prediction, Wilcoxon-Holm tests, ablations, SHAP
  all         run every stage in order

Per-subject normalisation
  By default every classical model x modality, and the 1D-CNN+BiLSTM, are also run with
  per-subject z-scoring (modality names ending in "-subjnorm"). Use --no-subject-norm to skip.

Examples
  python main.py all
  python main.py classical --models xgb rf --tasks binary
  python main.py deep --models cnn_bilstm --modalities wrist --no-ablation
  python main.py classical --no-subject-norm
"""
import argparse
import warnings

from src import config as C

warnings.filterwarnings("ignore", category=UserWarning)

ALL_MODALITIES = ["wrist", "chest", "combined"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["preprocess", "eda", "classical", "deep", "evaluate", "all"])
    p.add_argument("--tasks", nargs="+", default=list(C.TASKS), choices=list(C.TASKS))
    p.add_argument("--modalities", nargs="+", default=ALL_MODALITIES, choices=ALL_MODALITIES)
    p.add_argument("--models", nargs="+", default=None,
                   help="classical: rf xgb svm | deep: cnn_bilstm tcn transformer")
    p.add_argument("--no-ablation", action="store_true", help="skip leave-one-wrist-signal-out runs")
    p.add_argument("--no-subject-norm", action="store_true",
                   help="skip the per-subject normalisation ('-subjnorm') runs")
    p.add_argument("--n-jobs", type=int, default=-1, help="parallel LOSO folds for classical models")
    p.add_argument("--preprocess-jobs", type=int, default=4, help="subjects processed in parallel")
    p.add_argument("--force", action="store_true", help="re-run preprocessing even if cached")
    p.add_argument("--epochs", type=int, default=None, help="override max training epochs (deep)")
    return p.parse_args()


def main():
    args = parse_args()
    C.ensure_dirs()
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
        classical.run(models=models, tasks=args.tasks, modalities=args.modalities,
                      ablation_models=() if args.no_ablation else ("xgb",), n_jobs=args.n_jobs,
                      subject_norm=not args.no_subject_norm)

    if "deep" in stages:
        from src import deep
        models = [m for m in (args.models or deep.MODELS) if m in deep.MODELS]
        cfg = dict(C.DL_CONFIG)
        if args.epochs:
            cfg["max_epochs"] = args.epochs
        sn_models = () if args.no_subject_norm else tuple(m for m in C.SUBJECT_NORM_DEEP_MODELS if m in models)
        deep.run(models=models, tasks=args.tasks, modalities=args.modalities,
                 ablation_models=() if args.no_ablation else ("cnn_bilstm",), cfg=cfg,
                 subject_norm_models=sn_models)

    if "evaluate" in stages:
        from src import report
        report.run()


if __name__ == "__main__":
    main()
