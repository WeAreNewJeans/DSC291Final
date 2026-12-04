"""Train the five classifier models on the 10,000 labelled midterm training events.

    python train_classifier.py --data /path/to/midterm_release --out classifier_refit

--data needs train_waveform_small.npy and train_label.npy. The settings are those stored in the
submitted models. Score waveforms with the new models with run_classifier.py --models classifier_refit.

The submitted CatBoost models were trained on a GPU. This script uses the CPU, so they come out
slightly different (see README.md).
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import joblib
import numpy as np

from run_classifier import MODELS, ROOT

_state = {}


def _init(waveforms):
    # The round-8 folder must be on the path because the feature modules import `core` from it.
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "classification_optimization_round8"))
    from threadpoolctl import threadpool_limits
    import core  # noqa: F401
    threadpool_limits(1)
    np.seterr(divide="ignore", over="ignore", invalid="ignore")
    _state["raw"] = np.load(waveforms, mmap_mode="r")


def _features(span):
    """Feature views of the recorded waveforms, and of the noise-augmented copies."""
    from data import perturb, transform
    from improvement_v6.runtime import transform as views

    raw = _state["raw"][span[0]:span[1]]
    v = views(raw)
    return v["v3"], v["hgb_physical"], transform(raw), transform(perturb(raw, np.arange(*span), 1.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path, help="folder for the new models")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    args = ap.parse_args()
    import sklearn  # noqa: F401
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier

    start = time.time()
    y = np.load(args.data / "train_label.npy").astype(bool)
    spans = [(i, min(i + 200, len(y))) for i in range(0, len(y), 200)]
    waveforms = str((args.data / "train_waveform_small.npy").resolve())
    with mp.get_context("spawn").Pool(args.workers, _init, (waveforms,)) as pool:
        v3, extended, physical, augmented = (np.concatenate(p) for p in zip(*pool.map(_features, spans, chunksize=1)))
    print(f"features ready after {time.time() - start:.0f} s", flush=True)

    hgb = dict(max_iter=700, max_leaf_nodes=31, learning_rate=0.06, l2_regularization=5, early_stopping=False,
               random_state=291)
    cat = dict(depth=6, boosting_type="Plain", loss_function="Logloss", border_count=128, boost_from_average=False,
               random_seed=291, allow_writing_files=False, verbose=0)
    models = {
        "hgb": HistGradientBoostingClassifier(min_samples_leaf=20, **hgb).fit(v3, y),
        "lgbm": LGBMClassifier(n_estimators=655, num_leaves=63, learning_rate=0.035, min_child_samples=25,
                               reg_lambda=5, colsample_bytree=0.8, subsample=0.85, subsample_freq=1, random_state=291,
                               deterministic=True, force_col_wise=True, verbosity=-1, n_jobs=4).fit(v3, y),
        "cat": CatBoostClassifier(iterations=1311, learning_rate=0.05, l2_leaf_reg=6, **cat).fit(v3[:, :354], y),
        # Each event enters twice with weight 1/2: as recorded and with extra noise.
        "physical": HistGradientBoostingClassifier(min_samples_leaf=40, **hgb).fit(
            np.vstack([physical, augmented]), np.r_[y, y], sample_weight=np.full(2 * len(y), 0.5)),
        "cat_physical": CatBoostClassifier(iterations=1800, learning_rate=0.04, l2_leaf_reg=8, **cat).fit(extended, y),
    }
    for name, model in models.items():
        path = args.out / MODELS[name]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".cbm":
            model.save_model(str(path))
        else:
            joblib.dump(model, path, compress=3)
    print(f"five models written to {args.out} after {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
