"""Score raw waveforms with the submitted classifier ensemble.

Every one of the five models is run from its checkpoint on features computed from the raw
waveforms; no cached features or cached scores are used.

    python run_classifier.py --waveforms final_project_waveform.npy --out scores.npy \
        --compare ../data/final_project_predictions.npy
"""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = {
    "hgb": "improvement_v3/checkpoints/classifier_hgb.joblib",
    "lgbm": "improvement_v3/checkpoints/classifier_lgbm.joblib",
    "cat": "improvement_v3/checkpoints/classifier_catboost.cbm",
    "physical": "classification_optimization_round8/full_models/higher_noise.joblib",
    "cat_physical": "classification_optimization_round2/candidate_generation/cat_physical_full_training.cbm",
}
_state = {}


def _init(waveforms, folder):
    """Load the models once per worker. The feature modules import `core` from the round-8 folder."""
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "classification_optimization_round8"))
    import core
    import joblib
    from catboost import CatBoostClassifier
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)

    # NumPy on macOS raises spurious floating-point warnings in matmul; the features are checked to be finite.
    np.seterr(divide="ignore", over="ignore", invalid="ignore")

    def load(path):
        if path.suffix == ".cbm":
            model = CatBoostClassifier()
            model.load_model(str(path))
            return model
        return joblib.load(path)

    _state.update(raw=np.load(waveforms, mmap_mode="r"), ensemble=core.ensemble,
                  **{name: load(Path(folder) / path) for name, path in MODELS.items()})


def _score(span):
    from classification_optimization_round5.features import encode as timing_encode
    from improvement_v6.runtime import transform

    raw = _state["raw"][span[0]:span[1]]
    views, timing = transform(raw), timing_encode(raw)
    physical = np.column_stack([views["hgb_physical"], timing["round4"], timing["uncertainty_interactions"]])
    p = {"enriched_hgb": _state["hgb"].predict_proba(views["v3"])[:, 1],
         "lgbm": _state["lgbm"].predict_proba(views["v3"], num_threads=1)[:, 1],
         "catboost": _state["cat"].predict_proba(views["v3"][:, :354], thread_count=1)[:, 1],
         "physical_hgb": _state["physical"].predict_proba(physical)[:, 1],
         "cat_physical": _state["cat_physical"].predict_proba(views["hgb_physical"], thread_count=1)[:, 1]}
    return _state["ensemble"](p).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--waveforms", required=True, help="(n, 3800) array of raw waveforms (.npy)")
    ap.add_argument("--models", default=str(ROOT), help="folder with the models (default: the submitted ones)")
    ap.add_argument("--compare", help="(2, n) prediction file; compares its row 0 with the new scores")
    ap.add_argument("--out", help="write the scores to this .npy file")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    args = ap.parse_args()

    # Import here first: a worker that cannot load LightGBM would be restarted forever by the pool.
    import catboost, lightgbm, sklearn  # noqa: F401

    n, step = len(np.load(args.waveforms, mmap_mode="r")), 500
    spans = [(i, min(i + step, n)) for i in range(0, n, step)]
    init = (str(Path(args.waveforms).resolve()), str(Path(args.models).resolve()))
    with mp.get_context("spawn").Pool(args.workers, _init, init) as pool:
        parts = []
        for part in pool.imap(_score, spans):
            parts.append(part)
            print(f"\r{sum(map(len, parts))}/{n}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    score = np.concatenate(parts)
    if args.out:
        np.save(args.out, score)
    if args.compare:
        ref = np.load(args.compare)[0]
        d = np.abs(score - ref)
        print(f"identical float32 scores: {np.mean(score == ref):.4%}; median |difference| {np.median(d):.2e}; "
              f"max {d.max():.2e}; correlation {np.corrcoef(score, ref)[0, 1]:.5f}")


if __name__ == "__main__":
    main()
