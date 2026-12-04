"""Reconstruct energies (keV) from raw waveforms with the submitted v5 regressor.

    python run_energy.py --waveforms final_project_waveform.npy --out energies.npy \
        --compare ../data/final_project_predictions.npy
"""
import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_state = {}


def _init(waveforms, model):
    """Load the model once per worker."""
    sys.path.insert(0, str(ROOT))
    import torch
    from improvement_v5.native import load
    from threadpoolctl import threadpool_limits

    threadpool_limits(1)
    torch.set_num_threads(1)
    # NumPy on macOS raises spurious floating-point warnings in matmul; the features are checked to be finite.
    np.seterr(divide="ignore", over="ignore", invalid="ignore")
    _state.update(raw=np.load(waveforms, mmap_mode="r"), model=load(model))


def _predict(span):
    import torch
    from improvement_v5.candidate import transform

    t = transform(_state["raw"][span[0]:span[1]])
    with torch.inference_mode():
        energy, _ = _state["model"](*(torch.from_numpy(t[k]) for k in ["old", "X", "J", "Q"]))
    return energy.numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--waveforms", required=True, help="(n, 3800) array of raw waveforms (.npy)")
    ap.add_argument("--model", default=str(ROOT / "improvement_v5/checkpoints/energy_v5.pt"))
    ap.add_argument("--compare", help="(2, n) prediction file; compares its row 1 with the new energies")
    ap.add_argument("--out", help="write the energies to this .npy file")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 2))
    args = ap.parse_args()
    # Import here first: a worker that cannot load LightGBM would be restarted forever by the pool.
    import lightgbm, sklearn, torch  # noqa: F401, E401

    n, step = len(np.load(args.waveforms, mmap_mode="r")), 500
    spans = [(i, min(i + step, n)) for i in range(0, n, step)]
    init = (str(Path(args.waveforms).resolve()), str(Path(args.model).resolve()))
    with mp.get_context("spawn").Pool(args.workers, _init, init) as pool:
        energy = np.concatenate(pool.map(_predict, spans, chunksize=1))
    if args.out:
        np.save(args.out, energy)
    if args.compare:
        ref = np.load(args.compare)[1]
        d = np.abs(energy.astype(float) - ref)
        print(f"identical float32 energies: {np.mean(energy == ref):.4%}; median |difference| {np.median(d):.2e} keV; "
              f"above 0.1 keV: {np.mean(d > 0.1):.4%}; max {d.max():.2e} keV")


if __name__ == "__main__":
    main()
