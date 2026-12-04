"""Train the v5 energy regressor on the 10,000 labelled midterm training events.

    python train_energy.py --data /path/to/midterm_release --out energy_refit.pt

--data needs train_waveform_small.npy and train_energy.npy. As in the original training, the
noise SVM is taken from improvement_v2/checkpoints/energy_v2.joblib; --refit-svm fits it again.
"""
import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, help="output model for run_energy.py --model")
    ap.add_argument("--refit-svm", action="store_true")
    args = ap.parse_args()

    import lightgbm  # noqa: F401
    import torch
    from improvement_v2.native_models import RadialBasisGate
    from improvement_v3.native_classifier import lightgbm_to_torch
    from improvement_v5.candidate import fit, transform
    from improvement_v5.experiments import NOISE
    from models import TorchTreeEnsemble

    start = time.time()
    # NumPy on macOS raises spurious floating-point warnings in matmul; the features are checked to be finite.
    np.seterr(divide="ignore", over="ignore", invalid="ignore")
    t = transform(np.load(args.data / "train_waveform_small.npy", mmap_mode="r"))
    svm = None if args.refit_svm else joblib.load(ROOT / "improvement_v2/checkpoints/energy_v2.joblib")["svm"]
    model = fit(np.load(args.data / "train_energy.npy"), t["Q"], t["X"], t["J"], t["old"], seed=291, svm=svm)
    # The trees and the SVM are exported to PyTorch for inference; nothing is trained in PyTorch.
    torch.save({"multiclass": lightgbm_to_torch(model["gate"]).payload(),
                "svm": {k: v.cpu() for k, v in RadialBasisGate.from_pipeline(model["svm"], NOISE).state_dict().items()},
                "experts": [TorchTreeEnsemble.from_sklearn(m).payload() for m in model["experts"]],
                "rare_index": int(np.argmax(model["clusters"].cluster_centers_[:, 0]))}, args.out)
    print(f"trained in {time.time() - start:.0f} s; "
          f"gain centres [keV/ADC]: {np.round(np.sort(np.exp(model['clusters'].cluster_centers_[:, 0])), 4)}")


if __name__ == "__main__":
    main()
