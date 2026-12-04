"""Isolated Round8 writes and immutable Round7 primary baseline."""
import os
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
for key in ("TEMP", "TMP", "MPLCONFIGDIR", "JOBLIB_TEMP_FOLDER"):
    directory = OUT / "tmp" / key
    directory.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(directory)
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["LOKY_MAX_CPU_COUNT"] = "4"


def guard(event, args):
    if event == "open":
        path, mode, flags = args
        if isinstance(path, (str, bytes, os.PathLike)) and flags & (
            os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        ):
            target = Path(os.fsdecode(path)).resolve()
            if not str(target).upper().endswith("\\NUL") and not target.is_relative_to(OUT):
                raise PermissionError(f"Protected write: {target}")
    elif event in {"os.mkdir", "os.remove", "os.rmdir", "os.rename"}:
        for path in args[:2] if event == "os.rename" else args[:1]:
            if isinstance(path, (str, bytes, os.PathLike)):
                if not Path(os.fsdecode(path)).resolve().is_relative_to(OUT):
                    raise PermissionError(f"Protected mutation: {path}")


sys.addaudithook(guard)
import hashlib
import json
import numpy as np
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
threadpool_limits(4)

R5 = ROOT / "classification_optimization_round5"
BASE = ROOT / "classification_optimization_round7"
BASEFILE = BASE / "gradescope_candidate_noise_augmentation/final_project_predictions.npy"
BASESHA = "367b15891fdf71aaf584d8275cb86f56ff151f96ce38a9c9220ea7a96d36176e"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    target = Path(path)
    assert target.resolve().is_relative_to(OUT)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def folds():
    with np.load(ROOT / "improvement_v3/folds.npz", allow_pickle=False) as data:
        return [(data[f"train_{i}"], data[f"val_{i}"]) for i in range(5)]


def baseline():
    data = np.load(BASE / "experiments/noise_augmentation/oof.npz", allow_pickle=False)
    y = np.load(ROOT / "train_label.npy", allow_pickle=False).astype(int)
    assert np.array_equal(data["source_ids"], np.arange(10000))
    assert np.array_equal(data["label"], y)
    p = data["prediction"]
    assert abs(roc_auc_score(y, p) - 0.9673675440224314) < 1e-14
    return y, p, data["standalone"]


def components_oof():
    data = np.load(ROOT / "improvement_v6/baseline_oof.npz", allow_pickle=False)
    result = {k: data[k] for k in ("enriched_hgb", "lgbm", "catboost")}
    result["physical_hgb"] = baseline()[2]
    result["cat_physical"] = np.load(ROOT / "classification_optimization_round2/primary/cat_physical/oof.npy", allow_pickle=False)
    return result


def ensemble(values, physical=None):
    columns = [values["enriched_hgb"], values["lgbm"], values["catboost"],
               values["physical_hgb"] if physical is None else physical,
               np.full(len(values["enriched_hgb"]), 0.5), values["cat_physical"]]
    return expit((logit(np.clip(np.column_stack(columns), 0.001, 0.999)) *
                  np.array([0.25, 0.125, 0.125, 0.375, 0, 0.125])).sum(1))


def quality_gate(relative_noise, fit_relative_noise, amplitude, fit_amplitude):
    # Label-free thresholds estimated only on this model's fitting rows.
    n50, n90 = np.quantile(np.log(np.maximum(fit_relative_noise, 1e-8)), [0.5, 0.9])
    a10, a50 = np.quantile(np.log(np.maximum(fit_amplitude, 1e-8)), [0.1, 0.5])
    ng = np.clip((np.log(np.maximum(relative_noise, 1e-8)) - n50) / max(n90 - n50, 1e-8), 0, 1)
    ag = np.clip((a50 - np.log(np.maximum(amplitude, 1e-8))) / max(a50 - a10, 1e-8), 0, 1)
    return np.maximum(ng, ag), {"log_noise_q50_q90": [float(n50), float(n90)], "log_amplitude_q10_q50": [float(a10), float(a50)]}


def gate_from_thresholds(relative_noise, amplitude, thresholds):
    # Retain NumPy float64 scalar promotion used by np.quantile at fitting time.
    n50, n90 = np.asarray(thresholds["log_noise_q50_q90"], dtype=np.float64)
    a10, a50 = np.asarray(thresholds["log_amplitude_q10_q50"], dtype=np.float64)
    return np.maximum(np.clip((np.log(np.maximum(relative_noise, 1e-8)) - n50) / max(n90 - n50, 1e-8), 0, 1),
                      np.clip((a50 - np.log(np.maximum(amplitude, 1e-8))) / max(a50 - a10, 1e-8), 0, 1))


def auc(y, score):
    return float(roc_auc_score(y, score)) if np.unique(y).size == 2 else None
