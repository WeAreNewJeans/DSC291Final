"""Matched duplicated-view HGB controls; no validation augmentation."""
from core import *
from data import original_inputs, fitting_augmented
import argparse
import joblib
import time
from sklearn.ensemble import HistGradientBoostingClassifier

CONFIG = {"zero_noise": 0.0, "half_noise": 0.5, "higher_noise": 1.5}


def estimator():
    return HistGradientBoostingClassifier(**read_json(BASE / "experiments/noise_augmentation/parameters.json"))


def run(name):
    assert (OUT / "round7_reproduction.json").exists()
    if name != "zero_noise":
        assert read_json(OUT / "sensitivity_decision.json")["proceed"]
        assert read_json(OUT / "physical_checks.json")["all_checks_passed"]
    multiplier = CONFIG[name]
    y, old, _ = baseline(); X = original_inputs(); comp = components_oof()
    quality = np.load(BASE / "quality_training.npz", allow_pickle=False)["quality_oof"]
    output = np.full(len(y), np.nan); standalone = output.copy(); records = []
    folder = OUT / "experiments" / name; folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "parameters.json", estimator().get_params())
    for i, (fit, val) in enumerate(folds()):
        target = folder / f"fold{i}.npz"; checkpoint = folder / f"fold{i}.joblib"
        if target.exists():
            saved = np.load(target, allow_pickle=False)
            assert np.array_equal(saved["fit_source_ids"], fit) and np.array_equal(saved["source_ids"], val)
            p = saved["standalone"]; record = read_json(folder / f"fold{i}_metrics.json")
        else:
            started = time.time(); assert not checkpoint.exists()
            augmented = X[fit] if multiplier == 0 else fitting_augmented(fit, multiplier)
            features = np.vstack([X[fit], augmented]); labels = np.r_[y[fit], y[fit]]
            weights = np.full(len(labels), 0.5); parents = np.r_[fit, fit]
            assert features.shape == (16000, 1234) and np.intersect1d(parents, val).size == 0
            model = estimator()
            print("FIT", name, i, features.shape, "weight_sum", float(weights.sum()), flush=True)
            model.fit(features, labels, sample_weight=weights)
            p = model.predict_proba(X[val])[:, 1]
            joblib.dump(model, checkpoint, compress=3)
            assert np.array_equal(p, joblib.load(checkpoint).predict_proba(X[val])[:, 1])
            np.savez_compressed(target, source_ids=val, fit_source_ids=fit, fit_parent_ids=parents,
                                standalone=p, sample_weight=weights)
            combined = ensemble({k: v[val] for k, v in comp.items()}, p)
            record = {"fold": i, "round7_auc": auc(y[val], old[val]), "candidate_auc": auc(y[val], combined),
                      "gain": auc(y[val], combined) - auc(y[val], old[val]), "seconds": time.time()-started,
                      "standalone_auc": auc(y[val], p)}
            write_json(folder / f"fold{i}_metrics.json", record)
        combined = ensemble({k: v[val] for k, v in comp.items()}, p)
        assert record["candidate_auc"] == auc(y[val], combined)
        output[val] = combined; standalone[val] = p; records.append(record)
        print("FOLD_RESULT", name, json.dumps(record), flush=True)
    assert np.isfinite(output).all()
    np.savez_compressed(folder / "oof.npz", source_ids=np.arange(len(y)), label=y, prediction=output,
                        baseline=old, standalone=standalone, quality=quality)
    result = {"name": name, "noise_multiplier": multiplier, "round7_oof_auc": auc(y, old),
              "candidate_oof_auc": auc(y, output), "gain": auc(y, output)-auc(y, old),
              "positive_folds": sum(r["gain"]>0 for r in records), "folds": records,
              "new_model_fits": 5, "supplied_test_or_hidden_labels_used": False}
    write_json(folder / "summary.json", result)
    print("SUMMARY", json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("name", choices=[*CONFIG, "sensitivity"])
    argument = parser.parse_args().name
    for name in ["half_noise", "higher_noise"] if argument == "sensitivity" else [argument]:
        run(name)
