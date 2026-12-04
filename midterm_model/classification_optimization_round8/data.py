"""Frozen event-local features and fitting-only noise augmentation."""
from core import *
from scipy.ndimage import gaussian_filter1d
from classification_optimization_round5.features import encode as timing_encode


def original_inputs():
    from improvement_v6.models import inputs
    _, views, _, _ = inputs()
    timing = np.load(R5 / "training_features.npz", allow_pickle=False)
    return np.column_stack([views["physical"], timing["round4"], timing["uncertainty_interactions"]])


def transform(raw):
    from improvement_v6.runtime import transform as old_transform
    views = old_transform(raw)
    timing = timing_encode(raw)
    return np.column_stack([views["hgb_physical"], timing["round4"], timing["uncertainty_interactions"]])


def quality_measures(raw):
    x = np.asarray(raw, dtype=np.float64)
    base = x[:, 32:800].mean(1)
    z = x - base[:, None]
    charge = np.maximum((z + (1 - np.exp(-1 / 7500)) * (np.cumsum(z, axis=1) - z))[:, 1150:1350].mean(1), 3)
    amplitude = x[:, 1150:1350].mean(1) - base
    # Match original saved diagnostics' float32 relative noise exactly.
    return (x[:, 32:800].std(1) / charge).astype(np.float32), amplitude


def perturb(raw, source_ids, multiplier=1.0):
    storage_dtype = np.asarray(raw).dtype
    x = np.asarray(raw, dtype=np.float64)
    result = np.empty_like(x)
    line = np.arange(768, dtype=float)
    transition = np.clip((np.arange(3800) - 800) / 600, 0, 1)
    # Smoothstep avoids a discontinuity in the perturbation variance at the pulse.
    transition = transition * transition * (3 - 2 * transition)
    for i, (row, source_id) in enumerate(zip(x, source_ids)):
        rng = np.random.default_rng(np.random.SeedSequence([29701, int(source_id)]))
        pre = row[32:800].copy()
        pre -= np.polyval(np.polyfit(line, pre, 1), line)
        power = abs(np.fft.rfft(pre)) ** 2
        spectrum = np.interp(np.fft.rfftfreq(3800), np.fft.rfftfreq(768), power)
        phases = rng.uniform(0, 2 * np.pi, len(spectrum))
        coefficients = np.sqrt(spectrum) * np.exp(1j * phases)
        coefficients[0] = 0
        coefficients[-1] = coefficients[-1].real
        noise = np.fft.irfft(coefficients, n=3800)
        noise -= noise.mean()
        noise *= pre.std() / max(noise.std(), 1e-8)
        pre_hp = pre - gaussian_filter1d(pre, 6)
        tail = row[2000:2800]
        tail_hp = tail - gaussian_filter1d(tail, 6)
        ratio = np.clip(tail_hp.std() / max(pre_hp.std(), 1e-8), 0.2, 1)
        envelope = 1 + (ratio - 1) * transition
        # Pretrigger samples are100% integral ADC values. Preserve digitization
        # and original float16 storage precision rather than manufacture new
        # fractional-format features unrelated to pulse class.
        result[i] = (row + np.rint((0.25 * multiplier) * noise * envelope)).astype(storage_dtype).astype(np.float64)
    return result


def fitting_augmented(source_ids, multiplier):
    # Cache by original ID for reuse when an event is a fitting parent in another
    # fold. This function is only called with the CURRENT fold's fitting IDs.
    # No augmented validation data are passed to a model or scored.
    folder = OUT / "augmented_feature_batches" / f"noise{multiplier:g}"
    folder.mkdir(parents=True, exist_ok=True)
    raw = np.load(ROOT / "train_waveform_small.npy", mmap_mode="r", allow_pickle=False)
    wanted = set(map(int, source_ids))
    available = {}
    for path in sorted(folder.glob("batch*.npz")):
        with np.load(path, allow_pickle=False) as data:
            for source_id, row in zip(data["source_ids"], data["features"]):
                if int(source_id) in wanted:
                    available[int(source_id)] = row
    missing = np.array(sorted(wanted - set(available)), dtype=np.int64)
    batch_index = len(list(folder.glob("batch*.npz")))
    for start in range(0, len(missing), 200):
        ids = missing[start:start + 200]
        augmented = perturb(raw[ids], ids, multiplier)
        values = transform(augmented)
        assert values.shape == (len(ids), 1234) and np.isfinite(values).all()
        path = folder / f"batch{batch_index:04d}.npz"
        assert not path.exists()
        np.savez_compressed(path, source_ids=ids, features=values)
        available.update({int(k): row for k, row in zip(ids, values)})
        batch_index += 1
        if start % 1000 == 0:
            print("AUGMENTED_FITTING_FEATURES", start + len(ids), "/", len(missing), flush=True)
    result = np.stack([available[int(i)] for i in source_ids])
    assert result.shape == (len(source_ids), 1234)
    return result
