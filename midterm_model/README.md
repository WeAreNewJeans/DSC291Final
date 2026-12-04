# Midterm models

These models produced `data/final_project_predictions.npy`, the input of the final analysis.

| Row | Model | Graded score (withheld true values) |
|---|---|---|
| 0, signal score | Ensemble of five gradient-boosted tree models | ROC AUC **0.971344** |
| 1, energy in keV | Charge × gain, with the gain from gradient-boosted trees | RMSE **5.12987 keV** |

## Setup

Use a separate Python 3.12 environment: the saved models need the pinned versions. On macOS, LightGBM also
needs OpenMP (`brew install libomp`).

```bash
pip install -r requirements.txt
```

The waveforms come with the midterm student release and are not in this repository
(`final_project_waveform.npy` is 266 MB, above GitHub's limit). Below, `RELEASE` is the folder of that release.

## Recompute the submitted predictions

```bash
python run_classifier.py --waveforms RELEASE/final_project_waveform.npy --compare ../data/final_project_predictions.npy
python run_energy.py     --waveforms RELEASE/final_project_waveform.npy --compare ../data/final_project_predictions.npy
```

Both scripts compute all features from the raw waveforms. Add `--out FILE.npy` to save the result. Each takes
less than 30 s on an Apple Silicon Mac. Compared with the submission:

- **Energies:** all 35,000 are identical.
- **Scores:** 34,996 are identical. The other four differ by at most 0.0017, and none crosses the score cut
  of 0.78.

## Train the models again

```bash
python train_energy.py     --data RELEASE --out energy_refit.pt
python train_classifier.py --data RELEASE --out classifier_refit
python run_energy.py     --waveforms RELEASE/final_project_waveform.npy --model energy_refit.pt
python run_classifier.py --waveforms RELEASE/final_project_waveform.npy --models classifier_refit
```

Training uses only the 10,000 labelled training events.

- **Energy (about 10 s):** the retrained model gives the 35,000 submitted energies exactly.
- **Classifier (about 2 min):** the retrained models give nearly the same scores (correlation 0.9997, median
  difference 0.0006, largest 0.13). At the cut of 0.78, 14 of the 3,026 Target events change side, and the number
  that pass goes from 1199 to 1201. Most of the difference comes from CatBoost: the submitted CatBoost models
  were trained on a GPU and this script uses the CPU.

`train_classifier.py` was written for this repository from the settings stored in the saved models. The final
analysis uses the submitted predictions, not retrained ones.

## Classifier (row 0)

The score is a weighted average, in logit space, of five models. Each probability is first clipped to
[0.001, 0.999].

| Component | Weight | Features | Saved model |
|---|---|---|---|
| HistGradientBoosting trained with noise augmentation | 0.375 | 1234 | `classification_optimization_round8/full_models/higher_noise.joblib` |
| HistGradientBoosting | 0.25 | 1053 | `improvement_v3/checkpoints/classifier_hgb.joblib` |
| LightGBM | 0.125 | 1053 | `improvement_v3/checkpoints/classifier_lgbm.joblib` |
| CatBoost | 0.125 | 354 | `improvement_v3/checkpoints/classifier_catboost.cbm` |
| CatBoost, extended pulse-shape features | 0.125 | 1202 | `classification_optimization_round2/candidate_generation/cat_physical_full_training.cbm` |

For the first component, every training event is used twice with weight 1/2: as recorded, and with extra
noise that follows the event's own pre-trigger spectrum. `classification_optimization_round8/comparison.json`
has the five-fold comparison of noise levels. With the chosen level, the ensemble has a cross-validated AUC
of 0.9675.

## Energy regressor (row 1)

The energy is `E = g * Q`.

1. **Charge `Q`.** The waveform is corrected for the preamplifier decay (pole-zero correction, τ = 7500 samples).
   `Q` is the mean of 33 samples centred 80 samples after the 90% rise time.
2. **Gain groups.** k-means on `log(E/Q)` of the training events finds four groups, at 0.381, 0.399, 0.409 and
   1.380 keV per ADC count. About 1% of events are in the last group.
3. **Group assignment.** A LightGBM classifier predicts the group from noise and pulse-shape features. For the rare
   high-gain group, its probability is averaged with that of a support vector machine on the noise features; the
   event goes to that group if the average is above 0.5.
4. **Gain `g`.** One HistGradientBoosting regressor per group predicts `E/Q`. The squared loss is weighted by
   `Q²`, so it equals the squared energy error.

The model is defined in `improvement_v5/candidate.py`. Inference uses its PyTorch export
(`improvement_v5/native.py`, `improvement_v5/checkpoints/energy_v5.pt`).

On the labelled test set of the midterm release the RMSE is 6.80 keV (`improvement_v5/results/test_metrics.json`).
The value in the first table is the graded score on the 35,000 submitted events.

## Feature modules

All features are computed from one waveform at a time.

| Module | Features |
|---|---|
| `explore.py` | Baseline, noise, amplitude, threshold-crossing times, aligned and coarse pulse shapes |
| `improvement_v2/features_v3.py`, `improvement_v3/features.py` | Tail noise, smoothed charge and current pulses, spectra, peak structure |
| `improvement_v4/robust_features.py` | Detrended noise covariance statistics, robust to transients |
| `improvement_v5/dsp.py` | Pole-zero correction, trapezoidal-filter charge estimates, decay-tail fit |
| `improvement_v6/features.py` | Current pulse at four smoothing scales: A/Q, quantiles, peaks, FFT and Haar energies |
| `classification_optimization_round4/`, `classification_optimization_round5/` | Sub-sample rise times and their uncertainties |

## Original development scripts

The folder names are the development stages of the midterm project. The modules import each other by these names,
so keep the layout.

These scripts are kept as a record of how the models were chosen. They **do not run from this repository**,
because they need intermediate files that are not included:

- `classification_optimization_round8/train.py` and `generate.py`: comparison of noise levels and the final fit.
- `improvement_v5/experiments.py`, `confirm.py`, `final_evaluation.py` and `release.py`: comparison of energy
  models, check on 2,000 held-out events, final fit and export.
