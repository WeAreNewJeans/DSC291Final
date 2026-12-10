# Neutrinoless double-beta decay in the Majorana Demonstrator data release

A template-based analysis of the planted signal in the Target cohort using the group's midterm classifier and energy regressor. The primary inference fits the selected energy spectrum with a binned Poisson objective, finite-template penalties, and A/B calibration constraints.

## Main results

| Quantity | Result (events) |
|---|---:|
| Pre-cut NLDBD best-fit yield | 4.92 (+3.50 / −2.70) |
| Nominal one-sided 90% profile upper limit | 9.56 |
| Approximate Bayesian 90% credible upper limit | 10.55 |
| Nominal profile sensitivity (1,000 background-only toys) | 2.65 |
| Approximate Bayesian sensitivity (500 independent rounded-calibration QMC toys) | 4.56 |
| Alternative profile threshold 2.71: upper limit / sensitivity | 11.14 / 3.72 |

The nominal profile construction undercovers at several tested Poisson means. An independent model-dependent calibration gives an observed upper limit of 10.57; it is not the primary result. The approximate Bayesian posterior profiles, rather than marginalises, the bin nuisances.

## Repository layout

| Path | Purpose |
|---|---|
| `final_analysis.ipynb` | Executed main analysis and figures |
| `mjd_analysis.py` | Peak fits, energy calibration, templates, statistical inference and toys |
| `build_notebook.py` | Source for the analysis notebook |
| `data/` | Frozen midterm predictions and cohort indices |
| `midterm_model/` | Model training, inference code and saved models |
| `figures/` | Recorded figures and numerical tables |
| `supplementary/` | Statistical validation and reproduction instructions |

## Prediction provenance

`data/final_project_predictions.npy` is the evaluated midterm submission dated 2026-11-03, in original waveform order (shape `(2, 35000)`). Row 0 is the classification score, from a weighted-logit ensemble of five gradient-boosted tree models (withheld-data ROC AUC 0.971344). Row 1 is the energy in keV, from pole-zero-corrected charge times a predicted gain (withheld-data RMSE 5.12987 keV). See [midterm models](midterm_model/README.md) for model reconstruction and training. `data/final_cohort_indices.npz` selects 32,026 disjoint events across A, B, C and Target; the remaining 2,974 predictions are not in these samples.

## Analysis and reproducibility

The double-escape peak in A sets the score threshold at 0.78 (TPR 0.898); the single-escape peak in B gives FPR 0.006. A pre-cut energy calibration sets the Gaussian signal mean and width. Selected background templates are smoothed in 1950–2130 keV, and finite reference statistics outside that region enter via Barlow–Beeston-lite. The model includes selection and window acceptance, so the fitted yields are pre-cut expectations. Bias, coverage, systematic variants and the joint pass/fail fit test the inference under specified assumptions.

Run from the repository root in a compatible Python environment:

```bash
python -m pip install -r requirements.txt
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace final_analysis.ipynb
```

The analysis reads the frozen predictions; raw waveforms are not needed for the final fit. Midterm model reconstruction has separate requirements. Run in a copy if preserving the recorded outputs. The saved notebook's 18 numerical code cells and outputs are from the recorded Colab execution; the later revision changes explanatory Markdown only. The figures retain their original rounded legends. The recorded environment and execution diagnostics are in `supplementary/runtime_validation/`. See [supplementary validation](supplementary/README.md) for the remaining experiments and their reproduction commands.
