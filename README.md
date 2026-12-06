# DSC 291 Final Project: MJD data release analysis

Search for neutrinoless double-beta decay (NLDBD) events planted in the `Target` cohort of the
Majorana Demonstrator data release. The analysis uses our midterm classifier scores and reconstructed
energies.

## Contents

| File | Purpose |
|---|---|
| `final_analysis.ipynb` | Executed analysis notebook: all eight required steps, plus validation and systematics |
| `mjd_analysis.py` | Library: peak fits, energy calibration, template likelihood, limits, toy Monte Carlo |
| `build_notebook.py` | Generates `final_analysis.ipynb` from source (keeps the notebook diff-friendly) |
| `data/final_project_predictions.npy` | Graded midterm submission (Gradescope #444612926), shape `(2, 35000)`: row 0 is the score, row 1 is energy in keV |
| `data/final_cohort_indices.npz` | Zero-based event indices of cohorts `A`, `B`, `C`, `Target` |
| `midterm_model/` | The midterm classifier and energy regressor: feature code, saved models, and scripts to train them and to recompute both prediction rows from raw waveforms |
| `figures/` | PDF figures and CSV result tables written by the notebook |

## Where the predictions come from

| Row | Content | Source | Graded midterm score |
|---|---|---|---|
| 0 | Signal score in [0, 1] | Ensemble of five gradient-boosted tree models on pulse-shape features; see [`midterm_model/`](midterm_model/README.md) | ROC AUC 0.971344 |
| 1 | Energy in keV | Pole-zero-corrected charge times a gain predicted by gradient-boosted trees; see [`midterm_model/`](midterm_model/README.md#energy-regressor-row-1) | RMSE 5.12987 keV |

## Reproduce

The analysis reads the saved predictions, so it does not need the raw waveforms or the midterm models.
`midterm_model/` has its own requirements.

```bash
pip install -r requirements.txt
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace final_analysis.ipynb
```

The full notebook runs in about 5 minutes on a laptop CPU (about 18,000 pseudo-experiments in total).

## Method in one paragraph

1. A score threshold is chosen so that the net 1592.5 keV DEP peak in A keeps 90% of its events
   (true positive rate, TPR).
2. The net 2103.5 keV SEP peak in B gives the false positive rate (FPR) at that threshold. Both rates
   come from joint pass/fail peak fits with the continuum subtracted.
3. The signal PDF at 2039 keV is a Gaussian. Its mean and width come from an energy-scale fit and a
   σ²(E) = c₀ + c₁E + c₂E² resolution fit to the ²²⁸Th calibration lines.
4. The post-cut Target spectrum is fitted with a binned Poisson likelihood. The A, B and C components
   are post-cut templates from the reference cohorts. Inside 1950–2130 keV each template is replaced
   by a smooth continuum-plus-SEP model; without this, the sparse templates bias the fit upward by
   about 0.3–0.6 events. Elsewhere the finite template statistics are handled with Barlow–Beeston-lite.
   The calibration estimates of θ_A and θ_B enter as Gaussian constraints.
5. The fit parameters are the **pre-cut** contributions θ. Each component's cut efficiency is built
   into its template.
6. The 90% upper limit is computed two ways: a one-sided profile likelihood with −2ΔlnL = 1.64
   (frequentist) and an `emcee` posterior (Bayesian). Toys check the coverage of the frequentist limit.
   For comparison, the limit is also given with the Δχ² = 2.71 threshold (a one-sided 95% limit).
7. The sensitivity is the median 90% CL upper limit over 1000 background-only pseudo-experiments,
   also given for the Δχ² = 2.71 threshold.
