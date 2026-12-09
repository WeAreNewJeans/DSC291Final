# DSC 291 Final Project: MJD data release analysis

Search for neutrinoless double-beta decay (NLDBD) events planted in the `Target` cohort of the
Majorana Demonstrator data release. The analysis uses our midterm classifier scores and reconstructed
energies.

## Contents

| File | Purpose |
|---|---|
| `final_analysis.ipynb` | Analysis notebook: all eight required steps, plus validation and systematics; all 18 code cells executed in the Colab validation run |
| `mjd_analysis.py` | Library: peak fits, energy calibration, template likelihood, limits, toy Monte Carlo |
| `build_notebook.py` | Generates `final_analysis.ipynb` from source (keeps the notebook diff-friendly) |
| `data/final_project_predictions.npy` | Graded midterm submission (Gradescope #444612926), shape `(2, 35000)`: row 0 is the score, row 1 is energy in keV |
| `data/final_cohort_indices.npz` | Zero-based event indices of cohorts `A`, `B`, `C`, `Target` |
| `midterm_model/` | The midterm classifier and energy regressor: feature code, saved models, and scripts to train them and to recompute both prediction rows from raw waveforms |
| `supplementary/` | Independent validation scripts, reproduced run logs and provenance |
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

Runtime depends on the CPU and numerical-library versions. The recorded Colab environment and execution logs are in `supplementary/runtime_validation/`. Rebuilding and executing the notebook replaces its saved outputs; work in a copy to preserve the recorded run.

## Method in one paragraph

1. A score threshold is chosen so that the net 1592.5 keV DEP peak in A keeps 90% of its events
   (true positive rate, TPR).
2. The net 2103.5 keV SEP peak in B gives the false positive rate (FPR) at that threshold. Both rates
   come from joint pass/fail peak fits with the continuum subtracted.
3. The signal PDF at 2039 keV is a Gaussian. Its mean and width come from an energy-scale fit and a
   σ²(E) = c₀ + c₁E + c₂E² resolution fit to the ²²⁸Th calibration lines.
4. The post-cut Target spectrum is fitted with a binned Poisson likelihood. The A, B and C components
   are post-cut templates from the reference cohorts. Inside 1950–2130 keV each template is replaced
   by a smooth continuum-plus-SEP model; paired tests under a smooth generating model show a
   positive raw-minus-smooth yield shift. Elsewhere the finite template statistics are handled with Barlow–Beeston-lite.
   The calibration estimates of θ_A and θ_B enter as Gaussian constraints.
5. The fit parameters are the **pre-cut** contributions θ. Each component's cut efficiency is built
   into its template.
6. The 90% upper limit is computed two ways: a one-sided profile likelihood with −2ΔlnL = 1.64
   (frequentist) and an approximate `emcee` posterior using the profiled likelihood (Bayesian). Toys check the coverage of the frequentist limit.
   For comparison, the limit is also given with the Δχ² = 2.71 threshold (asymptotically a one-sided 95% limit).
7. The sensitivity is the median 90% CL upper limit over 1000 background-only pseudo-experiments,
   also given for the Δχ² = 2.71 threshold.

## Supplementary validation

See `supplementary/README.md` for reproducible GOF, paired smoothing and fixed-multiplicity injection scripts and archived logs. The original masked deviance is replaced by an all-bin cumulative residual in the notebook; the main fit and frequentist limit are unchanged; the regenerated approximate Bayesian limit is 10.55. Analysis variants are reported separately, not combined into a Gaussian total systematic error.

Round-5 independent coverage calibration, stress tests and approximate Bayesian sensitivity are in `supplementary/independent/`. See its README for a separate reproduction command and the exact scope of these pilot results. The core likelihood and nominal frequentist limit remain unchanged; the pilot cutoff is not adopted.

## Executed validation (2026-12-09)

The checked-in notebook and figures/CSV are from the actual Colab run (see `supplementary/runtime_validation/`). All 196,108 audited notebook fits were valid; the three supplementary experiments ran successfully. The Bayesian UL is 10.55 (seed 1), versus 10.68 in the baseline; eight independent seeds give mean 10.53 and SD 0.07. This is finite-chain variation consistent with independent integration, not a change of likelihood. The coverage pilot and approximate Bayesian sensitivity remain separately labeled independent numerical cross-checks.

## Final reported results

| Quantity (events unless specified) | Value |
|---|---:|
| Fitted pre-cut NLDBD yield | 4.92 (+3.50 / -2.70) |
| Nominal one-sided 90% profile upper limit | 9.56 |
| Approximate Bayesian 90% credible upper limit | 10.55 |
| Nominal profile sensitivity | 2.65 |
| Approximate Bayesian sensitivity, independent QMC | 4.56 |
| Alternative profile cutoff 2.71: observed limit / sensitivity | 11.14 / 3.72 |

The nominal profile procedure undercovers in some Poisson toy scenarios. The independently
calibrated profile limit of 10.57 is a model-dependent diagnostic, not the primary result.
The approximate Bayesian sensitivity is the median of 500 QMC toy limits, cross-checked on
24 prespecified datasets with native Minuit/emcee. The additional coverage studies are
exploratory and do not replace the main analysis. See `supplementary/extended_validation/`
and `supplementary/exploratory_coverage/`.
