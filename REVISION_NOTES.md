# Revision for commit 92b9093 — round 8

Overlay on the original repository; do not upload the report or private identifiers. Core `mjd_analysis.py`, predictions, cohort indices and midterm models are unchanged. The Colab original-runtime validation succeeded on 2026-12-09 with iminuit 2.33.0 and emcee 3.1.6. The notebook has real execution outputs for all 18 code cells, and all 13 PDFs and two CSVs were regenerated. All 196,108 audited notebook fits were valid. The supplemental diagnose, integer and paired logs have been replaced with the actual rerun logs; prior runs agree at reported precision. Eight short MCMC seeds give mean 90% UL 10.53 (SD 0.07); the regenerated seed-1 result is 10.55. The nominal frequentist fit/UL/sensitivity are unchanged (4.92/9.56/2.65). The independent coverage pilot is not adopted as the primary limit, and Bayesian sensitivity is from independent QMC, not full marginalization or an emcee toy ensemble. See `supplementary/runtime_validation/` for evidence.

## Round 11
The 24 prespecified native Minuit/emcee toy runs agree with QMC (paired mean difference -0.0011, RMSE 0.0708 events); all fits and autocorrelation-length checks pass. The 500-toy QMC sensitivity remains 4.56 events. See `supplementary/extended_validation/` for exact inputs, actual results, verification and exploratory two-template coverage study. The latter is not adopted. The executed notebook, core code and figures are unchanged from round 8.

## Final packaging audit
All baseline source/model/data files are retained. The final analysis notebook and figures/CSVs
are the actual Colab outputs. Only documentation has been updated in this final packaging pass.
The extra coverage investigations are archived as exploratory evidence, not adopted methods.
No report or private student IDs are included in the repository package.
