# Additional validation, rounds 10–11

This directory records exploratory coverage and independent Bayesian-sensitivity validation. It does not replace the nominal fit, UL or sensitivity. Run in a fresh copy to preserve archived outputs. From the repository root with the requirements installed:

```bash
python supplementary/extended_validation/verify_native_results.py
PYTHONPATH=. python supplementary/extended_validation/native_bayes_check.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python supplementary/extended_validation/envelope_coverage.py "$PWD"
python supplementary/extended_validation/audit_bayes_toys.py "$PWD"
```

The native check uses the original `mjd_analysis.py` in the repository root (verified identical to baseline 92b9093), and the 24 prespecified toy inputs in `native_bayes_toys.npz`. The uploaded actual Colab results and independently recalculated summary are saved in `native_bayes_results.json` and `native_results_audit.json`. QMC sensitivity 4.5629 is the median across 500 independent toys; the 24 native MCMC comparisons are a numerical cross-check, not a new 500-toy ensemble. The acceptance fraction and retained-chain-length diagnostics pass for all 24; the largest split-half UL difference is 0.3022 events, so no absolute convergence guarantee is claimed. The archived source audit confirms agreement on 8,000 posterior evaluations. The two-template coverage envelope remains exploratory; finite test scenarios do not demonstrate nuisance-uniform coverage and its sensitivity cost is considerable. See ROUND10_HANDOFF.md for the earlier methods and ROUND11_HANDOFF.md for the current status.
