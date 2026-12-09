# Supplementary validation

The scripts and logs here were produced in an independent audit of commit `bff67ab11c7b09933bb88e39f28b9d8b123c62d4`. The data SHA-256 hashes match the later `92b9093` snapshot exactly. The later `mjd_analysis.py` changes only add a configurable profile cutoff and pass that cutoff through sensitivity; the fit, template generation and toy code used here are unchanged. The default cutoff is unchanged. The current logs are from the successful Colab rerun on commit 92b9093 with the revised notebook overlay (iminuit 2.33.0, emcee 3.1.6). They match the archived runs at report precision. See runtime_validation/ for the environment, fit audit, summary comparison and multi-seed MCMC results.

From the repository root, after installing requirements, reproduce with:

```bash
PYTHONPATH=. python supplementary/diagnose.py
PYTHONPATH=. python supplementary/paired.py
PYTHONPATH=. python supplementary/integer.py
```

The paired and integer tests use independent pseudo-experiment ensembles with fixed seeds, not additional observations of Target. Fixed-N coverage concerns a stochastic background with exactly N pre-cut signal events, not coverage for the original Poisson mean. The paired smoothing comparison assumes a smooth generating background. `diagnose.py` records both the problematic legacy deviance and the finite full-window cumulative residual. The latter tests broad spectral discrepancies, not individual sparse-bin agreement.

Round 11: see `extended_validation/README.md` for native MCMC cross-check of Bayesian sensitivity and exploratory coverage-envelope results. These do not change the primary fit.
