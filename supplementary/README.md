# Statistical validation

The primary notebook includes Poisson injections, nominal coverage, background-only sensitivity and systematic variations. The additional analyses below use the same frozen predictions and cohort indices. They do not change the primary fit.

| Analysis | Code and evidence |
|---|---|
| Full-window cumulative residual and legacy deviance diagnostic | `diagnose.py`, `diagnose.log` |
| Paired smoothing comparison under common smooth truth | `paired.py`, `paired.log` |
| Fixed-multiplicity and Poisson injection comparison | `integer.py`, `integer.log` |
| Independent coverage calibration and Bayesian QMC sensitivity | `independent/` |
| Native MCMC check on 24 prespecified QMC toy inputs | `extended_validation/` |
| Original-runtime execution, fit validity and multi-seed results | `runtime_validation/` |

From the repository root after installing the main requirements:

```bash
PYTHONPATH=. python supplementary/diagnose.py
PYTHONPATH=. python supplementary/paired.py
PYTHONPATH=. python supplementary/integer.py
PYTHONPATH=. python supplementary/runtime_validation/original_multiseed.py
```

The paired test compares two fits to common simulated data under smooth truth; its result is not a universal bias claim. Fixed-multiplicity coverage uses a one-sided profile test at a fixed integer N, not coverage for a Poisson mean. The cumulative residual tests broad agreement, not every sparse bin. Runtime validation used iminuit 2.33.0 and emcee 3.1.6; the archived fit audit records 196,108 valid fits, no nonfinite costs or exceptions. Input and core-code hashes are verified by the independent replay script.
