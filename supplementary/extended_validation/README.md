# Native MCMC verification of approximate Bayesian sensitivity

The 500 independent QMC toy limits are stored once in `../independent/evidence/bayes_sensitivity_samples.npz`. The native Minuit/emcee check evaluates 24 prespecified inputs in `native_bayes_toys.npz`. The archived results are `native_bayes_results.json` and `native_results_audit.json`.

From the repository root in an environment with the main requirements and the independent replay requirements installed:

```bash
python supplementary/extended_validation/verify_native_results.py
PYTHONPATH=. python supplementary/extended_validation/native_bayes_check.py
python supplementary/extended_validation/audit_bayes_toys.py "$PWD"
```

Run the second and third commands in a copy because they regenerate archived results or inputs. The third command compares the native posterior objective with the independent integrand on 8,000 parameter evaluations and reconstructs the prespecified inputs. QMC sensitivity is 4.5629 events across all 500 toys; the native check is not a separate 500-toy ensemble. Across 24 comparisons the mean paired difference is −0.0011 events (RMSE 0.0708). Finite-chain diagnostics are recorded; they do not guarantee exact convergence.
