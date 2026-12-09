# Independent numerical cross-checks (not the original Minuit/emcee workflow)

The independent SciPy solver uses rounded saved calibration. Approximate Bayesian results integrate the profile-based posterior over four yields, not the full nuisance model. The common coverage cutoff is a candidate only, not the nominal result. Raw-template truth remains an undercoverage counterexample.

The round-5 coverage and sensitivity experiments were rerun in round 6 with identical seeds; all 28 saved arrays (15,500 scalar entries) match exactly in this environment. Earlier GOF, injection/smoothing and observed Bayesian checks remain prior-round evidence. The later Colab run successfully executed the original-runtime notebook and three Minuit supplementary scripts; see ../runtime_validation/. The independent pilot experiments remain separate.

From the repository root, in a compatible Python environment:

```bash
python -m pip install -r supplementary/independent/requirements-replay.txt
python supplementary/independent/run_independent.py . /path/to/new-output-directory
```

The runner copies the three round-5 scripts and their shared helper into a fresh output directory, verifies the input hashes, executes all three and checks against the saved evidence. Exact array equality is a same-environment reproducibility criterion; for a different numerical stack, inspect any differences instead of silently accepting them. The output directory must not exist. Original code/data/results are unchanged. Use `--preflight` to verify requirements, inputs and source files without executing simulations.

Other archived independent checks can be run in a separate copy of this folder with the absolute path of the baseline repository as the first argument: `validate_gof.py`, `validate_injection_smoothing.py`, `validate_bayes_qmc.py`, `validate_bayes_sampling.py`. They write results in their own directory, so preserve the evidence folder. These are not necessary for the new round-5 replay. The original Minuit-based supplementary scripts remain in the parent folder.
