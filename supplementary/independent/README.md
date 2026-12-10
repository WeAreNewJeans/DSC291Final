# Independent numerical cross-checks

The independent SciPy solver uses rounded calibration parameters. The coverage pilot uses independent calibration and validation ensembles, including off-grid and alternative-background stress tests. It does not establish nuisance-uniform coverage. The approximate Bayesian sensitivity uses randomised quasi-Monte Carlo integration over the four yields, with bin nuisances profiled.

From the repository root in a compatible Python environment:

```bash
python -m pip install -r supplementary/independent/requirements-replay.txt
python supplementary/independent/run_independent.py . /path/to/new-output-directory
```

The output directory must not exist. The runner verifies input hashes, executes the three experiments in a separate directory and compares the results to the recorded arrays in `evidence/`. Exact array equality is a same-environment reproducibility criterion. With a different numerical stack, investigate differences rather than assuming exact replay. `--preflight` checks input hashes, source syntax and package versions without running simulations. `validate_gof.py` also supports a standalone independent GOF study; it provides the common numerical helper used by the replay scripts. Archived outputs preserve the original numerical provenance.
