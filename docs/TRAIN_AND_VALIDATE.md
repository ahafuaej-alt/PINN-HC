# Training and validation

From the repository root, install the current evaluation environment with `python -m pip install -r requirements.txt`. The supplied historical dependencies are separately retained in `requirements-historical.txt` and may require a CUDA-specific PyTorch index. The exact complete historical environments are unavailable.

## Current supported evaluation

```bash
python -m unittest discover -s tests -p test_release_solver.py -v
python -m release_solver.evaluate --out out/family_evaluation.json
python -m release_solver.baseline_diagnostic --out out/baseline_diagnostics.json
python -m release_solver.build_companion_data --out out/companion_numerics.json
```

The final checkpoint has eleven inputs, six hidden layers of width 128, four outputs, and a stored activation tensor of shape 5 × 9 (only its first four entries per layer are active). The evaluator retains its original state dictionary and uses double precision. Domain membership and descriptor estimation use physical masks. The radius and short-height transfer evaluations do not retrain or overwrite the checkpoint. Final relative error uses the unregularized reference norm; zero-norm samples require absolute errors.

## New training

```bash
python -m release_solver.train --smoke --device cpu --out out/smoke
python -m release_solver.train --device auto --out out/new_family_run
```

The smoke configuration is a functional check only. The full command uses the recorded nominal settings: 2,000 Adam iterations, 2,500 points per domain, resampling every 250 steps, LR 0.0016, cosine decay, up to 30 chunks of at most 300 L-BFGS iterations, history 100, strong Wolfe search, tolerances 10⁻¹⁶, patience 6, minimum validation improvement 10⁻⁴. Actual internal L-BFGS steps need not equal nominal caps. New training saves to a new directory. The smoke test of this supported workflow is distinct from the three completed full-budget repetitions documented in [the reproducibility materials](../reproducibility/README.md).

## Historical scripts

The files in `experiments/`, `src/`, and `verification/source_records/` preserve older workflows and may have differing defaults or known defects. Do not treat those defaults as the recorded historical protocol. Consult the configuration CSV and release-scope note. For independent numerical reference checks:

```bash
python verification/numerical_reference_checks/check_numerical_references.py --supplement . --out out/reference_fd_checks.json
```

The original cube and curved-domain notebooks, metrics and images are retained. The corrected sphere reference utility is in `release_solver/references.py`; original specialist notebooks are not rewritten. Older experimental workflows are retained as scientific records and are not established as general-purpose solvers.
