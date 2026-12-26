# Execution guide

All map paths are repository-root-relative. For new calculations use a separate writable working copy. Never overwrite deposited source records. Load only trusted checkpoints.

## Read-only inspection

From the repository root:

```bash
python reproducibility/preflight.py
python reproducibility/summarize_records.py
```

The second command recomputes selected descriptive statistics directly from existing CSV, JSON and log data. No model is run.

## Original frozen-checkpoint evaluation

With the original CPU environment (see [ENVIRONMENTS.md](ENVIRONMENTS.md)), from the repository root:

```bash
python -m unittest discover -s tests -p test_release_solver.py -v
python -m release_solver.evaluate --out out/reproduction/family_evaluation.json
python -m release_solver.baseline_diagnostic --out out/reproduction/baseline_diagnostics.json
python -m release_solver.build_companion_data --out out/reproduction/companion_numerics.json
```

Choose new output filenames. Evaluation uses the deposited original unified checkpoint, explicit domain membership, 15,000 points per familiar domain and 8,000 per transfer domain. The baseline diagnostic uses the separate recovered baseline checkpoint; amplitude projection is a diagnostic only, never a correction to deployable predictions. Compare with [family evaluation](../results/release_family_evaluation.json), [baseline diagnostics](../results/release_baseline_diagnostics.json), and [companion numerics](../docs/data/companion_numerics.json). The companion displays precomputed results. Small numerical variations between environments are possible.

Optional smoke training (a new short run, not reproduction of historical accuracy):

```bash
python -m release_solver.train --smoke --device cpu --out out/reproduction/smoke_training
```

## Additional experiment routes

The optional source commands below initiate new computations. Their portable launchers have been checked statically, not independently executed end-to-end. Use archived numerical evidence when execution is not required.

Do not run scripts inside the deposited directories when they write results in place. The following instructions produce new computations and are optional.

- Full-budget: run python prepare_full_budget.py ../fresh_full_budget from this directory. It copies and verifies only the required original source, checkpoint, runner and evaluation-point array to a new directory, without copying completed seed outputs. Change into that new directory and use python series_a.py --baseline first, then optionally python series_a.py --train. The baseline writes fresh A_environment.json and A_baseline.json; training requires successful baseline evidence and creates seed_42, seed_137 and seed_2026. The runner explicitly requires an RTX 3070. Deposited histories/checkpoints are never used as writable output.
- GPU benchmark: from gpu_benchmark, run python benchmark.py --source ../full_budget/original/train_family_pinn.py --out fresh_gpu_results --extra-8000. The output directory must not already exist. See retained variant environment files and raw/summary JSON for measurement scope and failures. Other GPUs may run this benchmark but will not reproduce RTX 3070 timings.
- Four-arm comparison: from representation/four_arm, explicitly expose one RTX 3070 via CUDA_VISIBLE_DEVICES and run python train_r2.py ../../full_budget/original/train_family_pinn.py fresh_results. E1-D uses python train_e1d.py ../../full_budget/original/train_family_pinn.py fresh_results --r2-primary ../four_arm/primary from representation/e1d. Use the original four-arm results for the paired fingerprints. Full four-arm/E1-D runners explicitly require exactly one visible RTX 3070; other device models are rejected. Select a fresh output directory for each run.
- Numerical checks: copy the complete reproducibility directory into a separate working location, keeping its layout intact. From numerical_checks, run python fast.py, python diagnostics.py, python stability.py, python sensitivity.py, python paired_and_similarity.py, python prism.py or python cost.py for the corresponding checks. Several write CSV or NPZ files in place. python instrument.py A (or B/C) starts the separate CPU diagnostic training, not a reconstruction of missing original component histories. Keep the deposited package unchanged.

For full-budget repetitions and paired representation runs, analytical references guide selection/stopping, not optimization targets. GPU measurements depend on workload/hardware and include recorded OOM failures; missing timings are not imputed. Separate CPU timings and separate short-budget diagnostics must not be conflated with full-budget histories.

## Earlier historical materials

The original [v1.0.0 release](https://github.com/ahafuaej-alt/PINN-HC/tree/v1.0.0) documented the corrected CPU evaluation environment. The root requirements.txt retains that evaluation environment. Historical notebooks may contain optional dependencies (e.g. Plotly, tqdm, notebook tooling and a SiriusPhysNet sampler import in the recorded 2D notebook) not covered by the current solver environment. The exact previously executed notebook environment is not established; consult the original records and do not treat archived notebooks as the supported current solver. In particular, experiments/notebooks/run_notebook.py is a historical artifact runner: setting FORCE_RETRAIN=False does not prevent training when the expected save_k1/e4_unified.pt is missing from its notebook working directory. Use release_solver.evaluate instead for the deposited final fixed-checkpoint model. The legacy src/k1_gfeat_eval.py expects a checkpoint named e4_unified_rich.pt that is not present under that exact name in the release; no substitute checkpoint is assumed to be equivalent. The baseline diagnostic in src/k1_error_diag.py uses K1_CKPT or a local save_k1 path; for supported baseline evaluation use release_solver.baseline_diagnostic, which resolves the deposited baseline checkpoint directly.

## Full-budget physical histories and six-configuration comparison

See [the experimental records and reproducibility instructions](controlled_experiments/README.md). Verify the complete deposited runs without third-party dependencies:

```bash
python reproducibility/controlled_experiments/verify_results.py reproducibility/controlled_experiments/records
```
