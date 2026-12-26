# Full-budget physics loss histories and paired representation comparison

This collection contains the instrumented full-budget seed-42 repetition and six matched reduced-budget configurations (three seeds, 18 runs), with the original recorded numerical files. The full-budget run reproduces one of the three independent repetitions; it is not a fourth independent seed. The source files and complete recorded results are retained unchanged, including all available model snapshots, collocation batches, component sums, individual domain errors, and execution environment.

## Inspect and verify

From the repository root, using Python 3.11 or newer:

```bash
python reproducibility/controlled_experiments/verify_results.py reproducibility/controlled_experiments/records
python -m unittest discover -s reproducibility/controlled_experiments -p test_package.py -v
```

The first command validates all scientific records against their SHA-256 manifest, checks batch identities, physical loss sums and checkpoint selection, and independently recomputes paired means and contrasts. The second runs non-training source and protocol tests. Neither command starts scientific training.

| File or directory | Scientific content |
|---|---|
| [records/full_seed42/](records/full_seed42/) | 2,000 pre-Adam-update and eight post-update measurements, 9,626 L-BFGS closure evaluations, 30 accepted block endpoints, and saved model states |
| [records/full_batches.npz](records/full_batches.npz) | Nine exact seven-domain collocation batches |
| [records/ablation_individual.csv](records/ablation_individual.csv) | Per-run errors across familiar domains, radius transfer and the reduced-height cylinder |
| [records/ablation_summary.csv](records/ablation_summary.csv) and [records/ablation_contrasts.csv](records/ablation_contrasts.csv) | Across-seed means, sample SDs and paired signed differences in percentage points |
| `records/ablation_<seed>_<configuration>/` | Each of the 18 executions: initial, retained and final checkpoints, loss history and evaluation result |
| [records/environment.json](records/environment.json) | Recorded FP64 GPU execution environment and exact source hashes |
| [records/RESULT_MANIFEST.tsv](records/RESULT_MANIFEST.tsv) | Recorded result file sizes and SHA-256 values |
| [source/](source/) | Archived trainer, exact shared validation/test arrays, baseline reference and original unified checkpoint |
| [make_loss_figure.py](make_loss_figure.py) | Figure 27 generation (Matplotlib and NumPy) |
| [figures/](figures/) | Full-budget physics-loss figure, PNG and vector PDF |

The full-budget program uses 2,500 collocation points per domain, seven domains, 2,000 Adam updates with resampling every 250 updates, and up to 30 L-BFGS blocks of 300 iterations. Each term is an equally weighted sum of domain-wise mean squared residuals. Adam observations on successive batches and L-BFGS closure trial states must not be interpreted as evaluations on the same accepted parameter states. Block 29 is retained by the prescribed validation improvement threshold.

The reduced-budget configurations retain the eleven-input, four-output representation and pair the initial common linear-layer tensors and samples for seeds 42, 137 and 2026. Each uses 384 points per domain, 300 Adam updates, resampling every 75 updates, and four L-BFGS blocks of at most 25 iterations. The descriptor channels are retained or masked; four- and nine-function adaptive mixtures have matched initial sine probability; the four-function mixture is additionally fixed; geometric-gradient normalization is compared with the raw gradient. Results are conditional on this common reduced budget, not full-budget isolated effects.

## Reproduce computations (optional)

The recorded GPU environment is Python 3.11.9, PyTorch 2.7.1+cu118, NumPy 2.4.4, SciPy 1.16.2 and NVIDIA GeForce RTX 3070. A compatible CUDA environment and sufficient resources are required for new full-budget calculations. Install the CPU/GPU dependencies in an isolated environment; see [environment guide](../ENVIRONMENTS.md). Run from this directory:

```bash
python -u run_revision.py --mode smoke
python -u run_revision.py --mode all
```

The smoke execution is only a technical check. New outputs use a separate timestamped directory and must not overwrite recorded results. The `--mode full` and `--mode ablation` options select the two experiments independently. On other GPUs, explicitly use `--allow-other-gpu` and report the changed environment; results can differ. The exact executed source is retained under its historical filename. To generate the loss figure from recorded data, run `python make_loss_figure.py` in a writable copy with Matplotlib 3.10.8 and NumPy.

The manuscript tables are available as [Table 10](../../docs/data/Table_10_controlled_comparisons.csv), [Table S13](../../docs/data/Table_S13_physics_loss_sums.csv), and [Table S14](../../docs/data/Table_S14_paired_seed_results.csv). All error means refer to the defined test groups; sample SD is expressed in percentage points. The separate cube GPU and conventional CPU workloads are documented in the existing [GPU benchmark](../gpu_benchmark/) and [numerical checks](../numerical_checks/).
