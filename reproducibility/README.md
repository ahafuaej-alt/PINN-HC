# Numerical materials and reproducibility

This directory supplements the original PINN-HC repository. Additional scientific records remain distinct from the original frozen checkpoint and historical observations.

## Choose a reproduction route

1. Inspect recorded evidence without third-party dependencies.
2. Reevaluate deposited checkpoints using the supported solver or numerical checks.
3. Optionally repeat training or timing protocols in a fresh working directory; these generate new results.

From this directory with Python 3.11 or newer:

```bash
python preflight.py
python summarize_records.py
```

The first verifies source and package SHA-256 values, JSON/JSONL/Python structure and binary container CRCs. The second calculates selected summaries from recorded data. Neither loads models or executes a solver.

| Location | Content |
|---|---|
| [full_budget/](full_budget/) | Three independently trained checkpoints, original source/checkpoint, evaluation arrays, errors and aggregate histories. |
| [controlled_experiments/](controlled_experiments/) | Instrumented full-budget seed 42, 18 paired representation runs, exact training samples, checkpoints and component histories. |
| [gpu_benchmark/](gpu_benchmark/) | A/B/C benchmark, nine checkpoints, raw measurements, memory, OOM outcomes and derivative control. |
| [representation/](representation/) | Four-arm and E1-D programs, 15 recorded metrics, fingerprints and protocols; trained weights unavailable. |
| [numerical_checks/](numerical_checks/) | Diagnostics, reference, residual, early-time, stencil, prism, timing and sensitivity checks. |
| [within_family/](within_family/) | FEM data, reference, size transfer, similarity and heating records. |
| [Research strategy](artwork/research_strategy.png) | Explanatory Figure 1 artwork, not simulation data. |
| [Source map](RESULTS_MAP.csv) | Figure, table and prose results (repository-root-relative paths, separated by semicolons). |
| [Source hashes](SOURCE_SHA256.tsv) | Original and distributed hashes, identifying portable changes. |
| [Package inventory](PACKAGE_SHA256.tsv) | SHA-256 and exact byte counts (excluding manifest itself). |

Read the [environment guide](ENVIRONMENTS.md), [execution guide](REPRODUCE.md), [results guide](RESULTS_GUIDE.md) and [limitations](LIMITATIONS.md). See [LICENSE](LICENSE) for licensing. Raw scientific records preserve historical labels; the source map identifies their current manuscript locations.
