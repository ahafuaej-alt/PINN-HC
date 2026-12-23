# Historical computational source map

For the final manuscript use [the complete result-to-source map](reproducibility/RESULTS_MAP.csv) and [results guide](reproducibility/RESULTS_GUIDE.md). The following earlier mapping retains the original figure and table numbering.

Original archive filenames are retained and may use older numbering. The earlier gallery used 26 figure numbers; final artwork follows the numbering in the current source map. Historical records, digitized values and fixed-checkpoint evaluations are distinct.

| Table | Source | Status |
|---|---|---|
| 1–3 | Manuscript formulation and method summary; S01/S02 tables | Descriptive |
| 4 | `experiments/notebooks/classic_2d_executed.ipynb`, `results/historical_table4/table4_notebook_evidence.json` | Recorded; weights unavailable |
| 5 | `results/model_final.pt`, `results/metrics_final.json` | Checkpoint verification |
| 6 | Cube as Table 5; `experiments/notebooks/cylinder_sphere_executed.ipynb`, `results/historical_table6/table6_notebook_evidence.json` | Curved-domain values recorded |
| 7 | `weights/e4_unified_spectral_gwn.pt`, `release_solver/evaluate.py`, `results/release_family_evaluation.json` | Fixed checkpoint reevaluated |
| 8 | `verification/recompute_table8.py`, `results/table8_eigenvalues.json`; printed 24³/44³/64³ values in website table | 44³ recorded computation; 24³/64³ manuscript values; ellipsoid no independent reference |

| Historical figure | Historical gallery artwork | Evidence category | Historical source match (if byte-identical) |
|---|---|---|---|
| 1 | [`assets/figures/figure-01.png`](docs/assets/figures/figure-01.png) | Analytical setup | figures/out/figure01.png |
| 2 | [`assets/figures/figure-02.png`](docs/assets/figures/figure-02.png) | Schematic | figures/out/figure02.png |
| 3 | [`assets/figures/figure-03.png`](docs/assets/figures/figure-03.png) | Analytical operation-count estimate, not timing | figures/out/figure03.png |
| 4 | [`assets/figures/figure-04.png`](docs/assets/figures/figure-04.png) | Historical image; digitized values, no matched-budget claim | verification/source_records/ablation_comparisons/manuscript_figures/figure04.png |
| 5 | [`assets/figures/figure-05.png`](docs/assets/figures/figure-05.png) | Historical image; digitized values | verification/source_records/ablation_comparisons/manuscript_figures/figure05.png |
| 6 | [`assets/figures/figure-06.png`](docs/assets/figures/figure-06.png) | Historical image; digitized values | verification/source_records/ablation_comparisons/manuscript_figures/figure06.png |
| 7 | [`assets/figures/figure-07.png`](docs/assets/figures/figure-07.png) | Historical image; digitized values | verification/source_records/ablation_comparisons/manuscript_figures/figure07.png |
| 8 | [`assets/figures/figure-08.png`](docs/assets/figures/figure-08.png) | Recorded run, independent initializations and unequal budgets | verification/source_records/ablation_comparisons/manuscript_figures/figure08.png |
| 9 | [`assets/figures/figure-09.png`](docs/assets/figures/figure-09.png) | Historical image; digitized values, no matched-budget claim | verification/source_records/ablation_comparisons/manuscript_figures/figure09.png |
| 10 | [`assets/figures/figure-10.png`](docs/assets/figures/figure-10.png) | Analytical setup | figures/out/figure10.png |
| 11 | [`assets/figures/figure-11.png`](docs/assets/figures/figure-11.png) | Schematic; raw scalar output Nθ | Updated artwork / distinct byte encoding; see crosswalk |
| 12 | [`assets/figures/figure-12.png`](docs/assets/figures/figure-12.png) | Illustrative sampling, not actual training sample | figures/out/figure12.png |
| 13 | [`assets/figures/figure-13.png`](docs/assets/figures/figure-13.png) | Illustrative sampling | figures/out/figure13.png |
| 14 | [`assets/figures/figure-14.png`](docs/assets/figures/figure-14.png) | Final checkpoint profile; percentiles | figures/out/figure15.png |
| 15 | [`assets/figures/figure-15.png`](docs/assets/figures/figure-15.png) | Final checkpoint; endpoint-normalized means | Updated artwork / distinct byte encoding; see crosswalk |
| 16 | [`assets/figures/figure-16.png`](docs/assets/figures/figure-16.png) | Computational workflow schematic | Updated artwork / distinct byte encoding; see crosswalk |
| 17 | [`assets/figures/figure-17.png`](docs/assets/figures/figure-17.png) | Archived FEM data | Updated artwork / distinct byte encoding; see crosswalk |
| 18 | [`assets/figures/figure-18.png`](docs/assets/figures/figure-18.png) | Historical artwork, label-only correction to FEM | Updated artwork / distinct byte encoding; see crosswalk |
| 19 | [`assets/figures/figure-19.png`](docs/assets/figures/figure-19.png) | Recorded series errors and digitized FDM curve | Updated artwork / distinct byte encoding; see crosswalk |
| 20 | [`assets/figures/figure-20.png`](docs/assets/figures/figure-20.png) | Fixed cube checkpoint and analytical series | figures/out/figure21.png |
| 21 | [`assets/figures/figure-21.png`](docs/assets/figures/figure-21.png) | Recorded specialist panels; weights unavailable | figures/static/figure22.png |
| 22 | [`assets/figures/figure-22.png`](docs/assets/figures/figure-22.png) | Recorded specialist panels and digitized curves | figures/out/figure23.png |
| 23 | [`assets/figures/figure-23.png`](docs/assets/figures/figure-23.png) | Final checkpoint; slice-specific errors | figures/out/figure24.png |
| 24 | [`assets/figures/figure-24.png`](docs/assets/figures/figure-24.png) | Final checkpoint; radius transfer only | figures/out/figure25.png |
| 25 | [`assets/figures/figure-25.png`](docs/assets/figures/figure-25.png) | Final checkpoint; center temperatures and common reference threshold | Updated artwork / distinct byte encoding; see crosswalk |
| 26 | [`assets/figures/figure-26.png`](docs/assets/figures/figure-26.png) | Methodological procedure schematic | Updated artwork / distinct byte encoding; see crosswalk |

Machine-readable crosswalk: `docs/data/figure_crosswalk.json`. Historical mappings and source numbering: `historical_metadata/`.

Supplementary calculations: `release_solver/baseline_diagnostic.py`, `release_solver/build_companion_data.py`, `verification/numerical_reference_checks/check_numerical_references.py`. Results: `docs/data/`, `results/release_baseline_diagnostics.json`, `verification/release_checks/`.
