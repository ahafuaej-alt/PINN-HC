# Guide to the manuscript and supplementary results

The [complete source map](RESULTS_MAP.csv) identifies 28 main figures, 12 main tables, 7 supplementary figures, 14 supplementary tables and two additional prose-result groups. Its paths are relative to the repository root; multiple paths are separated by semicolons. The companion gallery follows the final manuscript (Figures 1–28 and S1–S7). Historical filenames remain unchanged, and the final_gallery_path column identifies the final embedded artwork.

| Manuscript location | Supporting materials | Evidence scope |
|---|---|---|
| Figure 1 | [Research strategy artwork](artwork/research_strategy.png) | Explanatory study overview |
| Figures 2–14, 17, 28 and Tables 1–3 | Original sources and plots identified in the map | Formulations, sampling, training procedures and historical comparisons |
| Table 4 | [Baseline diagnostic](../results/release_baseline_diagnostics.json) | Historical progression and frozen amplitude/profile diagnostic |
| Table 5, Supplementary Tables S1–S2 | [Final S1 configuration records](../docs/data/S1_model_configurations.csv), [final S2 protocol records](../docs/data/S2_experimental_protocols.csv), [archived configuration evidence](full_budget/historical_models.csv) | Final author-confirmed registers and historical evidence, respectively |
| Table 6, Figures 18–19 | [Executed 2D notebook](../experiments/notebooks/classic_2d_executed.ipynb), [FEM data](../figures/data/fem_reference_2d.txt) | Recorded relative L2 error 0.637%; original 2D weights unavailable |
| Tables 7–8, Figures 20–23 | [Cube checkpoint](../results/model_final.pt), [cube metrics](../results/metrics_final.json), [cylinder/sphere notebook](../experiments/notebooks/cylinder_sphere_executed.ipynb) | 0.28%, 0.43%, 0.68% held-out errors, respectively; specialist curved-domain weights unavailable |
| Table 9, Figures 15–16, 24–26 | [Unified checkpoint](../weights/e4_unified_spectral_gwn.pt), [fixed-weight family evaluation](../results/release_family_evaluation.json), [heating histories](within_family/heating_center.json) | Original frozen model and specified transfer cases |
| Table 10 | [Paired controlled comparisons](../docs/data/Table_10_controlled_comparisons.csv) and [18 run records](controlled_experiments/records/) | Matched reduced-budget comparisons, not full-budget effects |
| Table 11 | [GPU step profiling](../docs/data/Table_11_GPU_cost.csv) | Shared cube batch sizes, recorded allocator peaks and OOM outcomes |
| Figure 27 | [Individual loss histories](controlled_experiments/records/full_seed42/loss_events.jsonl) | Instrumented seed-42 full-budget repeat |
| Table 12 | [Numerical eigenvalues](../results/table8_eigenvalues.json), [recomputation program](../verification/recompute_table8.py) | Deposited 44³ eigenvalues; ellipsoid no independent reference |

## Supplementary results

| Location | Scientific records |
|---|---|
| S2.1 / Table S3, Fig. S1 | [Repeat errors](full_budget/A_errors.csv), seed-specific histories and checkpoints |
| S2.2 / Fig. S2 | [A](numerical_checks/instrument_A.csv), [B](numerical_checks/instrument_B.csv), [C](numerical_checks/instrument_C.csv) short-budget CPU histories |
| S2.3 / Table S4, Fig. S3 | [Four-arm runs](representation/four_arm/primary/runs.json), [E1-D runs](representation/e1d/primary/runs.json) |
| S2.4 / Tables S5–S7, Fig. S4 | [GPU benchmark](gpu_benchmark/gpu_results/B_benchmark.csv), [raw measurements](gpu_benchmark/gpu_results/B_raw.csv), [derivative control](gpu_benchmark/gpu_results/control/AD_FD_control.json) |
| S2.5 / Tables S8–S9, Fig. S5 | [Reference and early-time diagnostics](numerical_checks/diag.log), [refinement](numerical_checks/refinement.csv), [fresh AD residuals](numerical_checks/residuals.csv) |
| S2.6 | [Transfer cases](within_family/cases.json), [similarity checks](within_family/r1_similarity.csv), [additional checks](numerical_checks/supplemental.log) |
| S2.7 / Tables S10–S11, Fig. S6 | [Prism log](numerical_checks/prism.log), [prism test arrays](numerical_checks/prism_check.npz), [program](numerical_checks/prism.py) |
| S2.8 / Table S12, Fig. S7 | [CPU raw timing](numerical_checks/cost_raw.csv), [timing scope and environment](numerical_checks/cost.log), [program](numerical_checks/cost.py) |
| S2.10 / Table S13 | [Selected component losses](../docs/data/Table_S13_physics_loss_sums.csv), [full-budget histories](controlled_experiments/records/full_seed42/) |
| S2.11 / Table S14 | [Individual seed results](../docs/data/Table_S14_paired_seed_results.csv), [paired contrasts](controlled_experiments/records/ablation_contrasts.csv) |
| S2.9 | [Frozen eigenvalue sensitivity](numerical_checks/sensitivity.log) and [program](numerical_checks/sensitivity.py) |

Run `python reproducibility/summarize_records.py` from the repository root to obtain arithmetic summaries of the stored results. Error means are domain-wise as recorded; sample SD of percent errors is measured in percentage points. The separate GPU and CPU measurements have different timing boundaries; interpret them under their corresponding conditions. No global residual bound, statistical significance, retrained-stencil sensitivity or universal efficiency claim follows. See the [limitations](LIMITATIONS.md).
