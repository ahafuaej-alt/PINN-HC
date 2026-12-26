# Verification of reported results and current code

| Result | Evidence |
|---|---|
| Table 6 | Historical executed 2D notebook: 0.63705% relative L₂; R² 0.9999; RMSE 1.0499e-3; MAE 6.3053e-4; max error 5.5250e-3. FEM dataset 983 spatial evaluation locations × 21 times. Original weights and mesh settings unavailable. |
| Table 7 | Deposited cube checkpoint: 0.2792613%, R² 0.999987004, RMSE 2.44068e-4 and max error 2.85699e-3 on 20,000 held-out Sobol points. |
| Table 8 | Recorded notebook: 0.43% and 0.68%. Original weights and raw prediction arrays unavailable; not a new inference reproduction. |
| Table 9 and Section 3.5 | `results/release_family_evaluation.json`: freshly reevaluated original weights on CPU; mean 0.194606%; all five radius-transfer values match; reduced-height cylinder 8.805419%. |
| Table 12 | Three grid resolutions reported in the manuscript. The supplied 44³ eigenvalue JSON and verification script reproduce the 44³ values. Ellipsoid has no independent reference eigenvalue. |
| Figure 27 and Supplementary Table S13 | Individual full-budget residual histories: 11,664 observations, including 9,626 closures; one instrumented seed-42 repetition, not an additional independent seed. |
| Table 10 and Supplementary Table S14 | 18 matched reduced-budget runs across six configurations and three seeds. |
| Table 11 | Measured cube GPU time and allocated-memory profiles, including two scalar-AD failures at 8,000 points. |
| Figure 21 | Cube checkpoint analytical-series slice discrepancy ≈1.16e-3; different from the held-out test maximum. |
| Current code | Five regression tests and one small CPU smoke training run passed during verification of the original evaluation workflow. The three additional full-budget repetitions and other recorded experiments are documented separately in [reproducibility/](reproducibility/README.md). |
| Companion | Recomputed modal and λ₁ sensitivity data agree with manuscript rounded values; interactive slice and chart controls were tested, and the published companion and its deployed data and artwork were verified. The website displays precomputed data, not live inference. |

CPU environment used for the original checkpoint verification: Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8. Historical supplied dependencies are listed separately. `docs/RELEASE_SCOPE.md` describes the scope, provenance and limitations of the computational materials.
