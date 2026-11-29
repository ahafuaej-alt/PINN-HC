# Verification of reported results and current code

| Result | Evidence |
|---|---|
| Table 4 | Historical executed 2D notebook: 0.63705% relative L₂; R² 0.9999; RMSE 1.0499e-3; MAE 6.3053e-4; max error 5.5250e-3. FEM dataset 983 spatial evaluation locations × 21 times. Original weights and mesh settings unavailable. |
| Table 5 and cube row of Table 6 | Deposited cube checkpoint: 0.2792613%, R² 0.999987004, RMSE 2.44068e-4 and max error 2.85699e-3 on 20,000 held-out Sobol points. |
| Cylinder and sphere rows of Table 6 | Recorded notebook: 0.43% and 0.68%. Original weights and raw prediction arrays unavailable; not a new inference reproduction. |
| Table 7 and Section 3.5 | `results/release_family_evaluation.json`: freshly reevaluated original weights on CPU; mean 0.194606%; all five radius-transfer values match; reduced-height cylinder 8.805419%. |
| Table 8 | Three grid resolutions reported in the manuscript. The supplied 44³ eigenvalue JSON and verification script reproduce the 44³ values. Ellipsoid has no independent reference eigenvalue. |
| Figure 20 | Cube checkpoint analytical-series slice discrepancy ≈1.16e-3; different from the held-out test maximum. |
| Current code | Five regression tests passed and one small CPU smoke training run completed. No full new training. |
| Companion | Recomputed modal and λ₁ sensitivity data agree with manuscript rounded values; interactive slice and chart controls tested in Chromium with the exact JS and CSS loaded in a sandbox document. Local navigation was blocked by the browser sandbox; deployment still requires live-host QA. |

Current CPU environment: Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8. Historical supplied dependencies are listed separately. `docs/RELEASE_SCOPE.md` records unresolved evidence and publication gates.
