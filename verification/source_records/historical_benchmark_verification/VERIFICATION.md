# Historical verification of reported results

Table and figure numbers below follow the earlier manuscript numbering; see the [final result-to-source map](../../../reproducibility/RESULTS_MAP.csv) for the current labels.

| Result | Verification |
|---|---|
| Table 4 — square PINN and FEM | Original executed notebook records relative L₂ 0.63705%, R² 0.9999, RMSE 1.0499 × 10⁻³, MAE 6.3053 × 10⁻⁴ and max error 5.5250 × 10⁻³. The FEM file contains 983 spatial nodes at 21 instants, yielding 20,643 comparisons. The original predicted, reference and absolute-discrepancy display grids were recovered for all 21 instants. |
| Table 5 and cube row of Table 6 | Re-evaluation of the deposited cube checkpoint at the original 20,000 held-out points gave relative L₂ 0.2792613%, R² 0.999987004, RMSE 2.44068 × 10⁻⁴ and max error 2.85699 × 10⁻³. |
| Cylinder and sphere rows of Table 6 | Original executed cells report cylinder relative L₂ 0.43%, RMSE 5.42 × 10⁻⁴, and max error 6.98 × 10⁻³; sphere relative L₂ 0.68%, RMSE 8.36 × 10⁻⁴, and max error 1.49 × 10⁻². The extracted panels are the original notebook outputs. |
| Table 7 and size transfer | The deposited spectral checkpoint gives mean relative L₂ 0.19% over seven domains. Sphere transfer errors: 0.42%, 0.75%, 1.08%; cylinder transfer errors: 0.79%, 2.18%. |
| Table 8 | On a 44³ interior grid the four first Dirichlet eigenvalues are 29.596789, 38.430443, 77.423066 and 66.971118. Each rounds to the reported value. |
| Figure 21 | Re-evaluation of the cube checkpoint gave a maximum absolute discrepancy of 1.16 × 10⁻³ on the plotted slices. |

The checkpoint evaluations used an NVIDIA GeForce GTX 1060 3 GB.
`MAPPING.md` identifies the input for each manuscript figure and table.
