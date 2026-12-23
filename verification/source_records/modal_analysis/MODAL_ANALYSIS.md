# Historical exploratory modal analysis of heat conduction

These recorded analytical calculations illustrate first-mode and higher-mode contributions. The scripts `modal_analysis.py`, `modal_analysis2.py` and `modal_docx_figs.py` are historical scientific source programs. The following exploratory observations are not proof of generalization or a validated estimator of PINN prediction error.

For zero initial temperature and homogeneous Dirichlet conditions, expand in Laplacian eigenfunctions, −Δφₙ = λₙφₙ, with time constants τₙ = 1/(aλₙ). For a uniform source q, the dimensionless modal coefficient cₙ is the projection of the constant function 1 onto φₙ, divided by its squared norm. The series is u(x,t) = Σₙ [q cₙ/(aλₙ)] φₙ(x) [1 − exp(−aλₙt)]. Define the steady-state center contribution Aₙ = q cₙ φₙ(center)/(aλₙ). The exploratory modal-significance measure is MSₙ = |Aₙ|/Σₖ|Aₖ|, distinct from an electromagnetic characteristic-mode significance measure.

## Recorded first-mode coefficients

| Shape | C₁ | Analytical value |
|---|---:|---|
| Rectangular box | 2.0641 | 64/π³ |
| Cylinder | 2.0397 | 8/(π j₀₁ J₁(j₀₁)) |
| Sphere | 2.0000 | 2 |

C₁ = u_ss^(first mode) aλ₁/q. These coefficients apply to the stated shape families under the specified source and boundary conditions; higher-mode terms can change the total center temperature.

## Recorded full-series estimates

| Shape | λ₂/λ₁ | MS₁ | C = u_ss aλ₁/q |
|---|---:|---:|---:|
| Sphere R=0.5 | 4.00 | 0.617 | 1.6443 (π²/6) |
| Cube | 3.67 | 0.629 | 1.6647 |
| Cylinder R=0.5, H=1 | 3.39 | 0.633 | 1.6546 |
| Box 1×1×0.5 | 2.33 | 0.573 | 1.5721 |
| Cylinder R=0.25, H=1 | 1.77 | 0.581 | 1.5706 |
| Plate 1×1×0.2 | 1.30 | 0.398 | 1.3323 |
| Plate 1×1×0.1 | 1.08 | 0.291 | 1.2655 |
| Infinite plate (1D) | — | →0 | 1.2337 (π²/8) |

The recorded values suggest an association between modal contributions and C for these configurations, not a universal shape-independent law. The recorded number of modes for the 99% center-temperature criterion was 7 for the sphere, 5 for the cylinder, 25 for the cube, 19 for the 1×1×0.2 plate and 42 for the 1×0.5×0.25 box. The exploratory transient comparison gave approximately 200% first-mode contribution relative to the signed total at t ≈ 0.05τ₁ and 125% at t ≈ 3τ₁, illustrating the importance of higher modes.

## Interpretation and limitations

For the compact geometries in the historical comparison, the recorded MS₁ values span approximately 0.58–0.63 and C spans 1.57–1.66. The thin or elongated examples instead give C near 1.23–1.33. The earlier hypothesis of 20–25% PINN error on a thin plate was not tested and is not a measured prediction error. For the cylinder R=0.5, H=0.7, C was 1.6424 versus 1.6546 at H=1 (approximately 0.7% difference); descriptor coverage may influence transfer, but these observations do not establish its causal role. The measured transfer results and limitations are reported in the final manuscript and the [result-to-source map](../../../reproducibility/RESULTS_MAP.csv).

Potential extensions include using modal significance or eigenvalue ratios as geometric inputs, or incorporating additional modal terms in the representation; these are untested possibilities, not reported experiments.
