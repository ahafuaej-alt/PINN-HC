# Computational release scope and evidence status

These computational materials accompany an unpublished manuscript.

## Corrected working path

- Explicit physical membership for cube, cylinder and sphere, including radial **and** axial inequalities for a reduced-height cylinder. The historical positive-product mask admitted points outside both radial and axial limits. Original result 233.5968% is invalid; the corrected fixed-weight result is 8.805419%. Keep the original result as an invalid historical diagnostic, not as evidence of physical prediction accuracy.
- Sphere radial sine series uses the sinc limit at the center; initial eigenmode equals 1 at the center. For v = r u on a uniform grid, the center of the radial FDM field uses a second-order forward derivative limit. Historical radial comparison excluded the center and specialist weights are unavailable. The corrected reference utility does not imply a new specialist PINN evaluation.
- Current residual constructs the stencil from its explicit h argument, keeping displacement and denominator consistent. It does not clip off-domain stencil evaluations. The prior fixed-checkpoint derivative comparison is not retraining sensitivity.
- Checkpoint stores 5 × 9 logits; only the first four are used for the final model. Current evaluation preserves this state dictionary.
- Full new model training was not performed. Smoke training is an execution check. Historical solver scripts and notebook cells are retained, not repaired in place; they must not be used as the current corrected execution path.

## Provenance

Current gallery uses manuscript figure numbers 1–26. Original plotting scripts and older figure outputs retain archive numbering 1–27. Figure 18 gallery uses a label-only corrected original artwork; manuscript v35 uses cropped panels of the original source. No plotted heatmap values were recreated by image generation for the gallery. Historical raw arrays for Figures 4, 5, 6, 7 and 9 are not available; digitization and historical alternate runs are distinct. Original 2D and curved-specialist weights, FEM mesh/time-solver settings and full historical logs/environments are unavailable. Additional matched-budget/multi-seed experiments would be new research.

The 91 precomputed slices (13 domains × 7 times), modal coefficients, center curves, and λ₁ sensitivity data are new fixed-checkpoint/analytical computations, with scripts under `release_solver/`. The 41 × 41 interior slice metrics differ from space–time test errors. The center-limit plot for the specialist initial-mode reference is analytical only. No independent ellipsoid eigenvalue reference is available.

## Archival metadata

Historical source headers are normalized to the unpublished manuscript title, and personal machine paths in three logs are removed. Numerical outputs and model weights are retained. The original source archive is preserved separately.
