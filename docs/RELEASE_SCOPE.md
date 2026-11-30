# Computational release scope and evidence status

These computational materials accompany an unpublished manuscript.

## Numerical implementation and validation

- Explicit physical membership for cube, cylinder and sphere, including radial **and** axial inequalities for a reduced-height cylinder. The historical positive-product mask admitted points outside both radial and axial limits. The corrected fixed-checkpoint evaluation gives a relative L₂ error of 8.805419%. The original 233.5968% value is documented solely as a diagnostic of the invalid mask and is excluded from the prediction-accuracy assessment.
- Sphere radial sine series uses the sinc limit at the center; initial eigenmode equals 1 at the center. For v = r u on a uniform grid, the center of the radial FDM field uses a second-order forward derivative limit. Historical radial comparison excluded the center and specialist weights are unavailable. The corrected reference utility does not imply a new specialist PINN evaluation.
- Current residual constructs the stencil from its explicit h argument, keeping displacement and denominator consistent. It does not clip off-domain stencil evaluations. The prior fixed-checkpoint derivative comparison is not retraining sensitivity.
- Checkpoint stores 5 × 9 logits; only the first four are used for the final model. Current evaluation preserves this state dictionary.
- Full new model training was not performed. Smoke training is an execution check. The repository retains historical implementations and notebook outputs for provenance. Use the release solver for corrected evaluations.

## Provenance

The companion gallery follows manuscript figure numbering (1–26). Original plotting scripts and archived figures retain their original numbering (1–27). For Figure 18, the manuscript uses cropped panels from the original artwork, and the gallery corrects only the FEM label. The original plotted heatmap values are preserved.

The historical arrays behind Figures 4, 5, 6, 7 and 9 are unavailable. Digitized curves and results from separate historical runs are documented as separate sources. The original 2D and curved-domain specialist weights, FEM mesh and time-solver settings, and complete historical logs and environments are unavailable. The archived comparisons do not establish matched-budget or multi-seed effects.

The 91 precomputed slices (13 domains × 7 times), modal coefficients, center curves, and λ₁ sensitivity data are new fixed-checkpoint/analytical computations, with scripts under `release_solver/`. The 41 × 41 interior slice metrics differ from space–time test errors. The center-limit plot for the specialist initial-mode reference is analytical only. No independent ellipsoid eigenvalue reference is available.

## Archival metadata

Historical source headers use the manuscript title, and three logs omit personal machine paths. [Archive provenance](../PROVENANCE.md) records the text adjustments and their checksums.
