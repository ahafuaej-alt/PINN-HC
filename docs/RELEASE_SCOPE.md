# Computational release scope and evidence status

These computational materials accompany an unpublished manuscript.

## Corrected working path

- Explicit physical membership for cube, cylinder and sphere, including radial **and** axial inequalities for a reduced-height cylinder. The historical positive-product mask admitted points outside both radial and axial limits. Original result 233.5968% is invalid; the corrected fixed-weight result is 8.805419%. Keep the original result as an invalid historical diagnostic, not as evidence of physical prediction accuracy.
- Sphere radial sine series uses the sinc limit at the center; initial eigenmode equals 1 at the center. For v = r u on a uniform grid, the center of the radial FDM field uses a second-order forward derivative limit. Historical radial comparison excluded the center and specialist weights are unavailable. The corrected reference utility does not imply a new specialist PINN evaluation.
- Current residual constructs the stencil from its explicit h argument, keeping displacement and denominator consistent. It does not clip off-domain stencil evaluations. The prior fixed-checkpoint derivative comparison is not retraining sensitivity.
- Checkpoint stores 5 × 9 logits; only the first four are used for the final model. Current evaluation preserves this state dictionary.
- The original corrected fixed-checkpoint path is distinct from the three additional full-budget repetitions, paired reduced-budget experiments, and computational benchmarks deposited in reproducibility/. Smoke training is an execution check. Historical solver scripts and notebook cells are retained, not repaired in place; they must not be used as the current corrected execution path.

## Additional recorded experiments

The full-budget component sums from the instrumented seed-42 repetition and six-configuration reduced-budget tests are available in [controlled experiments](../reproducibility/controlled_experiments/README.md). These are separate from the independent repetition statistics. The comparative GPU and CPU cost results concern cube workloads; direct transfer to the unseen prism is an accuracy test, not a timing benchmark.

## Provenance

The online gallery uses final manuscript Figures 1–28 and supplementary Figures S1–S7. The displayed artwork is extracted from the final DOCX files; historical archive numbering and original plotting sources are retained. For Word-cropped panels, the gallery retains the complete original embedded composite. Historical raw arrays for earlier ablation curves are not all available; digitization and historical alternate runs are distinct. See the result-to-source map and supplementary protocols for recorded evidence and reproducibility scope.

The 91 precomputed slices (13 domains × 7 times), modal coefficients, center curves, and λ₁ sensitivity data are new fixed-checkpoint/analytical computations, with scripts under `release_solver/`. The 41 × 41 interior slice metrics differ from space–time test errors. The center-limit plot for the specialist initial-mode reference is analytical only. No independent ellipsoid eigenvalue reference is available.

## Archival metadata

Historical source headers identify the earlier working title where applicable. Local machine paths in three logs were removed. Numerical outputs and model weights are retained. See [source provenance](../SOURCE_PROVENANCE.md) for the release history.
