# Results map

Where every table and figure of the paper comes from: the code that produces
it, and the file it reads or writes. Numbers follow the manuscript.

Three kinds of provenance appear below, and the difference matters:

* **recomputed** — the script trains or evaluates and produces the number or
  figure from scratch;
* **from a recorded run** — the script draws from a JSON file or checkpoint
  written by the original run and deposited here;
* **digitized** — the original run output was not kept, so the curve was read
  off the original figure (`figures/data/digitized.json`). The experiment that
  produced it is still here and can be re-run, but a re-run will not reproduce
  the plotted points exactly.

---

## Tables

| | content | source | provenance |
|---|---|---|---|
| 1 | 2D and 3D formulations compared | — | descriptive |
| 2 | scaling difficulties and countermeasures | — | descriptive |
| 3 | difficulties of the unified model | — | descriptive |
| 4 | 2D model against the finite-element reference | `experiments/notebooks/classic_2d_executed.ipynb` and `results/historical_table4/table4_notebook_evidence.json` | all reported metrics documented in the historical notebook output |
| 5 | 3D cube, held-out metrics | Five-activation `Net` in `experiments/scaling_2d_to_3d.py`, hard composition and held-out samples from `experiments/unified_model.py` | Recomputed from `results/model_final.pt` and matched `results/metrics_final.json`. Use the hard ansatz when evaluating this checkpoint. |
| 6 | cube, cylinder, sphere | `experiments/notebooks/cylinder_sphere_executed.ipynb` and `results/historical_table6/table6_notebook_evidence.json` | cube checkpoint reevaluated; both specialist rows corroborated by saved original outputs |
| 7 | unified model, seven domains | `experiments/unified_model.py`, spectral section | recomputed from `weights/e4_unified_spectral_gwn.pt` (command below) |
| 8 | first Dirichlet eigenvalue, numerical vs analytical | method of `verification/recompute_table8.py` | recomputed to the printed precision on a 44³ interior grid |

**Note on Table 8.** A seven-point masked Dirichlet Laplacian on a 44³
interior grid gives 29.596789, 38.430443, 77.423066 and 66.971118. These
round to the four tabulated values. See `results/table8_eigenvalues.json`.

Reproducing Table 7 and the size-transfer numbers of Section 3.5 without
retraining:

```bash
RUN_E1=0 RUN_E2=0 RUN_E3=0 RUN_E4=0 \
K1_RISE=1 K1_DESC=1 K1_ACT4=1 K1_GWNORM=1 K1_EVAL_ONLY=1 \
K1_CKPT=weights/e4_unified_spectral_gwn.pt \
python experiments/unified_model.py
```

Expected: 0.0024 / 0.0019 / 0.0019 / 0.0026 / 0.0015 / 0.0014 / 0.0019 for the
cube, the three cylinders and the three spheres, mean 0.0019; spheres outside
the training range 0.0042 / 0.0075 / 0.0108; cylinders 0.0079 / 0.0218.

---

## Figures

| | content | script | data | provenance |
|---|---|---|---|---|
| 1 | 2D problem setup | `rebuild_figures_en.py` | — | recomputed |
| 2 | 2D network | `rebuild_figures_en.py` | — | schematic |
| 3 | cost of the residual (A2) | `rebuild_figures_en.py` | — | recomputed (operation count) |
| 4 | expanding time windows (A3) | `rebuild_figures_en.py` | `data/digitized.json` | digitized |
| 5 | relative weighting (A4) | `rebuild_figures_en.py` | `data/digitized.json` | digitized |
| 6 | loss-term balancing (A1) | `rebuild_figures_en.py` | `data/digitized.json` | digitized |
| 7 | adaptive activation (A5) | `rebuild_figures_en.py` | `data/digitized.json` | digitized |
| 8 | Adam vs Adam then L-BFGS (A6) | `rebuild_figures_en.py` | values 5.62 % and 1.56 % | from a recorded run |
| 9 | condition enforcement (A7) | `rebuild_figures_en.py` | `data/digitized.json` | digitized |
| 10 | 3D problem setup | `rebuild_figures_en.py` | — | recomputed |
| 11 | 3D network | `rebuild_figures_en.py` | — | schematic |
| 12 | collocation cloud, cube | `rebuild_figures_en.py` | — | recomputed |
| 13 | collocation clouds, cylinder and sphere | `rebuild_figures_en.py` | — | recomputed |
| 14 | spectrally normalized representation | `rebuild_figures_en.py` | — | schematic |
| 15 | profile *M* | `rebuild_figures_model_en.py` | `weights/e4_unified_spectral_gwn.pt` | recomputed |
| 16 | normalized heating curves | `rebuild_figures_model_en.py` | `weights/e4_unified_spectral_gwn.pt` | recomputed |
| 17 | flow of the two programs | `figure17_programs.py` | — | schematic |
| 18 | 2D finite-element reference field | `rebuild_figures_en.py` | `data/fem_reference_2d.txt` | from a recorded run |
| 19 | 2D PINN against the finite-element reference | `draw_figure19.py` | historical PINN, FEM and error grids for 21 times from the executed notebook | original artwork in `static/figure19.png`; original plotting fields available |
| 20 | cube error against time | `rebuild_figures_en.py` | `results/metrics_final.json`, `data/digitized.json` | PINN vs series from a recorded run; PINN vs finite differences digitized |
| 21 | cube slices, PINN against the series | `rebuild_figures_model_en.py` | `results/model_final.pt` | recomputed |
| 22 | cylinder and sphere fields | `experiments/notebooks/cylinder_sphere_executed.ipynb` | PINN, analytical-series and FDM panels stored in original output | manuscript artwork in `static/figure22.png`; notebook panels in `figures/historical_table6/` |
| 23 | cylinder and sphere error against time | `rebuild_figures_en.py` | `data/digitized.json` | digitized for redraw; original notebook plots in `figures/historical_table6/` |
| 24 | unified model against the series | `rebuild_figures_model_en.py` | `weights/e4_unified_spectral_gwn.pt` | recomputed |
| 25 | error against the first eigenvalue | `rebuild_figures_model_en.py` | `weights/e4_unified_spectral_gwn.pt` | recomputed |
| 26 | maximum temperature during heating | `rebuild_figures_en.py` | `results/e5_heating.json` | from a recorded run |
| 27 | the two procedures | `figure27_procedure.py` | — | schematic |

Figure scripts are in `figures/`. The corresponding executed notebook outputs are preserved with the historical results.

---

## Figures 4–9

The publication series are indexed in `figures/data/manuscript_figures_04_09.json`. Figures 4, 5, 6, 7 and 9 use digitized manuscript curves. Figure 8 uses the recorded values 5.62% and 1.56% from the A6 notebook cell. Run `figures/rebuild_figures_en.py` for the manuscript panels.

## Historical scientific source records

See `verification/source_records/` and `verification/numerical_reference_checks/` for the scientific source records and numerical reference checks. The notebook in `verification/colab/` contains the manuscript-matching images for Figures 4–9. Its numerical data identify which values were transcribed from saved output and which were digitized from images. The adjacent Markdown file records the Colab cells and their saved metrics.
