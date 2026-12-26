# PINN-HC — A Spectrally Normalized and Geometry Conditioned PINN for Unified Modeling of 3D Transient Heat Conduction

Daniil S. Belkin, Adnan F. Alhaj Hasan, Anastasia P. Koroleva

Computational materials for transient heat conduction: a verified 2D reference problem, separately trained 3D solvers, and a unified spectrally normalized model for a specified family of cubes, cylinders and spheres. The unified model is optimized using physical residuals; analytical reference values guide checkpoint selection and stopping. Its applicability is tested on familiar domains, smaller radii, changed aspect ratio and a different shape class. No arbitrary-geometry or universal computational-efficiency guarantee is made.

Versioned computational materials: [v1.2.0](https://github.com/ahafuaej-alt/PINN-HC/tree/v1.2.0).

The release includes [full-budget physical loss histories and six paired representation configurations](reproducibility/controlled_experiments/README.md), with recorded checkpoints, collocation arrays, numerical data and reproduction programs.

## Start here

| Purpose | Location |
|---|---|
| Inspect recorded evidence without PyTorch | [Reproducibility overview](reproducibility/README.md) |
| Install the appropriate environment | [Environment guide](reproducibility/ENVIRONMENTS.md) |
| Evaluate deposited weights or repeat computations | [Execution guide](reproducibility/REPRODUCE.md) |
| Find data and code behind a figure or table | [Results guide](reproducibility/RESULTS_GUIDE.md), [complete source map (CSV)](reproducibility/RESULTS_MAP.csv) |
| Understand reproducibility limits | [Evidence and limitations](reproducibility/LIMITATIONS.md) |
| Explore the computational results | [Interactive companion website](https://ahafuaej-alt.github.io/PINN-HC/), [local website](docs/index.html) |

From the repository root with Python 3.11 or newer:

```bash
python reproducibility/preflight.py
python reproducibility/summarize_records.py
```

These standard-library-only utilities verify file integrity and summarize existing numerical observations without training or inference.

## Repository organization

- `release_solver/`: supported fixed-checkpoint evaluation, analytical references and optional training.
- `weights/` and `results/`: deposited checkpoints, numeric outputs and historical observations.
- `reproducibility/`: additional repetitions, controlled comparisons, benchmarks, numerical checks, source hashes and instructions.
- `experiments/`, `src/`, `figures/`, and `verification/`: scientific source programs, historical notebooks, figures and verification evidence. Historical scripts are not the supported execution path.
- `docs/`: static companion with precomputed fields and plots, not live inference.

For the original frozen unified checkpoint, the seven familiar-domain mean relative L2 error is 0.194606% (reported as 0.19%); the reduced-height cylinder error is 8.805419%. The three independent full-budget repetitions are separate records. Their mean familiar-domain error is 0.1821% (sample SD 0.0019 percentage points).

The source map distinguishes historical archive filenames from final manuscript numbering, and identifies the embedded artwork for all 27 main and seven supplementary figures. Additional experiments and available weights are organized under reproducibility/.

## Citation and licence

See [CITATION.cff](CITATION.cff) and [source provenance](SOURCE_PROVENANCE.md) for software citation metadata. Cite the associated manuscript using its bibliographic details when available. See [LICENSE](LICENSE): software is MIT-licensed; original numerical datasets, weights, results, figures and supplementary documentation are CC BY 4.0. Third-party materials retain their own licences.
