# Reference-series convergence and finite-difference derivative checks

The recorded calculations use fixed model weights; no retraining was performed. [results.json](results.json) reports truncation differences for analytical series and differences between central finite differences and automatic differentiation.

- Analytical series were taken from the executed notebook and compared at fixed interior points at t = 0.05, 0.1, 0.25, 0.5 and 1. The finest tested truncation serves as the comparison reference, not an exact solution.
- Finite-difference steps were assessed against automatic differentiation for seven derivatives at 1,024 points from the saved cube model in float64. This is a fixed-weight derivative check, not a measurement of trained-model sensitivity to stencil size.
- From the repository root, reproduce these checks with `python verification/numerical_reference_checks/check_numerical_references.py --supplement . --out out/reference_fd_checks.json` in the documented reference environment, choosing a new output path.

A separate archived Colab cell (A2, 1 July 2026) recorded 23.96 ms for second-order automatic differentiation and 7.47 ms for finite differences per residual evaluation, averaging 20 calls on 8,000 points with CUDA synchronization. This is a historical observation, not the matched multi-seed GPU benchmark; consult [the computational-cost records](../../reproducibility/gpu_benchmark/) for the latter.
