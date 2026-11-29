# SPDX-License-Identifier: MIT
#
# MIT License
#
# Copyright (c) 2026 Daniil S. Belkin, Adnan F. Alhaj Hasan, Anastasia P. Koroleva
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Recompute first Dirichlet eigenvalues for the four domains in Table 8."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh

from test_shapes import build, m_cube, m_ell, m_sph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, nargs="+", default=[44])
    parser.add_argument("--out", type=Path, default=Path("out/reconstruction/table8_reconstruction.json"))
    args = parser.parse_args()
    if min(args.grid) < 8:
        parser.error("each grid must have at least eight interior points per axis")
    domains = [
        ("cube", m_cube, 3*np.pi**2, 29.60),
        ("sphere_R0.50", m_sph(0.50), (np.pi/0.50)**2, 38.43),
        ("sphere_R0.35", m_sph(0.35), (np.pi/0.35)**2, 77.42),
        ("ellipsoid_0.50_0.40_0.30", m_ell(0.50,0.40,0.30), None, 66.97),
    ]
    results = []
    for grid in args.grid:
        for name, mask, analytical, published in domains:
            operator, nodes, _ = build(mask, n=grid)
            values, vectors = eigsh(operator, k=1, which="SA", v0=np.ones(nodes), tol=1e-9)
            value, vector = float(values[0]), vectors[:, 0]
            residual = float(np.linalg.norm(operator @ vector - value * vector) / abs(value))
            row = {
                "geometry": name, "grid_interior_points": grid, "active_nodes": nodes,
                "numerical_lambda1": value, "analytical_lambda1": analytical,
                "tabulated_lambda1": published, "difference_from_table": value - published,
                "matches_table_to_two_decimals": round(value, 2) == published,
                "relative_eigenresidual": residual,
            }
            if analytical is not None:
                row["relative_error_vs_analytical"] = abs(value / analytical - 1)
            results.append(row)
            print(f"{grid:3d} {name:24s} lambda1={value:.6f} eigenresidual={residual:.2e}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()


