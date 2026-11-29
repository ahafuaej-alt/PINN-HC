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

"""Draw Figure 19 from the original PINN/FEM output grids."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", type=float, default=0.1)
    parser.add_argument("--out", type=Path, default=Path("out/figure19"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    with np.load(root / "results/historical_table4/figure19_historical_fields.npz") as data:
        index = int(np.argmin(np.abs(data["times"] - args.time)))
        time = float(data["times"][index])
        values = [data[key][index] for key in ("predicted", "reference", "absolute_error")]
        extent = (data["x"].min(), data["x"].max(), data["y"].min(), data["y"].max())
    lower, upper = np.nanmin(values[:2]), np.nanmax(values[:2])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained")
    for index, (axis, field, title) in enumerate(zip(
            axes, values, ("PINN", "FEM", "Absolute discrepancy"))):
        limits = (lower, upper) if index < 2 else (0, np.nanmax(field))
        view = axis.imshow(field, origin="lower", extent=extent, vmin=limits[0],
                           vmax=limits[1], cmap="viridis" if index < 2 else "magma")
        axis.set(xlabel="x", ylabel="y", title=title)
        fig.colorbar(view, ax=axis, shrink=0.72)
    fig.suptitle(f"Square at t = {time:g}")
    args.out.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(args.out / f"figure19.{extension}", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
