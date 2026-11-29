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

"""Recover the historical Figure 19 plot grids from the executed notebook."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def decode(value):
    if not isinstance(value, dict):
        return np.asarray(value)
    arr = np.frombuffer(base64.b64decode(value["bdata"], validate=True),
                        dtype=np.dtype(value["dtype"]).newbyteorder("<"))
    return arr.reshape(tuple(map(int, value["shape"].split(",")))) if "shape" in value else arr


def extract(notebook_path, output):
    payload = notebook_path.read_bytes()
    cells = json.loads(payload)["cells"]
    for cell in cells:
        for item in cell.get("outputs", []):
            chart = item.get("data", {}).get("application/vnd.plotly.v1+json", {})
            if len(chart.get("frames", [])) == 21 and len(chart.get("data", [])) == 3:
                break
        else:
            continue
        break
    else:
        raise ValueError("The notebook has no 21-frame PINN/FEM comparison.")
    times, prediction, reference, discrepancies = [], [], [], []
    for frame in chart["frames"]:
        title = frame["layout"]["title"]["text"]
        times.append(float(re.search(r"t\s*=\s*([0-9.]+)", title).group(1)))
        pred, ref, err = (decode(trace["z"]) for trace in frame["data"])
        np.testing.assert_allclose(err, np.abs(pred - ref), rtol=0, atol=1e-14)
        prediction.append(pred)
        reference.append(ref)
        discrepancies.append(err)
    x, y = (decode(chart["data"][0][key]) for key in ("x", "y"))
    np.testing.assert_allclose(times, np.arange(21) / 20)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "figure19_historical_fields.npz", x=x, y=y,
                        times=times, predicted=prediction, reference=reference,
                        absolute_error=discrepancies)
    log = next("".join(item["text"]) for cell in cells for item in cell.get("outputs", [])
               if "МЕТРИКИ СРАВНЕНИЯ PINN vs COMSOL" in "".join(item.get("text", [])))
    assert "6.3705e-03" in log and "5.5250e-03" in log
    evidence = {
        "source_notebook": notebook_path.name,
        "original_notebook_sha256": hashlib.sha256(payload).hexdigest(),
        "source_checkpoint_recorded_in_notebook": "save/checkpoints/100000.pth",
        "fem_spatial_nodes": 983,
        "time_instants": 21,
        "space_time_comparisons": 20643,
        "recorded_metrics": log.strip().splitlines(),
        "plot_arrays": "100x100 cubic interpolation grids from the historical Plotly output",
    }
    (output / "table4_notebook_evidence.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(f"Recovered {len(times)} frames with shape {np.asarray(prediction).shape}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--out", type=Path, default=Path("out/historical_table4"))
    args = parser.parse_args()
    extract(args.notebook, args.out)


if __name__ == "__main__":
    main()
