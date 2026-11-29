# -*- coding: utf-8 -*-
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

"""Execute unified_model.ipynb for the E4 and E5 artefacts.

E1-E3 are switched off and FORCE_RETRAIN=False, so the saved checkpoint is
loaded. A flag-override cell is inserted after the configuration cell.
"""
import os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, "unified_model.ipynb")
OUT = os.path.join(HERE, "unified_model_executed.ipynb")
RUN_SPEC = os.environ.get("K1_RUN_SPEC", "0") == "1"

nb = nbformat.read(NB, as_version=4)
override = ("# --- flag override for the artefact run (inserted by the runner) ---\n"
           "RUN_E1=False; RUN_E2=False; RUN_E3=False\n"
           "RUN_E4=True; RUN_E5=True; FORCE_RETRAIN=False\n"
           "RUN_E4_SPECIALISTS=%s\n"
           'print("override: E1/E2/E3=off, E4/E5=on, specialists=%s, FORCE_RETRAIN=False")' % (RUN_SPEC, RUN_SPEC))
cfg_idx = next(i for i, c in enumerate(nb.cells)
               if c.cell_type == "code" and "RUN_E1" in c.source and "device" in c.source)
nb.cells.insert(cfg_idx + 1, nbformat.v4.new_code_cell(override))
print("override cell inserted after cell", cfg_idx)

ep = ExecutePreprocessor(timeout=None, kernel_name=os.environ.get("K1_KERNEL", "python3"), allow_errors=False)
t0 = time.time()
try:
    ep.preprocess(nb, {"metadata": {"path": HERE}})
    print("executed OK in %.0f s" % (time.time() - t0))
finally:
    nbformat.write(nb, OUT)
    print("saved ->", OUT)
