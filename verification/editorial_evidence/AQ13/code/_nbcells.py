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

"""Load notebook cells by index; the notebook is the single source of truth."""
import json, os

NB = os.environ.get(
    "K1_NB",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                 "experiments", "notebooks", "unified_model.ipynb"))

def load_cells(path=NB):
    nb = json.load(open(path, encoding="utf-8"))
    return [ "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
             for c in nb["cells"] ], [c["cell_type"] for c in nb["cells"]]

def code_sources(path=NB):
    src, kinds = load_cells(path)
    return {i: s for i, (s, k) in enumerate(zip(src, kinds)) if k == "code"}

def run_cells(indices, g, path=NB):
    src = code_sources(path)
    for i in indices:
        exec(compile(src[i], f"<cell {i}>", "exec"), g)
