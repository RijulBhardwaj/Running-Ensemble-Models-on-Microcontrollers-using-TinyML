"""Compile the exported header with gcc and compare its predictions with scikit-learn."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _c(v: float) -> str:
    s = f"{float(v):.9g}"
    return s + ("f" if any(ch in s for ch in ".e") else ".0f")


HARNESS = r"""#include <stdio.h>
#include "tml_model.h"
static const float ROWS[%(n)d][%(f)d] = {%(rows)s};
int main(void) {
  float p[TML_N_CLASSES];
  for (int i = 0; i < %(n)d; i++) {
    tml_predict_proba(ROWS[i], p);
    int c = tml_predict(ROWS[i]);
    printf("%%d", c);
    for (int k = 0; k < TML_N_CLASSES; k++) printf(" %%.9g", p[k]);
    printf("\n");
  }
  return 0;
}
"""


@dataclass
class Verification:
    n_rows: int
    n_match: int
    max_proba_diff: float
    compiler: str
    mismatches: list[int]

    @property
    def ok(self) -> bool:
        return self.n_match == self.n_rows


def verify(model, header: str, X_rows: np.ndarray) -> Verification:
    """Run the C code on X_rows and compare class + probabilities with model.predict(_proba)."""
    gcc = shutil.which("gcc")
    if not gcc:
        raise RuntimeError("gcc not found on PATH; install gcc to run the verification.")
    X = np.asarray(X_rows, dtype=np.float32)
    rows = ",".join("{" + ",".join(_c(v) for v in r) + "}" for r in X)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "tml_model.h").write_text(header)
        (td / "main.c").write_text(HARNESS % {"n": len(X), "f": X.shape[1], "rows": rows})
        cp = subprocess.run(
            [
                gcc,
                "-std=c99",
                "-O1",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-o",
                str(td / "t"),
                str(td / "main.c"),
                "-lm",
            ],
            capture_output=True,
            text=True,
        )
        if cp.returncode:
            raise RuntimeError("gcc failed:\n" + cp.stderr[:2000])
        run = subprocess.run([str(td / "t")], capture_output=True, text=True, timeout=60)
    vals = np.array([[float(t) for t in ln.split()] for ln in run.stdout.strip().splitlines()])
    c_cls, c_p = vals[:, 0].astype(int), vals[:, 1:]
    py_p = model.predict_proba(X)
    sk_cls = np.searchsorted(model.classes_, model.predict(X))
    bad = [int(i) for i in np.nonzero(c_cls != sk_cls)[0]]
    return Verification(len(X), len(X) - len(bad), float(np.abs(c_p - py_p).max()), gcc, bad)


def pick_rows(X: np.ndarray, n: int = 50, seed: int = 0) -> np.ndarray:
    idx = np.random.default_rng(seed).choice(len(X), size=min(n, len(X)), replace=False)
    return X[idx]
