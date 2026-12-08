"""Train / compare tree ensembles and measure their on-device cost."""

from __future__ import annotations

import itertools
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from .data import Dataset
from .exporter import ExportResult, export_header

FAMILIES = ["RandomForest", "ExtraTrees", "GradientBoosting", "SoftVoting(RF+ET+GB)"]
TEST_SIZE = 0.3  # same split the repo's EDA/main.py uses
SEED = 42

# Typical flash budgets (bytes of program memory) for the boards people use with this project.
BOARDS = {
    "Arduino UNO / Nano (ATmega328P, 32 KB)": 32256,
    "Arduino Mega 2560 (256 KB)": 253952,
    "Arduino Nano 33 BLE (1 MB)": 1048576,
    "ESP32 (4 MB)": 1310720,
}


def gb_depth(d):
    """Gradient boosting uses shallow trees: cap the swept depth at 5, None -> 3."""
    return 3 if d is None else min(d, 5)


def make_model(family: str, n: int, depth, seed: int = SEED):
    if family == "RandomForest":
        return RandomForestClassifier(n_estimators=n, max_depth=depth, random_state=seed)
    if family == "ExtraTrees":
        return ExtraTreesClassifier(n_estimators=n, max_depth=depth, random_state=seed)
    if family == "GradientBoosting":
        return GradientBoostingClassifier(n_estimators=n, max_depth=gb_depth(depth), random_state=seed)
    if family == "SoftVoting(RF+ET+GB)":
        return VotingClassifier(
            [
                ("rf", RandomForestClassifier(n_estimators=n, max_depth=depth, random_state=seed)),
                ("et", ExtraTreesClassifier(n_estimators=n, max_depth=depth, random_state=seed)),
                (
                    "gb",
                    GradientBoostingClassifier(
                        n_estimators=max(2, n // 2), max_depth=gb_depth(depth), random_state=seed
                    ),
                ),
            ],
            voting="soft",
        )
    raise ValueError(family)


SPLIT_MODES = {
    "random": "Random stratified (optimistic on consecutive readings)",
    "blocks": "Blocked: whole 100-row time blocks held out",
    "time": "Chronological: last 30 % of each class held out",
}
BLOCK = 100


def split(ds: Dataset, seed: int = SEED, mode: str = "random"):
    """Return Xtr, Xte, ytr, yte. Row order of the dataset is taken as time order.

    random: stratified shuffle (neighbouring readings land on both sides: leakage).
    blocks: per class, contiguous BLOCK-row blocks are held out whole (no neighbour leakage inside a block).
    time:   per class, the last TEST_SIZE fraction of rows is the test set (train on the past, test on the future).
    """
    if mode == "random":
        return train_test_split(ds.X, ds.y, test_size=TEST_SIZE, random_state=seed, stratify=ds.y)
    if mode not in SPLIT_MODES:
        raise ValueError(f"Unknown split mode {mode!r}")
    test = np.zeros(len(ds.y), dtype=bool)
    rng = np.random.default_rng(seed)
    for c in ds.classes:
        idx = np.flatnonzero(ds.y == c)
        if mode == "time":
            test[idx[len(idx) - max(1, int(round(len(idx) * TEST_SIZE))) :]] = True
        else:
            n_blocks = int(np.ceil(len(idx) / BLOCK))
            k = min(max(1, int(round(n_blocks * TEST_SIZE))), n_blocks - 1) if n_blocks > 1 else 0
            for b in rng.choice(n_blocks, size=k, replace=False):
                test[idx[b * BLOCK : (b + 1) * BLOCK]] = True
    if not test.any() or test.all():
        raise ValueError("Dataset too small for this split mode.")
    tr = ~test
    if len(set(ds.y[tr])) < len(ds.classes):
        raise ValueError("A class has no training rows under this split.")
    return ds.X[tr], ds.X[test], ds.y[tr], ds.y[test]


@dataclass
class Result:
    family: str
    n_estimators: int
    max_depth: object
    accuracy: float
    macro_f1: float
    trees: int
    nodes: int
    c_bytes: int
    data_bytes: int
    code_bytes: int | None  # measured gcc -Os .text size (x86-64), None if gcc missing
    flash_est: int
    flash_est_q: int  # same model exported with int16 thresholds
    model: object
    cm: np.ndarray

    @property
    def label(self) -> str:
        d = "None" if self.max_depth is None else self.max_depth
        return f"{self.family} n={self.n_estimators} depth={d}"


def gcc_text_bytes(header: str) -> int | None:
    """Compile the header with gcc -Os and return the .text size (function code only)."""
    gcc, size = shutil.which("gcc"), shutil.which("size")
    if not gcc or not size:
        return None
    with tempfile.TemporaryDirectory() as td:
        c = Path(td) / "m.c"
        c.write_text(
            header
            + "\nint tml_entry(const float *x){ float p[TML_N_CLASSES]; tml_predict_proba(x,p); return tml_predict(x); }\n"
        )
        o = Path(td) / "m.o"
        r = subprocess.run(
            [gcc, "-Os", "-std=c99", "-c", str(c), "-o", str(o)], capture_output=True, text=True
        )
        if r.returncode:
            return None
        out = subprocess.run([size, "-A", str(o)], capture_output=True, text=True).stdout
    m = re.search(r"^\.text\s+(\d+)", out, re.M)
    return int(m.group(1)) if m else None


def evaluate(
    family: str, n: int, depth, ds: Dataset, parts=None, seed: int = SEED, mode: str = "random"
) -> Result:
    Xtr, Xte, ytr, yte = parts or split(ds, seed, mode)
    model = make_model(family, n, depth, seed).fit(Xtr, ytr)
    pred = model.predict(Xte)
    ex: ExportResult = export_header(model, ds.feature_names, list(model.classes_), Xtr)
    code = gcc_text_bytes(ex.header)
    exq = export_header(model, ds.feature_names, list(model.classes_), Xtr, quantize=True)
    code_q = gcc_text_bytes(exq.header)
    return Result(
        family,
        n,
        depth,
        float(accuracy_score(yte, pred)),
        float(f1_score(yte, pred, average="macro")),
        ex.n_trees,
        ex.n_nodes,
        ex.c_bytes,
        ex.data_bytes,
        code,
        ex.data_bytes + (code or 0),
        exq.data_bytes + (code_q or 0),
        model,
        confusion_matrix(yte, pred, labels=list(model.classes_)),
    )


def sweep(
    ds: Dataset, families, n_values, depth_values, seed: int = SEED, mode: str = "random"
) -> list[Result]:
    parts = split(ds, seed, mode)
    seen, out = set(), []
    for fam, n, d in itertools.product(families, n_values, depth_values):
        key = (fam, n, gb_depth(d) if fam == "GradientBoosting" else d)
        if key in seen:  # GB collapses several depths onto the same model
            continue
        seen.add(key)
        out.append(evaluate(fam, n, d, ds, parts, seed, mode))
    return out


def pareto_front(results: list[Result]) -> list[Result]:
    """Results not dominated by a smaller-or-equal flash AND higher-or-equal accuracy model."""
    front, best = [], -1.0
    for r in sorted(results, key=lambda r: (r.flash_est, -r.accuracy)):
        if r.accuracy > best:
            front.append(r)
            best = r.accuracy
    return front
