"""Feature-subset search: which sensors can you leave off the board and still classify well?

Exhaustive over every non-empty subset when there are at most EXHAUSTIVE_MAX features, otherwise greedy
forward selection. Every subset is scored on the held-out split chosen by the caller (use a time-based
split for honest numbers) with one fixed small random forest.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from .data import Dataset
from .models import SEED, split

EXHAUSTIVE_MAX = 10


@dataclass
class SubsetResult:
    table: pd.DataFrame  # columns: features, k, accuracy, macro-free, nodes
    method: str


def _score(cols: list[int], parts, n_estimators: int, max_depth, seed: int) -> tuple[float, int]:
    Xtr, Xte, ytr, yte = parts
    m = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, random_state=seed, n_jobs=1)
    m.fit(Xtr[:, cols], ytr)
    return float(accuracy_score(yte, m.predict(Xte[:, cols]))), int(
        sum(e.tree_.node_count for e in m.estimators_)
    )


def search(
    ds: Dataset,
    mode: str = "random",
    n_estimators: int = 10,
    max_depth=8,
    seed: int = SEED,
    max_k: int | None = None,
) -> SubsetResult:
    """Score feature subsets. Returns a table sorted by size then accuracy."""
    parts = split(ds, seed, mode)
    nf = len(ds.feature_names)
    rows = []
    if nf <= EXHAUSTIVE_MAX:
        method = "exhaustive"
        for k in range(1, (max_k or nf) + 1):
            for cols in itertools.combinations(range(nf), k):
                acc, nodes = _score(list(cols), parts, n_estimators, max_depth, seed)
                rows.append((cols, acc, nodes))
    else:
        method = "greedy forward selection"
        chosen: list[int] = []
        for _ in range(min(max_k or nf, nf)):
            best = None
            for f in range(nf):
                if f in chosen:
                    continue
                acc, nodes = _score(chosen + [f], parts, n_estimators, max_depth, seed)
                if best is None or acc > best[1]:
                    best = (chosen + [f], acc, nodes)
            chosen = best[0]
            rows.append((tuple(chosen), best[1], best[2]))
    df = pd.DataFrame(
        {
            "features": [", ".join(ds.feature_names[i] for i in c) for c, _, _ in rows],
            "k": [len(c) for c, _, _ in rows],
            "accuracy": [a for _, a, _ in rows],
            "nodes": [n for _, _, n in rows],
        }
    ).sort_values(["k", "accuracy"], ascending=[True, False], ignore_index=True)
    return SubsetResult(df, method)


def best_per_size(res: SubsetResult) -> pd.DataFrame:
    return res.table.sort_values("accuracy", ascending=False).groupby("k", as_index=False).first()


def smallest_within(res: SubsetResult, tol: float = 0.01) -> pd.Series:
    """Smallest subset whose accuracy is within `tol` of the best subset found."""
    best = res.table["accuracy"].max()
    ok = res.table[res.table["accuracy"] >= best - tol]
    return ok.sort_values(["k", "accuracy"], ascending=[True, False]).iloc[0]
