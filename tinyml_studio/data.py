"""Dataset loading for the gas-sensor CSVs shipped with the repo, or a user upload."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "GAS DETECTION ML MODEL + ARDUINO" / "dataset"

# name -> (file, target column, columns that must never be used as features)
BUILTIN = {
    "Gas_Sensors_Measurements.csv (7 MQ sensors, 4 classes)": (
        "Gas_Sensors_Measurements.csv",
        "Gas",
        ["Serial Number", "Corresponding gaseus state"],
    ),
    "MQ2_Readings.csv (MQ2 only, 4 classes)": (
        "MQ2_Readings.csv",
        "Gas",
        ["Serial No.", "Gaseus state"],
    ),
}

_ID_LIKE = re.compile(r"(^|[^a-z])(serial|index|idx|id|no\.?|number|row)([^a-z]|$)", re.I)
MAX_FEATURES = 254  # the exported C code stores feature ids in a uint8 (255 = leaf marker)


@dataclass
class Dataset:
    X: np.ndarray  # float32, shape (n, f)
    y: np.ndarray  # str labels
    feature_names: list[str]
    classes: list[str]
    source: str


def load_builtin(name: str) -> tuple[pd.DataFrame, str, list[str]]:
    fname, target, drop = BUILTIN[name]
    path = DATA_DIR / fname
    if not path.exists():
        raise FileNotFoundError(f"Bundled dataset not found: {path}")
    return pd.read_csv(path), target, drop


def read_upload(raw: bytes) -> pd.DataFrame:
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI
        raise ValueError(f"Could not parse the file as CSV: {exc}") from exc
    if df.shape[1] < 2 or len(df) < 20:
        raise ValueError("Need at least 2 columns and 20 rows.")
    return df


def guess_target(df: pd.DataFrame) -> str:
    """Prefer a column named Gas/label/class/target, else a low-cardinality non-numeric one."""
    for c in df.columns:
        if str(c).strip().lower() in {"gas", "label", "class", "target", "y"}:
            return c
    cands = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= 20]
    return cands[0] if cands else df.columns[-1]


def guess_features(df: pd.DataFrame, target: str) -> list[str]:
    """Numeric columns, excluding the target and index/serial-like columns."""
    out = []
    for c in df.columns:
        if c == target or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if _ID_LIKE.search(str(c)):
            continue
        out.append(c)
    return out


def build_dataset(df: pd.DataFrame, target: str, features: list[str], source: str = "") -> Dataset:
    if not features:
        raise ValueError("Select at least one numeric feature column.")
    if len(features) > MAX_FEATURES:
        raise ValueError(f"At most {MAX_FEATURES} features are supported by the exporter.")
    if target in features:
        raise ValueError("The target column cannot also be a feature.")
    sub = df[features + [target]].dropna()
    for c in features:
        if not pd.api.types.is_numeric_dtype(sub[c]):
            raise ValueError(f"Feature '{c}' is not numeric.")
    y = sub[target].astype(str).to_numpy()
    classes = sorted(set(y))
    if len(classes) < 2:
        raise ValueError("The target needs at least 2 classes.")
    counts = pd.Series(y).value_counts()
    if counts.min() < 4:
        raise ValueError(f"Class '{counts.idxmin()}' has fewer than 4 rows; cannot split/stratify.")
    return Dataset(sub[features].to_numpy(dtype=np.float32), y, list(map(str, features)), classes, source)
