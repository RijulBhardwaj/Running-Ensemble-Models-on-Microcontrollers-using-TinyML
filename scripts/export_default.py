"""Regenerate the firmware header from the bundled 7-sensor dataset (random forest, 10 trees, depth 8).

python scripts/export_default.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tinyml_studio import data, models  # noqa: E402
from tinyml_studio.exporter import export_header  # noqa: E402

OUT = ROOT / "GAS DETECTION ML MODEL + ARDUINO" / "arduino_code" / "ensemble_classifier_demo" / "tml_model.h"

name = next(iter(data.BUILTIN))
df, target, _ = data.load_builtin(name)
ds = data.build_dataset(df, target, data.guess_features(df, target), name)
parts = models.split(ds)
r = models.evaluate("RandomForest", 10, 8, ds, parts)
ex = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0])
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(ex.header)
print(
    f"{r.label}: held-out accuracy {r.accuracy:.4f}, nodes {ex.n_nodes}, const data {ex.data_bytes} B -> {OUT}"
)
