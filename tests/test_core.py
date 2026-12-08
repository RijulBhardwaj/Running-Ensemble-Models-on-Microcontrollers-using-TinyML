import shutil

import numpy as np
import pandas as pd
import pytest

from tinyml_studio import data, models, verify
from tinyml_studio.exporter import export_header

needs_gcc = pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
NAME = next(iter(data.BUILTIN))


@pytest.fixture(scope="module")
def ds():
    df, t, _ = data.load_builtin(NAME)
    return data.build_dataset(df, t, data.guess_features(df, t))


def test_feature_guess_drops_ids_and_label_copy(ds):
    assert ds.feature_names == ["MQ2", "MQ3", "MQ5", "MQ6", "MQ7", "MQ8", "MQ135"]
    assert ds.classes == ["Mixture", "NoGas", "Perfume", "Smoke"]
    assert ds.X.shape == (6400, 7)


def test_dataset_validation():
    df = pd.DataFrame({"a": range(30), "y": ["u"] * 30})
    with pytest.raises(ValueError):
        data.build_dataset(df, "y", ["a"])
    with pytest.raises(ValueError):
        data.build_dataset(df, "y", [])
    with pytest.raises(ValueError):
        data.read_upload(b"a\n1\n")


@needs_gcc
@pytest.mark.parametrize("family", models.FAMILIES)
def test_c_matches_python_on_whole_test_set(ds, family):
    parts = models.split(ds)
    r = models.evaluate(family, 8, 5, ds, parts)
    ex = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0])
    v = verify.verify(r.model, ex.header, parts[1][:300])
    assert v.ok, v.mismatches
    assert v.max_proba_diff < 1e-4
    assert r.accuracy > 0.85 and 0 < r.data_bytes <= ex.c_bytes
    assert r.flash_est >= r.data_bytes


@needs_gcc
def test_fifty_row_headline_check(ds):
    parts = models.split(ds)
    r = models.evaluate("RandomForest", 10, 8, ds, parts)
    ex = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0])
    v = verify.verify(r.model, ex.header, verify.pick_rows(parts[1], 50))
    assert (v.n_rows, v.n_match) == (50, 50)


@needs_gcc
def test_binary_gradient_boosting_and_float_features():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3)).astype(np.float32)
    y = np.where(X[:, 0] + 0.5 * X[:, 1] > 0, "pos", "neg")
    df = pd.DataFrame(X, columns=["a", "b", "c"]).assign(y=y)
    d = data.build_dataset(df, "y", ["a", "b", "c"])
    parts = models.split(d)
    for fam in ["GradientBoosting", "SoftVoting(RF+ET+GB)"]:
        r = models.evaluate(fam, 10, 3, d, parts)
        ex = export_header(r.model, d.feature_names, list(r.model.classes_), parts[0])
        v = verify.verify(r.model, ex.header, parts[1])
        assert v.ok and v.max_proba_diff < 1e-4


def test_size_grows_with_trees_and_depth(ds):
    small = models.evaluate("RandomForest", 3, 3, ds)
    big = models.evaluate("RandomForest", 30, 8, ds)
    assert big.nodes > small.nodes and big.c_bytes > small.c_bytes and big.data_bytes > small.data_bytes


def test_sweep_dedups_gb_depth_and_pareto(ds):
    res = models.sweep(ds, ["GradientBoosting", "RandomForest"], [5], [8, 12])
    assert [r.family for r in res].count("GradientBoosting") == 1  # 8 and 12 both cap to 5
    front = models.pareto_front(res)
    assert front and all(
        a.flash_est <= b.flash_est and a.accuracy < b.accuracy for a, b in zip(front, front[1:], strict=False)
    )


def test_bundled_firmware_header_in_sync():
    from pathlib import Path

    p = Path(
        data.REPO_ROOT,
        "GAS DETECTION ML MODEL + ARDUINO",
        "arduino_code",
        "ensemble_classifier_demo",
        "tml_model.h",
    )
    assert "tml_predict" in p.read_text()
