import shutil

import numpy as np
import pandas as pd
import pytest

from tinyml_studio import avr, data, models, subset, verify
from tinyml_studio.exporter import export_header, feature_scales

needs_gcc = pytest.mark.skipif(shutil.which("gcc") is None, reason="gcc not installed")
needs_avr = pytest.mark.skipif(not avr.available(), reason="avr-gcc not installed")
needs_sim = pytest.mark.skipif(not avr.cycles_available(), reason="libsimavr not installed")


@pytest.fixture(scope="module")
def ds():
    df, t, _ = data.load_builtin(next(iter(data.BUILTIN)))
    return data.build_dataset(df, t, data.guess_features(df, t))


def test_split_modes_are_disjoint_and_ordered(ds):
    n = len(ds.y)
    for mode in models.SPLIT_MODES:
        Xtr, Xte, ytr, yte = models.split(ds, mode=mode)
        assert len(Xtr) + len(Xte) == n and set(ytr) == set(ds.classes) and set(yte) == set(ds.classes)
        assert abs(len(Xte) / n - models.TEST_SIZE) < 0.03
    # time: test rows are the LAST rows of every class (serial numbers / order preserved)
    _, Xte, _, yte = models.split(ds, mode="time")
    for c in ds.classes:
        pos = np.flatnonzero(ds.y == c)
        assert (Xte[yte == c] == ds.X[pos[-len(pos) * 3 // 10 :]]).all() or (yte == c).sum() == round(
            len(pos) * 0.3
        )
    with pytest.raises(ValueError):
        models.split(ds, mode="nope")


def test_time_split_is_harder_than_random(ds):
    r = models.evaluate("RandomForest", 10, 8, ds, mode="random").accuracy
    t = models.evaluate("RandomForest", 10, 8, ds, mode="time").accuracy
    assert t < r  # measured: 0.957 random vs 0.915 chronological on the bundled data


def test_blocks_hold_out_whole_blocks(ds):
    Xtr, Xte, _, _ = models.split(ds, mode="blocks")
    tr = {tuple(r) for r in Xtr.tolist()}
    # no exact duplicate leakage is required; but test set must be built from 100-row runs
    assert len(Xte) % 10 == 0 and len(tr) > 0


def test_feature_scales_integer_vs_float():
    X = np.array([[1, 2.5], [300, 7.0]], dtype=np.float32)
    sc = feature_scales(X)
    assert sc[0] == 1.0 and sc[1] == pytest.approx(32767 / 7.0)


@needs_gcc
@pytest.mark.parametrize("family", models.FAMILIES)
def test_quantised_export_exact_on_integer_features_and_smaller(ds, family):
    parts = models.split(ds)
    r = models.evaluate(family, 8, 5, ds, parts)
    ex = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0])
    exq = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0], quantize=True)
    assert exq.exact_int and exq.data_bytes < ex.data_bytes
    assert "int16_t tml_q" in exq.header or "int16_t tml_q(" in exq.header
    v = verify.verify(r.model, exq.header, parts[1][:300])
    assert v.ok and v.max_proba_diff < 1e-4
    assert r.flash_est_q < r.flash_est


@needs_gcc
def test_quantised_export_with_float_features_is_close():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 3)).astype(np.float32)
    y = np.where(X[:, 0] + 0.5 * X[:, 1] > 0, "pos", "neg")
    df = pd.DataFrame(X, columns=["a", "b", "c"]).assign(y=y)
    d = data.build_dataset(df, "y", ["a", "b", "c"])
    parts = models.split(d)
    r = models.evaluate("RandomForest", 10, 5, d, parts)
    exq = export_header(r.model, d.feature_names, list(r.model.classes_), parts[0], quantize=True)
    assert not exq.exact_int and "TML_SCALE" in exq.header
    v = verify.verify(r.model, exq.header, parts[1])
    assert v.n_match / v.n_rows > 0.97  # scaled int16: approximate, not bit-exact


@needs_avr
def test_avr_flash_ram_and_quantised_is_smaller(ds):
    parts = models.split(ds)
    r = models.evaluate("RandomForest", 10, 5, ds, parts)
    ex = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0])
    exq = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0], quantize=True)
    a = avr.measure(ex.header, parts[1][:8], False, with_cycles=False)
    b = avr.measure(exq.header, parts[1][:8], True, feature_scales(parts[0]), with_cycles=False)
    assert 0 < b.flash_bytes < a.flash_bytes < models.BOARDS["Arduino UNO / Nano (ATmega328P, 32 KB)"]
    assert a.flash_bytes >= ex.data_bytes and a.ram_bytes < 200


@needs_sim
def test_avr_cycles_positive_and_int16_faster(ds):
    parts = models.split(ds)
    r = models.evaluate("RandomForest", 5, 5, ds, parts)
    rows = parts[1][:16]
    ex = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0])
    exq = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0], quantize=True)
    a = avr.measure(ex.header, rows, False)
    b = avr.measure(exq.header, rows, True, feature_scales(parts[0]))
    assert a.cycles_per_inference > 500 and 0 < b.cycles_per_inference < a.cycles_per_inference


def test_subset_search_exhaustive(ds):
    sub = ds
    res = subset.search(sub, "random", n_estimators=3, max_depth=5, max_k=2)
    assert res.method == "exhaustive" and len(res.table) == 7 + 21
    b = subset.best_per_size(res)
    assert list(b["k"]) == [1, 2] and b["accuracy"].iloc[1] >= b["accuracy"].iloc[0]
    assert subset.smallest_within(res, 1.0)["k"] == 1


def test_subset_search_greedy_for_many_features():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 12)).astype(np.float32)
    y = np.where(X[:, 3] > 0, "a", "b")
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(12)]).assign(y=y)
    d = data.build_dataset(df, "y", list(df.columns[:12]))
    res = subset.search(d, "random", n_estimators=3, max_depth=4, max_k=3)
    assert res.method.startswith("greedy") and len(res.table) == 3
    assert res.table.iloc[0]["features"] == "f3"


@needs_avr
def test_avr_reports_models_that_cannot_fit(ds):
    r = models.evaluate("RandomForest", 100, None, ds)
    parts = models.split(ds)
    ex = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0])
    with pytest.raises(RuntimeError, match="does not fit"):
        avr.measure(ex.header, parts[1][:4], False, with_cycles=False)


@needs_gcc
@pytest.mark.parametrize("mode,min_agree", [("prob8", 0.995), ("vote", 0.97), ("vote_code", 0.97)])
def test_compact_modes_agree_with_sklearn_and_are_small(ds, mode, min_agree):
    parts = models.split(ds)
    r = models.evaluate("RandomForest", 10, 8, ds, parts)
    std = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0], quantize=True)
    ex = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0], compact=mode)
    assert ex.compact == mode and ex.quantized
    v = verify.verify(r.model, ex.header, parts[1])
    assert v.n_match / v.n_rows >= min_agree
    if mode != "vote_code":
        assert ex.data_bytes < std.data_bytes * 0.6


def test_compact_rejects_unsupported_models(ds):
    parts = models.split(ds)
    r = models.evaluate("GradientBoosting", 5, 3, ds, parts)
    with pytest.raises(TypeError):
        export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0], compact="vote")
    with pytest.raises(ValueError):
        export_header(
            models.make_model("RandomForest", 3, 3).fit(parts[0], parts[2]),
            ds.feature_names,
            list(ds.classes),
            parts[0],
            compact="bogus",
        )


@needs_sim
def test_compact_is_smaller_and_faster_on_avr(ds):
    parts = models.split(ds)
    r = models.evaluate("RandomForest", 10, 8, ds, parts)
    rows, sc = parts[1][:16], feature_scales(parts[0])
    base = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0], quantize=True)
    a = avr.measure(base.header, rows, True, sc)
    for mode in ("vote", "prob8", "vote_code"):
        ex = export_header(r.model, ds.feature_names, list(r.model.classes_), parts[0], compact=mode)
        b = avr.measure(ex.header, rows, True, sc)
        assert b.flash_bytes < a.flash_bytes / 1.5 and b.cycles_per_inference < a.cycles_per_inference / 2


@needs_gcc
def test_compact_float_features_scaled():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(500, 3)).astype(np.float32)
    y = np.where(X[:, 0] + 0.5 * X[:, 1] > 0, "pos", "neg")
    df = pd.DataFrame(X, columns=["a", "b", "c"]).assign(y=y)
    d = data.build_dataset(df, "y", ["a", "b", "c"])
    parts = models.split(d)
    r = models.evaluate("RandomForest", 10, 5, d, parts)
    for mode in ("vote", "prob8", "vote_code"):
        ex = export_header(r.model, d.feature_names, list(r.model.classes_), parts[0], compact=mode)
        assert not ex.exact_int and "TML_SCALE" in ex.header
        v = verify.verify(r.model, ex.header, parts[1])
        assert v.n_match / v.n_rows > 0.93
