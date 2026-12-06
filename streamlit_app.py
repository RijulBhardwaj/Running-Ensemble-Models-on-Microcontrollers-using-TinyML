"""TinyML Ensemble Studio: train, compare and export tree ensembles that fit a microcontroller."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from tinyml_studio import avr, data, models, subset, verify
from tinyml_studio.compact import compactable
from tinyml_studio.exporter import export_header, feature_scales
from tinyml_studio.plots import confusion_figure, pareto_figure

st.set_page_config(page_title="TinyML Ensemble Studio", page_icon=":material/memory:", layout="wide")

DEPTHS = {"3": 3, "5": 5, "8": 8, "12": 12, "unlimited": None}


@st.cache_resource(show_spinner="Training and generating C for every configuration...")
def run_sweep(key: str, _ds: data.Dataset, families: tuple, ns: tuple, depths: tuple, mode: str):
    return models.sweep(_ds, list(families), list(ns), list(depths), mode=mode)


@st.cache_data(show_spinner="Searching feature subsets...")
def run_subsets(key: str, _ds: data.Dataset, mode: str):
    return subset.search(_ds, mode)


@st.cache_data
def load_csv_builtin(name: str):
    return data.load_builtin(name)


st.title("TinyML Ensemble Studio")
st.caption(
    "Train, compare and export tree ensembles for a microcontroller. Built on the gas-sensor "
    "(MQ-series) dataset of this repo, or your own CSV."
)

# ---------------------------------------------------------------- sidebar: data + sweep settings
with st.sidebar:
    st.header("Dataset")
    src = st.radio("Source", ["Repo dataset", "Upload CSV"], horizontal=True)
    df = target = None
    drop: list[str] = []
    source_key = ""
    if src == "Repo dataset":
        name = st.selectbox("File", list(data.BUILTIN))
        try:
            df, target, drop = load_csv_builtin(name)
            source_key = name
        except FileNotFoundError as e:
            st.error(str(e))
    else:
        up = st.file_uploader("CSV with numeric features and a label column", type="csv")
        if up is not None:
            raw = up.getvalue()
            try:
                df = data.read_upload(raw)
                source_key = "upload-" + hashlib.md5(raw, usedforsecurity=False).hexdigest()
                target = st.selectbox(
                    "Label column", list(df.columns), index=list(df.columns).index(data.guess_target(df))
                )
            except ValueError as e:
                st.error(str(e))
    if df is None:
        st.info("Choose or upload a dataset to start.")
        st.stop()

    default_feats = [c for c in data.guess_features(df, target) if c not in drop]
    feats = st.multiselect("Feature columns", [c for c in df.columns if c != target], default=default_feats)
    try:
        ds = data.build_dataset(df, target, feats, source_key)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    st.header("Sweep")
    fams = st.multiselect("Model families", models.FAMILIES, default=models.FAMILIES)
    ns = st.multiselect("n_estimators", [3, 5, 10, 20, 50, 100], default=[5, 10, 20, 50])
    dsel = st.multiselect("max_depth", list(DEPTHS), default=["3", "5", "8"])
    st.caption("Gradient boosting caps depth at 5 (unlimited -> 3). Soft voting = RF(n) + ET(n) + GB(n/2).")
    board = st.selectbox("Target board", list(models.BOARDS))
    split_mode = st.selectbox(
        "Evaluation split",
        list(models.SPLIT_MODES),
        format_func=models.SPLIT_MODES.get,
        help="Rows are consecutive sensor readings, so a random split leaks neighbouring "
        "readings into training. Blocked and chronological splits do not.",
    )

if not (fams and ns and dsel):
    st.warning("Pick at least one family, one n_estimators and one max_depth in the sidebar.")
    st.stop()

results = run_sweep(
    f"{source_key}|{','.join(feats)}|{target}|{split_mode}",
    ds,
    tuple(fams),
    tuple(sorted(ns)),
    tuple(DEPTHS[d] for d in dsel),
    split_mode,
)
budget = models.BOARDS[board]
n_te = int(round(len(ds.y) * models.TEST_SIZE))

tab_data, tab_cmp, tab_exp, tab_live, tab_sub = st.tabs(
    ["1. Data", "2. Train and compare", "3. Export and verify", "4. Live predictor", "5. Feature subsets"]
)

# ---------------------------------------------------------------- 1. data
with tab_data:
    c1, c2 = st.columns([2, 1])
    with c1:
        st.subheader("Data preview")
        st.dataframe(pd.DataFrame(ds.X, columns=ds.feature_names).assign(label=ds.y).head(200), height=300)
    with c2:
        st.subheader("Class balance")
        vc = pd.Series(ds.y).value_counts()
        st.bar_chart(vc)
    st.write(
        f"{len(ds.y)} rows, {len(ds.feature_names)} features, {len(ds.classes)} classes. "
        f"Split: {int((1 - models.TEST_SIZE) * 100)}/{int(models.TEST_SIZE * 100)} "
        f"(random_state={models.SEED}) under the **{split_mode}** split ({models.SPLIT_MODES[split_mode]}), so every "
        f"score below is measured on {n_te} held-out rows."
    )
    st.caption(
        "Index/serial columns and the duplicate label column of the repo CSVs are excluded from the features automatically."
    )

# ---------------------------------------------------------------- 2. compare
with tab_cmp:
    table = pd.DataFrame(
        [
            {
                "model": r.label,
                "accuracy": r.accuracy,
                "macro_f1": r.macro_f1,
                "trees": r.trees,
                "nodes": r.nodes,
                "C header (B)": r.c_bytes,
                "const data (B)": r.data_bytes,
                "flash est (B)": r.flash_est,
                "flash est int16 (B)": r.flash_est_q,
                "fits board": r.flash_est <= budget,
            }
            for r in results
        ]
    )
    labels = [r.label for r in results]
    fits = [r for r in results if r.flash_est <= budget]
    default = max(fits, key=lambda r: (r.accuracy, -r.flash_est)).label if fits else labels[0]
    sel_label = st.selectbox(
        "Selected model (used on the next tabs)",
        labels,
        index=labels.index(default),
        help="Defaults to the most accurate model that fits the target board.",
    )
    sel = results[labels.index(sel_label)]
    st.session_state["selected"] = sel_label

    st.subheader("Accuracy vs. size (Pareto)")
    st.plotly_chart(pareto_figure(results, budget, board, sel), width="stretch")
    st.caption(
        f"Accuracy on {n_te} held-out rows. Flash estimate = exact bytes of the generated const tables + "
        "`.text` of the generated functions compiled with `gcc -Os` for x86-64 (indicative: AVR code with software "
        "floating point is larger). Red line: the board's program memory; it does not include your own sketch."
    )
    if not fits:
        st.warning(f"No swept model fits {board}. Try fewer trees or a lower max_depth.")
    st.dataframe(
        table.sort_values("accuracy", ascending=False),
        hide_index=True,
        column_config={
            "accuracy": st.column_config.NumberColumn(format="%.4f"),
            "macro_f1": st.column_config.NumberColumn(format="%.4f"),
        },
    )

    m1, m2 = st.columns([1, 1])
    with m1:
        st.subheader(f"Confusion matrix: {sel.label}")
        st.plotly_chart(confusion_figure(sel.cm, list(sel.model.classes_)), width="stretch")
    with m2:
        st.subheader("Held-out scores")
        st.metric("Accuracy", f"{sel.accuracy:.4f}")
        st.metric("Macro F1", f"{sel.macro_f1:.4f}")
        st.caption(
            f"Measured on the {n_te} held-out rows. Rows of this dataset are consecutive sensor readings, so a random "
            "split can be optimistic compared with unseen sessions: switch the evaluation split in the sidebar."
        )

# ---------------------------------------------------------------- 3. export
parts = models.split(ds, mode=split_mode)
with tab_exp:
    sel = results[labels.index(st.session_state.get("selected", labels[0]))]
    quant = st.checkbox(
        "Quantised export: int16 thresholds and integer tree walk",
        value=False,
        help="2 bytes instead of 4 per node and no software-float compares on AVR. Exact when every "
        "feature is an integer (raw ADC counts); otherwise features are scaled and results may differ.",
    )
    LAYOUTS = {
        "none": "Standard (float or int16 tables, float probabilities)",
        "prob8": "Compact: uint8 probability leaves, packed nodes (int16)",
        "vote": "Compact: class-id leaves, packed nodes, majority vote (int16)",
        "vote_code": "Compact: if/else code, class votes, fastest (int16)",
    }
    can_compact = compactable(sel.model)
    layout = st.selectbox(
        "Layout",
        list(LAYOUTS) if can_compact else ["none"],
        format_func=LAYOUTS.get,
        help="Compact layouts (RandomForest / ExtraTrees only) store one byte per leaf and walk packed int16 nodes: "
        "2-3x less flash, 3-15x fewer cycles. Vote layouts may disagree with scikit-learn's soft average on a "
        "percent or so of rows; verify below.",
    )
    quant = quant or layout != "none"
    ex = export_header(
        sel.model, ds.feature_names, list(sel.model.classes_), parts[0], quantize=quant, compact=layout
    )
    st.subheader(f"Export: {sel.label}" + (" (int16)" if quant else ""))
    if layout != "none":
        st.caption(f"Compact layout `{layout}`: const data {ex.data_bytes:,} B.")
    elif quant:
        st.caption(
            "Lossless: all features are integers."
            if ex.exact_int
            else "Some features are not integers: they are scaled to int16, so run the gcc verification below."
        )
    a, b, c, d = st.columns(4)
    a.metric("Trees", ex.n_trees)
    b.metric("Nodes", ex.n_nodes)
    c.metric("C header size", f"{ex.c_bytes / 1024:.1f} KB")
    if layout != "none":
        est = ex.data_bytes + (models.gcc_text_bytes(ex.header) or 0)
    else:
        est = sel.flash_est_q if quant else sel.flash_est
    d.metric(
        "Flash estimate (x86 -Os)",
        f"{est / 1024:.1f} KB",
        "fits" if est <= budget else "too big",
        delta_color="normal" if est <= budget else "inverse",
    )
    st.download_button(
        "Download tml_model.h", ex.header, file_name="tml_model.h", mime="text/x-chdr", type="primary"
    )
    st.subheader("Real ATmega328P numbers (avr-gcc + simavr)")
    if not avr.available():
        st.info(
            "avr-gcc is not installed here (apt: gcc-avr avr-libc binutils-avr libsimavr-dev), so the AVR build is skipped."
        )
    else:
        avr_key = (sel.label, quant, layout, split_mode, source_key, tuple(feats))
        if st.button("Compile for ATmega328P and simulate"):
            try:
                sc = feature_scales(parts[0]) if quant else None
                st.session_state["avr_rep"] = (
                    avr_key,
                    avr.measure(ex.header, verify.pick_rows(parts[1], 32), quant, sc),
                )
            except RuntimeError as e:
                st.error(str(e))
        hit_avr = st.session_state.get("avr_rep")
        if hit_avr and hit_avr[0] == avr_key:
            rep = hit_avr[1]
            k1, k2, k3 = st.columns(3)
            k1.metric(
                "Flash (avr-size)",
                f"{rep.flash_bytes / 1024:.1f} KB",
                f"{rep.flash_bytes / models.BOARDS[board]:.0%} of {board.split(' (')[0]}",
                delta_color="off",
            )
            k2.metric("Static RAM (data+bss)", f"{rep.ram_bytes} B", "stack not included", delta_color="off")
            if rep.cycles_per_inference is not None:
                k3.metric(
                    "Cycles / inference",
                    f"{rep.cycles_per_inference:,.0f}",
                    f"{rep.us_per_inference:,.0f} us at 16 MHz",
                    delta_color="off",
                )
            else:
                k3.caption("Cycle count needs libsimavr-dev; not installed.")
            st.caption(
                "avr-gcc -Os -mmcu=atmega328p; cycles from simavr averaged over 32 held-out rows, loop overhead "
                "subtracted. Excludes your sketch, the Arduino core and sensor reads. Flash = .text + .data."
            )
    with st.expander("Preview header"):
        st.code(ex.header[:3000] + ("\n..." if len(ex.header) > 3000 else ""), language="c")

    st.subheader("Verify against Python (gcc)")
    st.write(
        "Compiles the header with `gcc -Wall -Wextra -Werror` in a tiny harness, runs it on 50 held-out rows and compares "
        "class and probabilities with scikit-learn."
    )
    if st.button("Compile and compare 50 rows"):
        try:
            v = verify.verify(sel.model, ex.header, verify.pick_rows(parts[1], 50))
            msg = (
                f"{v.n_match}/{v.n_rows} predictions identical to scikit-learn; max |probability difference| = {v.max_proba_diff:.2e}. "
                f"Compiler: {v.compiler}. Mismatching rows: {v.mismatches or 'none'}."
            )
            if v.ok:
                st.success(msg)
            elif layout in ("vote", "vote_code", "prob8"):
                st.info("Compact layout: small disagreement with the soft average is expected. " + msg)
            else:
                st.error(msg)
        except RuntimeError as e:
            st.error(str(e))

    st.subheader("Use it in the Arduino sketch")
    st.markdown(f"""
1. Save the download as `tml_model.h` next to your `.ino` (the repo's example is
   `GAS DETECTION ML MODEL + ARDUINO/arduino_code/ensemble_classifier_demo/`; replace its `tml_model.h`).
2. In the sketch: `#include "tml_model.h"`.
3. Build a `float x[TML_N_FEATURES]` in this order: **{", ".join(ds.feature_names)}**, then call
   `int c = tml_predict(x);` and print `TML_CLASS_NAMES[c]`, or `tml_predict_proba(x, p)` for the probabilities.
4. Tables live in flash (`PROGMEM`) on AVR boards. Use the "Real ATmega328P numbers" button above for the avr-gcc
   flash/RAM and simulated cycle count of this exact header (the Arduino IDE adds its core on top).
""")

# ---------------------------------------------------------------- 4. live
with tab_live:
    sel = results[labels.index(st.session_state.get("selected", labels[0]))]
    st.subheader(f"Live predictor: {sel.label}")
    cols = st.columns(2)
    x = []
    for i, f in enumerate(ds.feature_names):
        lo, hi = float(ds.X[:, i].min()), float(ds.X[:, i].max())
        med = float(np.median(ds.X[:, i]))
        if lo == hi:
            hi = lo + 1.0
        integral = bool(np.all(ds.X[:, i] == np.round(ds.X[:, i])))
        with cols[i % 2]:
            x.append(
                st.slider(
                    f, lo, hi, med, step=1.0 if integral else (hi - lo) / 200, key=f"sl_{source_key}_{i}"
                )
            )
    proba = sel.model.predict_proba(np.array([x], dtype=np.float32))[0]
    classes = list(sel.model.classes_)
    st.success(f"Prediction: **{classes[int(np.argmax(proba))]}** ({proba.max():.1%})")
    fig = go.Figure(go.Bar(x=classes, y=proba, marker_color="#2a7de1"))
    fig.update_layout(
        yaxis=dict(range=[0, 1], title="probability"), height=320, margin=dict(l=10, r=10, t=10, b=10)
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("Slider ranges are the min/max of the loaded dataset; the default is each feature's median.")

# ---------------------------------------------------------------- 5. subsets
with tab_sub:
    st.subheader("Which sensors do you actually need?")
    st.write(
        "Scores every sensor subset with a 10-tree, depth-8 random forest on the evaluation split chosen in the "
        "sidebar. Use it to drop sensors (cost, power, ADC pins) and see what accuracy that costs, e.g. MQ2-only hardware."
    )
    if len(ds.feature_names) < 2:
        st.info("Needs at least two features.")
    elif st.button("Search feature subsets"):
        st.session_state["subset_res"] = (
            f"{source_key}|{','.join(feats)}|{split_mode}",
            run_subsets(f"{source_key}|{','.join(feats)}|{target}", ds, split_mode),
        )
    hit = st.session_state.get("subset_res")
    if hit and hit[0] == f"{source_key}|{','.join(feats)}|{split_mode}":
        sres = hit[1]
        bps = subset.best_per_size(sres)
        small = subset.smallest_within(sres, 0.01)
        st.success(
            f"Smallest subset within 1 point of the best: **{small['features']}** ({int(small['k'])} of "
            f"{len(ds.feature_names)} sensors), accuracy {small['accuracy']:.4f}."
        )
        fig = go.Figure(
            go.Scatter(
                x=bps["k"],
                y=bps["accuracy"],
                mode="lines+markers",
                text=bps["features"],
                hovertemplate="%{text}<br>acc %{y:.4f}<extra></extra>",
            )
        )
        fig.update_layout(
            xaxis_title="number of sensors",
            yaxis_title="best held-out accuracy",
            height=320,
            margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig, width="stretch")
        single = sres.table[sres.table["k"] == 1].sort_values("accuracy", ascending=False)
        st.write(
            "Single-sensor accuracy:",
            ", ".join(f"{r.features} {r.accuracy:.3f}" for r in single.itertuples()),
        )
        st.dataframe(
            bps, hide_index=True, column_config={"accuracy": st.column_config.NumberColumn(format="%.4f")}
        )
        st.caption(
            f"Search: {sres.method}. The best subset per size is picked on the same held-out rows it is scored on, "
            "so treat the top numbers as slightly optimistic."
        )
