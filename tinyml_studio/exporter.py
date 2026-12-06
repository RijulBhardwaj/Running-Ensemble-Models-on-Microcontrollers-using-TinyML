"""Export fitted scikit-learn tree ensembles to a single self-contained C header.

Supported: RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier and a
soft-voting VotingClassifier made of those. micromlgen (the exporter the repo README names)
only handles single trees / random forests, so this module generates the C itself for every
family with one uniform layout, which makes the size numbers comparable across families.

Layout (all const data, placed in flash with PROGMEM on AVR):
  FEAT[n]  uint8   feature id of a node, 0xFF = leaf
  THR[n]   float   split threshold (x <= THR goes left); for a leaf it is unused
  AUX[n]   uintN   internal node: index of the right child (left child is node+1, scikit-learn
                   builds trees depth first); leaf: index into the leaf table
  LEAF_P   float   per-leaf class probabilities (forests)
  LEAF_G   float   per-leaf additive score, learning rate folded in (gradient boosting)

Quantised mode (quantize=True): THR becomes int16 (2 bytes instead of 4 per node) and the tree walk
compares integers, which on an AVR avoids software-float compares. Each feature gets a scale S[f]:
S=1 when the training column holds integers that fit int16 (raw ADC counts), where the quantised walk is
exactly equivalent to the float one; otherwise S = 32767/max|x| and the result is approximate (verify it).
The entry point `tml_predict_i16(const int16_t *xq)` takes pre-quantised inputs; the float API still works.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)

LEAF_MARK = 255


@dataclass
class ExportResult:
    header: str
    n_trees: int
    n_nodes: int
    n_leaves: int
    data_bytes: int  # exact size of the const tables, from the C types used
    c_bytes: int  # length of the generated header in bytes
    components: list[str] = field(default_factory=list)
    quantized: bool = False
    exact_int: bool = True  # quantised mode only: every feature is integral and int16-sized (lossless)
    compact: str = "none"  # "vote" / "prob8" for the compact forest layout (see compact.py)


def _f32(v: float) -> float:
    """Largest float32 <= v, so `float32(x) <= t32` equals scikit-learn's `x <= v`."""
    t = np.float32(v)
    if float(t) > v:
        t = np.nextafter(t, np.float32(-np.inf))
    return float(t)


def _fmt(v: float) -> str:
    s = f"{np.float32(v):.9g}"
    if not any(ch in s for ch in ".eEn"):
        s += ".0"
    return s + "f"


def _components(model) -> list[tuple[str, object, float]]:
    """Flatten a model into (kind, estimator, weight) with weights summing to 1."""
    if isinstance(model, VotingClassifier):
        if model.voting != "soft":
            raise ValueError("Only soft voting can be exported.")
        w = np.ones(len(model.estimators_)) if model.weights is None else np.asarray(model.weights, float)
        w = w / w.sum()
        out = []
        for est, wi in zip(model.estimators_, w, strict=True):
            out += [(k, e, wi * ww) for k, e, ww in _components(est)]
        return out
    if isinstance(model, (RandomForestClassifier, ExtraTreesClassifier)):
        return [("forest", model, 1.0)]
    if isinstance(model, GradientBoostingClassifier):
        return [("gb", model, 1.0)]
    raise TypeError(f"Unsupported model type: {type(model).__name__}")


def _gb_init(model: GradientBoostingClassifier, X0: np.ndarray) -> np.ndarray:
    """Initial raw score per output, recovered as decision_function minus the summed tree values."""
    lr = model.learning_rate
    x32 = X0.astype(np.float32)
    raw = np.atleast_1d(model.decision_function(X0)[0]).astype(float)
    tsum = np.zeros(model.estimators_.shape[1])
    for s in range(model.estimators_.shape[0]):
        for k in range(tsum.size):
            t = model.estimators_[s, k].tree_
            tsum[k] += lr * t.value[t.apply(x32)[0], 0, 0]
    return raw - tsum


def feature_scales(X: np.ndarray) -> np.ndarray:
    """Per-feature int16 scale: 1.0 for integral columns that fit int16, else 32767/max|x|."""
    X = np.asarray(X, dtype=np.float64)
    sc = np.ones(X.shape[1])
    for f in range(X.shape[1]):
        col = X[:, f]
        amax = float(np.abs(col).max()) if len(col) else 0.0
        if np.all(col == np.round(col)) and amax <= 32767:
            continue
        sc[f] = 32767.0 / amax if amax > 0 else 1.0
    return sc


def _qthr(t: float, s: float) -> int:
    return int(max(-32768, min(32767, np.floor(t * s))))


def export_header(
    model,
    feature_names: list[str],
    class_names: list[str],
    X_ref: np.ndarray,
    prefix: str = "tml",
    quantize: bool = False,
    compact: str = "none",
) -> ExportResult:
    """Generate the C header. X_ref: training rows, used to recover the GB init score (first row) and,
    with quantize=True, the per-feature int16 scales."""
    if compact != "none":
        from .compact import export_compact

        return export_compact(model, feature_names, class_names, X_ref, compact, prefix)
    comps = _components(model)
    n_feat, n_cls = len(feature_names), len(class_names)
    if n_feat > LEAF_MARK - 1:
        raise ValueError("Too many features for the uint8 feature id.")

    scales = feature_scales(X_ref) if quantize else np.ones(n_feat)
    feat: list[int] = []
    thr: list = []
    aux: list[int] = []
    leaf_p: list[float] = []
    leaf_g: list[float] = []
    roots: list[int] = []
    descr: list[dict] = []
    n_leaves = 0

    for kind, est, w in comps:
        first = len(roots)
        if kind == "forest":
            trees = [(e.tree_, "p", 1.0 / len(est.estimators_)) for e in est.estimators_]
            init = None
        else:
            lr = est.learning_rate
            trees = [(e.tree_, "g", lr) for e in est.estimators_.ravel()]  # stage-major, k fastest
            init = _gb_init(est, X_ref[:1])
        for tree, mode, scale in trees:
            base = len(feat)
            roots.append(base)
            cl, cr = tree.children_left, tree.children_right
            for i in range(tree.node_count):
                if cl[i] == -1:
                    feat.append(LEAF_MARK)
                    thr.append(0.0)
                    if mode == "p":
                        v = tree.value[i, 0, :]
                        v = v / v.sum()
                        aux.append(len(leaf_p) // n_cls)
                        leaf_p.extend(float(a) * scale for a in v)
                    else:
                        aux.append(len(leaf_g))
                        leaf_g.append(float(tree.value[i, 0, 0]) * scale)
                    n_leaves += 1
                else:
                    if cl[i] != i + 1:
                        raise ValueError("Tree is not stored depth-first; cannot use implicit left child.")
                    fi = int(tree.feature[i])
                    feat.append(fi)
                    thr.append(
                        _qthr(float(tree.threshold[i]), scales[fi])
                        if quantize
                        else _f32(float(tree.threshold[i]))
                    )
                    aux.append(base + int(cr[i]))
        d = {"kind": kind, "w": w, "first": first, "count": len(roots) - first}
        if kind == "gb":
            d["init"] = [float(v) for v in init]
            d["kout"] = est.estimators_.shape[1]
            d["stages"] = est.estimators_.shape[0]
        descr.append(d)

    n_nodes = len(feat)
    idx_t, idx_bytes, rd_idx = (
        ("uint16_t", 2, "TML_RD16")
        if max(n_nodes, len(leaf_p) // max(n_cls, 1), len(leaf_g)) < 65536
        else ("uint32_t", 4, "TML_RD32")
    )
    root_t = idx_t

    def arr(name, ctype, vals, fmt=str):
        body = ",".join(fmt(v) for v in vals) if vals else "0"
        n = max(len(vals), 1)
        return f"static const {ctype} {prefix.upper()}_{name}[{n}] PROGMEM = {{{body}}};\n"

    P = prefix.upper()
    thr_bytes = 2 if quantize else 4
    data_bytes = (
        n_nodes * (1 + thr_bytes + idx_bytes) + len(roots) * idx_bytes + 4 * (len(leaf_p) + len(leaf_g))
    )
    for d in descr:
        if d["kind"] == "gb":
            data_bytes += 4 * len(d["init"])
    if quantize:
        data_bytes += 4 * int(np.sum(scales != 1.0))  # only non-unit scales are stored

    out = []
    out.append(
        "/* Generated by TinyML Ensemble Studio. Do not edit by hand.\n"
        f" * model: {type(model).__name__}; trees: {len(roots)}; nodes: {n_nodes}; leaves: {n_leaves}\n"
        f" * const data: {data_bytes} bytes. Input: float x[{n_feat}] in the order below.\n"
        " * features: "
        + ", ".join(feature_names)
        + "\n"
        + (" * int16 thresholds (quantised); also tml_predict_i16(const int16_t *xq).\n" if quantize else "")
        + " * Usage:  int cls = tml_predict(x);  or  tml_predict_proba(x, p);  name = TML_CLASS_NAMES[cls]\n */\n"
    )
    out.append(f"#ifndef {P}_MODEL_H\n#define {P}_MODEL_H\n\n#include <stdint.h>\n#include <math.h>\n\n")
    out.append(
        "#if defined(__AVR__)\n#include <avr/pgmspace.h>\n"
        "#define TML_RD8(p)  pgm_read_byte(p)\n#define TML_RD16(p) pgm_read_word(p)\n"
        "#define TML_RD32(p) pgm_read_dword(p)\n#define TML_RDF(p)  pgm_read_float(p)\n#define TML_RDI16(p) ((int16_t)pgm_read_word(p))\n"
        "#else\n#ifndef PROGMEM\n#define PROGMEM\n#endif\n"
        "#define TML_RD8(p)  (*(p))\n#define TML_RD16(p) (*(p))\n#define TML_RD32(p) (*(p))\n#define TML_RDF(p)  (*(p))\n#define TML_RDI16(p) (*(p))\n#endif\n\n"
    )
    out.append(f"#define {P}_N_FEATURES {n_feat}\n#define {P}_N_CLASSES {n_cls}\n\n")
    names = ",".join('"' + c.replace('"', "'") + '"' for c in class_names)
    out.append(f"static const char *const {P}_CLASS_NAMES[{n_cls}] = {{{names}}};\n\n")
    out.append(arr("FEAT", "uint8_t", feat))
    if quantize:
        out.append(arr("THR", "int16_t", thr))
        if np.any(scales != 1.0):
            out.append(arr("SCALE", "float", [float(v) for v in scales], _fmt))
    else:
        out.append(arr("THR", "float", thr, _fmt))
    out.append(arr("AUX", idx_t, aux))
    out.append(arr("ROOT", root_t, roots))
    if leaf_p:
        out.append(arr("LEAF_P", "float", leaf_p, _fmt))
    if leaf_g:
        out.append(arr("LEAF_G", "float", leaf_g, _fmt))
    for i, d in enumerate(descr):
        if d["kind"] == "gb":
            out.append(arr(f"GBINIT{i}", "float", d["init"], _fmt))

    xt = "int16_t" if quantize else "float"
    thr_rd = "TML_RDI16" if quantize else "TML_RDF"
    core_sfx = "_i16" if quantize else ""
    tdecl = "  uint32_t t;\n" if any(d["kind"] == "forest" for d in descr) else ""
    out.append(f"""
static {idx_t} {prefix}_leaf(const {xt} *x, {idx_t} node) {{
  for (;;) {{
    uint8_t f = TML_RD8(&{P}_FEAT[node]);
    if (f == {LEAF_MARK}) return {rd_idx}(&{P}_AUX[node]);
    node = (x[f] <= {thr_rd}(&{P}_THR[node])) ? (node + 1) : {rd_idx}(&{P}_AUX[node]);
  }}
}}

static void {prefix}_predict_proba{core_sfx}(const {xt} *x, float *proba) {{
  float c[{P}_N_CLASSES];
  uint16_t k;
{tdecl}  for (k = 0; k < {P}_N_CLASSES; k++) proba[k] = 0.0f;
""")
    for i, d in enumerate(descr):
        out.append("  {\n")
        if d["kind"] == "forest":
            out.append(
                f"    for (k = 0; k < {P}_N_CLASSES; k++) c[k] = 0.0f;\n"
                f"    for (t = {d['first']}; t < {d['first'] + d['count']}; t++) {{\n"
                f"      uint32_t lf = {prefix}_leaf(x, {rd_idx}(&{P}_ROOT[t]));\n"
                f"      for (k = 0; k < {P}_N_CLASSES; k++) c[k] += TML_RDF(&{P}_LEAF_P[lf * {P}_N_CLASSES + k]);\n"
                f"    }}\n"
            )
        else:
            ko, st = d["kout"], d["stages"]
            out.append(
                f"    float raw[{ko}];\n    uint32_t s;\n"
                f"    for (k = 0; k < {ko}; k++) raw[k] = TML_RDF(&{P}_GBINIT{i}[k]);\n"
                f"    for (s = 0; s < {st}; s++)\n      for (k = 0; k < {ko}; k++)\n"
                f"        raw[k] += TML_RDF(&{P}_LEAF_G[{prefix}_leaf(x, {rd_idx}(&{P}_ROOT[{d['first']} + s * {ko} + k]))]);\n"
            )
            if ko == 1:
                out.append("    c[1] = 1.0f / (1.0f + expf(-raw[0]));\n    c[0] = 1.0f - c[1];\n")
            else:
                out.append(
                    f"    {{\n      float mx = raw[0], sum = 0.0f;\n"
                    f"      for (k = 1; k < {ko}; k++) if (raw[k] > mx) mx = raw[k];\n"
                    f"      for (k = 0; k < {ko}; k++) {{ c[k] = expf(raw[k] - mx); sum += c[k]; }}\n"
                    f"      for (k = 0; k < {ko}; k++) c[k] /= sum;\n    }}\n"
                )
        out.append(f"    for (k = 0; k < {P}_N_CLASSES; k++) proba[k] += {_fmt(d['w'])} * c[k];\n  }}\n")
    out.append("}\n\n")
    if quantize:
        scl = ("  float s = TML_RDF(&" + P + "_SCALE[f]);\n  v *= s;\n") if np.any(scales != 1.0) else ""
        out.append(f"""static int16_t {prefix}_q(float v, uint8_t f) {{
  (void)f;
{scl}  if (v >= 32767.0f) return 32767;
  if (v <= -32768.0f) return -32768;
  return (int16_t)floorf(v);
}}

static void {prefix}_predict_proba(const float *x, float *proba) {{
  int16_t xq[{P}_N_FEATURES];
  uint8_t f;
  for (f = 0; f < {P}_N_FEATURES; f++) xq[f] = {prefix}_q(x[f], f);
  {prefix}_predict_proba_i16(xq, proba);
}}

static inline int {prefix}_predict_i16(const int16_t *xq) {{
  float p[{P}_N_CLASSES];
  int best = 0, k;
  {prefix}_predict_proba_i16(xq, p);
  for (k = 1; k < {P}_N_CLASSES; k++) if (p[k] > p[best]) best = k;
  return best;
}}

""")
    out.append(f"""static int {prefix}_predict(const float *x) {{
  float p[{P}_N_CLASSES];
  int best = 0, k;
  {prefix}_predict_proba(x, p);
  for (k = 1; k < {P}_N_CLASSES; k++) if (p[k] > p[best]) best = k;
  return best;
}}

#endif /* {P}_MODEL_H */
""")
    header = "".join(out)
    return ExportResult(
        header,
        len(roots),
        n_nodes,
        n_leaves,
        data_bytes,
        len(header.encode()),
        [k for k, _, _ in comps],
        quantize,
        bool(np.all(scales == 1.0)),
    )
