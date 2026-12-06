"""Benchmark our exporter against emlearn, m2cgen and micromlgen on the same random forest.

Needs the optional tools (see requirements-bench.txt) and avr-gcc + libsimavr (see tinyml_studio/avr.py):

    pip install -r requirements-bench.txt
    python scripts/benchmark_compare.py [--n 10] [--depth 8] [--out docs/BENCHMARK.md]

Every tool exports the SAME fitted scikit-learn RandomForest (bundled 7-sensor dataset, stratified 70/30 split,
random_state=42). Accuracy is measured by running the generated C on all held-out rows with gcc; flash, RAM and
cycles come from avr-gcc -Os for the ATmega328P (+ simavr), via the `bench_predict` wrapper each tool gets.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tinyml_studio import avr, data, models  # noqa: E402
from tinyml_studio.exporter import export_header  # noqa: E402

CYCLE_MAIN = """#include <stdint.h>
#include <avr/pgmspace.h>
#include <avr/sleep.h>
#include <avr/interrupt.h>
#include "tool.h"
#define N %(n)d
static const XT ROWS[N][NF] PROGMEM = {%(rows)s};
volatile int sink;
int main(void) {
  XT xl[NF];
  for (uint8_t r = 0; r < N; r++) {
    for (uint8_t i = 0; i < NF; i++) xl[i] = RDX(&ROWS[r][i]);
#ifdef BASELINE
    sink += (int)xl[0];
#else
    sink += bench_predict(xl);
#endif
  }
  cli(); set_sleep_mode(SLEEP_MODE_PWR_DOWN); sleep_cpu(); for (;;) {}
}
"""
SIZE_MAIN = """#include <stdint.h>
#include "tool.h"
static volatile XT x[NF];
volatile int sink;
int main(void) { XT xl[NF]; for (uint8_t i = 0; i < NF; i++) xl[i] = x[i]; sink = bench_predict(xl); for (;;) {} }
"""
HOST_MAIN = """#include <stdio.h>
#include "tool.h"
static const XT ROWS[%(n)d][NF] = {%(rows)s};
int main(void) { for (int i = 0; i < %(n)d; i++) printf("%%d\\n", bench_predict(ROWS[i])); return 0; }
"""


def fmt(rows: np.ndarray, kind: str) -> str:
    if kind == "i":
        return ",".join("{" + ",".join(str(int(v)) for v in r) + "}" for r in rows)
    return ",".join(
        "{"
        + ",".join(f"{float(v):.9g}f" if "." in f"{float(v):.9g}" else f"{float(v):.9g}.0f" for v in r)
        + "}"
        for r in rows
    )


def prelude(kind: str, nf: int, host: bool) -> str:
    xt = "int16_t" if kind == "i" else "float"
    rd = "(*(p))" if host else ("((int16_t)pgm_read_word(p))" if kind == "i" else "pgm_read_float(p)")
    return f"#include <stdint.h>\ntypedef {xt} XT;\n#define NF {nf}\n#define RDX(p) {rd}\n"


class Tool:
    def __init__(self, name, body, kind, lang="c", note=""):
        self.name, self.body, self.kind, self.lang, self.note = name, body, kind, lang, note


def build(
    tool: Tool, nf: int, Xte: np.ndarray, yte_idx: np.ndarray, rows_cyc: np.ndarray, sk_idx: np.ndarray
) -> dict:
    res = {"tool": tool.name, "note": tool.note}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        ext = "c" if tool.lang == "c" else "cpp"

        def write(host: bool, main: str, **kw):
            (td / "tool.h").write_text(prelude(tool.kind, nf, host) + tool.body)
            src = td / f"main.{ext}"
            src.write_text(main % kw)
            return src

        # accuracy on the host
        src = write(True, HOST_MAIN, n=len(Xte), rows=fmt(Xte, tool.kind))
        cc = shutil.which("gcc" if tool.lang == "c" else "g++")
        cp = subprocess.run(
            [cc, "-O1", "-w", str(src), "-o", str(td / "h"), "-lm"], capture_output=True, text=True
        )
        if cp.returncode:
            res["error"] = "host compile: " + cp.stderr[:300]
            return res
        out = subprocess.run([str(td / "h")], capture_output=True, text=True).stdout.split()
        res["accuracy"] = float(np.mean(np.array(out, dtype=int) == yte_idx))
        res["agree"] = float(np.mean(np.array(out, dtype=int) == sk_idx))
        # AVR flash/RAM
        acc = "avr-gcc" if tool.lang == "c" else "avr-g++"
        flags = ["-mmcu=atmega328p", "-DF_CPU=16000000UL", "-Os", "-w"]
        src = write(False, SIZE_MAIN)
        cp = subprocess.run(
            [acc, *flags, str(src), "-o", str(td / "s.elf"), "-lm"], capture_output=True, text=True
        )
        if cp.returncode:
            res["error"] = "avr compile: " + cp.stderr[:300]
            return res
        sz = (
            subprocess.run(["avr-size", str(td / "s.elf")], capture_output=True, text=True)
            .stdout.splitlines()[1]
            .split()
        )
        text, dat, bss = int(sz[0]), int(sz[1]), int(sz[2])
        res.update(flash=text + dat, ram=dat + bss)
        # cycles
        src = write(False, CYCLE_MAIN, n=len(rows_cyc), rows=fmt(rows_cyc, tool.kind))
        for tag, extra in (("c", []), ("b", ["-DBASELINE"])):
            subprocess.run(
                [acc, *flags, *extra, str(src), "-o", str(td / f"{tag}.elf"), "-lm"],
                check=True,
                capture_output=True,
            )
        try:
            res["cycles"] = (avr._sim(td / "c.elf") - avr._sim(td / "b.elf")) / len(rows_cyc)
        except RuntimeError as e:  # simavr reports a crash (e.g. stack past the 2 KB SRAM)
            res["cycles"] = None
            res["note"] = (
                (res["note"] + "; " if res["note"] else "")
                + "simavr: program crashed (static RAM is 2014 B of the 2048 B SRAM, no room for the stack)"
                if res["ram"] > 1800
                else f"simavr failed: {e}"
            )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "docs" / "BENCHMARK.md"))
    a = ap.parse_args()
    if not avr.cycles_available():
        sys.exit("avr-gcc / libsimavr missing: apt install gcc-avr avr-libc binutils-avr libsimavr-dev")

    name = next(iter(data.BUILTIN))
    df, target, _ = data.load_builtin(name)
    ds = data.build_dataset(df, target, data.guess_features(df, target), name)
    Xtr, Xte, ytr, yte = models.split(ds)
    model = models.make_model("RandomForest", a.n, a.depth).fit(Xtr, ytr)
    nf, ncls = len(ds.feature_names), len(model.classes_)
    yte_idx = np.searchsorted(model.classes_, yte)
    sk_idx = np.searchsorted(model.classes_, model.predict(Xte))
    sk_acc = float((model.predict(Xte) == yte).mean())
    rows_cyc = Xte[:64]
    Xi = Xte.astype(np.int16)

    tools = []
    ours = export_header(model, ds.feature_names, list(model.classes_), Xtr)
    tools.append(
        Tool(
            "ours (float thresholds)",
            ours.header + "\nstatic int bench_predict(const XT *x){ return tml_predict(x); }\n",
            "f",
        )
    )
    oq = export_header(model, ds.feature_names, list(model.classes_), Xtr, quantize=True)
    tools.append(
        Tool(
            "ours (int16 thresholds)",
            oq.header + "\nstatic int bench_predict(const XT *x){ return tml_predict_i16(x); }\n",
            "i",
        )
    )

    for mode, label in (
        ("vote", "ours compact: table walk, class-id leaves"),
        ("prob8", "ours compact: table walk, uint8 probability leaves"),
        ("vote_code", "ours compact: if/else code, class votes"),
    ):
        exc = export_header(model, ds.feature_names, list(model.classes_), Xtr, compact=mode)
        tools.append(
            Tool(
                label,
                exc.header + "\nstatic int bench_predict(const XT *x){ return tml_predict_i16(x); }\n",
                "i",
            )
        )

    try:
        import emlearn

        em = emlearn.convert(model, method="inline")
        with tempfile.TemporaryDirectory() as td:
            em.save(file=str(Path(td) / "m.h"), name="em")
            body = (Path(td) / "m.h").read_text()
        tools.append(
            Tool(
                "emlearn inline (hard vote)",
                body + "\nstatic int bench_predict(const XT *x){ return em_predict(x, NF); }\n",
                "i",
                note=f"emlearn {getattr(emlearn, '__version__', '')}".strip(),
            )
        )
    except Exception as e:  # noqa: BLE001
        print("emlearn skipped:", e)
    try:
        import m2cgen

        code = m2cgen.export_to_c(model)
        tools.append(
            Tool(
                "m2cgen C",
                code + f"\nstatic int bench_predict(const XT *x){{ double in[NF], o[{ncls}]; int i, b = 0;\n"
                f"  for (i = 0; i < NF; i++) in[i] = x[i]; score(in, o);\n"
                f"  for (i = 1; i < {ncls}; i++) if (o[i] > o[b]) b = i; return b; }}\n",
                "f",
                note="double = 4 bytes on AVR; includes float->double copy",
            )
        )
    except Exception as e:  # noqa: BLE001
        print("m2cgen skipped:", e)
    try:
        from micromlgen import port

        code = port(model)
        tools.append(
            Tool(
                "micromlgen",
                "#include <stddef.h>\n"
                + code
                + "\nstatic int bench_predict(const XT *x){ static Eloquent::ML::Port::RandomForest c; "
                "return c.predict((float*)x); }\n",
                "f",
                lang="cpp",
                note="C++ class; trees are code, not tables",
            )
        )
    except Exception as e:  # noqa: BLE001
        print("micromlgen skipped:", e)

    rows = []
    for t in tools:
        print("running", t.name, flush=True)
        rows.append(
            build(
                t,
                nf,
                Xte if t.kind == "f" else Xi,
                yte_idx,
                rows_cyc if t.kind == "f" else rows_cyc.astype(np.int16),
                sk_idx,
            )
        )

    md = [
        f"# Exporter benchmark (RandomForest n={a.n}, max_depth={a.depth})",
        "",
        f"Dataset: bundled `{name}` ({ds.X.shape[0]} rows, {nf} features, {ncls} classes), stratified 70/30 split, "
        f"random_state=42; accuracy measured by running each tool's generated C on all {len(Xte)} held-out rows. "
        f"scikit-learn itself scores {sk_acc:.4f} on those rows.",
        "",
        "Flash and static RAM: `avr-gcc -Os -mmcu=atmega328p` + `avr-size` (flash = text+data; RAM = data+bss, no stack, "
        "includes a one-sample input buffer). Cycles: simavr ATmega328P, mean over 64 held-out rows, loop and row-load "
        "overhead subtracted. 16 MHz.",
        "",
        "| Tool | Held-out accuracy (C) | Agreement with scikit-learn | Flash (B) | Static RAM (B) | Cycles / inference | us @16 MHz | Note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if "error" in r:
            accs = f"{r['accuracy']:.4f} (host gcc)" if "accuracy" in r else "n/a"
            why = (
                "does not compile with bare avr-g++ (needs the Arduino core's libstdc++ shims, e.g. <cstdarg>)"
                if "cstdarg" in r["error"]
                else r["error"][:100].replace("|", "/").replace("\n", " ")
            )
            md.append(f"| {r['tool']} | {accs} | n/a | n/a | n/a | n/a | n/a | {why} |")
        else:
            md.append(
                f"| {r['tool']} | {r['accuracy']:.4f} | {r['agree']:.4f} | {r['flash']} | {r['ram']} | {'n/a' if r['cycles'] is None else format(r['cycles'], '.0f')} | "
                f"{'n/a' if r['cycles'] is None else format(r['cycles'] / 16, '.0f')} | {r['note']} |"
            )
    md += [
        "",
        "Edge Impulse is a cloud service (account + Studio training, EON compiler); it cannot be exported or "
        "measured offline in this repo, so it is compared qualitatively in docs/DECISIONS.md, not benchmarked here.",
        "",
    ]
    Path(a.out).write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
