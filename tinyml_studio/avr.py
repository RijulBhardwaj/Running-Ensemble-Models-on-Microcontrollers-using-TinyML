"""Real AVR numbers for an exported header: avr-gcc/avr-size for flash and static RAM, simavr for cycles.

Everything targets the ATmega328P (Arduino UNO / Nano) at 16 MHz, compiled with `avr-gcc -Os`.
Needs `avr-gcc`, `avr-libc` (apt: gcc-avr avr-libc binutils-avr) and, for cycle counts, `libsimavr-dev`.
Static RAM = .data + .bss (the stack and your own sketch are not included). Flash = .text + .data image.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

MCU = "atmega328p"
F_CPU = 16_000_000
RUNNER_SRC = Path(__file__).with_name("avr_runner.c")
TIMEOUT = 120


@dataclass
class AvrReport:
    flash_bytes: int
    ram_bytes: int
    text: int
    data: int
    bss: int
    cycles_per_inference: float | None  # mean over the rows used, harness loop cost subtracted
    us_per_inference: float | None
    n_rows: int
    quantized: bool
    compiler: str


def available() -> bool:
    return bool(shutil.which("avr-gcc") and shutil.which("avr-size"))


@lru_cache(maxsize=1)
def _runner() -> str | None:
    """Compile the simavr driver once; None when libsimavr is not installed."""
    gcc = shutil.which("gcc")
    if not gcc:
        return None
    out = Path(tempfile.gettempdir()) / "tinyml_studio_avr_runner"
    cp = subprocess.run(
        [gcc, "-O1", str(RUNNER_SRC), "-o", str(out), "-lsimavr", "-lm"],
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
    )
    return str(out) if cp.returncode == 0 else None


def cycles_available() -> bool:
    return available() and _runner() is not None


def _compile(src: Path, out: Path, defs: tuple[str, ...] = ()) -> None:
    cmd = [
        "avr-gcc",
        f"-mmcu={MCU}",
        f"-DF_CPU={F_CPU}UL",
        "-Os",
        "-std=gnu99",
        "-Wall",
        *defs,
        str(src),
        "-o",
        str(out),
        "-lm",
    ]
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
    if cp.returncode:
        if "too large" in cp.stderr or "will not fit" in cp.stderr or "overflowed" in cp.stderr:
            raise RuntimeError(
                "This model does not fit the ATmega328P (a table exceeds the AVR address space)."
            )
        raise RuntimeError("avr-gcc failed:\n" + cp.stderr[:600])


SIZE_MAIN = """#include <stdint.h>
#include "tml_model.h"
#ifdef TML_Q
static volatile int16_t x[TML_N_FEATURES];
#else
static volatile float x[TML_N_FEATURES];
#endif
volatile int sink;
int main(void) {
#ifdef TML_Q
  int16_t xl[TML_N_FEATURES];
#else
  float xl[TML_N_FEATURES];
#endif
  for (uint8_t i = 0; i < TML_N_FEATURES; i++) xl[i] = x[i];
#ifdef TML_Q
  sink = tml_predict_i16(xl);
#else
  sink = tml_predict(xl);
#endif
  for (;;) {}
}
"""

CYCLE_MAIN = """#include <stdint.h>
#include <avr/sleep.h>
#include <avr/interrupt.h>
#include "tml_model.h"
#define N %(n)d
#ifdef TML_Q
typedef int16_t XT;
static const int16_t ROWS[N][TML_N_FEATURES] PROGMEM = {%(rows)s};
#define RDX(p) ((int16_t)pgm_read_word(p))
#else
typedef float XT;
static const float ROWS[N][TML_N_FEATURES] PROGMEM = {%(rows)s};
#define RDX(p) pgm_read_float(p)
#endif
volatile int sink;
int main(void) {
  XT xl[TML_N_FEATURES];
  for (uint8_t r = 0; r < N; r++) {
    for (uint8_t i = 0; i < TML_N_FEATURES; i++) xl[i] = RDX(&ROWS[r][i]);
#ifdef BASELINE
    sink += (int)xl[0];
#elif defined(TML_Q)
    sink += tml_predict_i16(xl);
#else
    sink += tml_predict(xl);
#endif
  }
  cli();
  set_sleep_mode(SLEEP_MODE_PWR_DOWN);
  sleep_cpu();
  for (;;) {}
}
"""


def _fmt_rows(rows: np.ndarray, quant: bool, scales: np.ndarray | None) -> str:
    out = []
    for r in rows:
        if quant:
            v = np.floor(np.asarray(r, dtype=np.float64) * (scales if scales is not None else 1.0))
            out.append("{" + ",".join(str(int(np.clip(a, -32768, 32767))) for a in v) + "}")
        else:
            out.append(
                "{"
                + ",".join(
                    f"{float(a):.9g}f" if any(c in f"{float(a):.9g}" for c in ".e") else f"{float(a):.9g}.0f"
                    for a in r
                )
                + "}"
            )
    return ",".join(out)


def _sim(elf: Path) -> int:
    runner = _runner()
    if not runner:
        raise RuntimeError("libsimavr not available (apt: libsimavr-dev).")
    cp = subprocess.run([runner, str(elf)], capture_output=True, text=True, timeout=TIMEOUT)
    if cp.returncode:
        raise RuntimeError(f"simavr run failed (rc={cp.returncode}).")
    return int(cp.stdout.strip().splitlines()[-1])


def measure(
    header: str,
    rows: np.ndarray,
    quantized: bool = False,
    scales: np.ndarray | None = None,
    with_cycles: bool = True,
) -> AvrReport:
    """Compile `header` for the ATmega328P; return flash/RAM and mean cycles per inference over `rows`."""
    if not available():
        raise RuntimeError("avr-gcc not found (apt: gcc-avr avr-libc binutils-avr).")
    defs = ("-DTML_Q",) if quantized else ()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "tml_model.h").write_text(header)
        (td / "size.c").write_text(SIZE_MAIN)
        _compile(td / "size.c", td / "size.elf", defs)
        sz = subprocess.run(["avr-size", str(td / "size.elf")], capture_output=True, text=True).stdout
        m = re.search(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+\d+\s+[0-9a-f]+", sz, re.M)
        if not m:
            raise RuntimeError("could not parse avr-size output")
        text, data, bss = map(int, m.groups())
        cyc = us = None
        n = len(rows)
        if with_cycles and cycles_available() and n:
            (td / "cyc.c").write_text(CYCLE_MAIN % {"n": n, "rows": _fmt_rows(rows, quantized, scales)})
            _compile(td / "cyc.c", td / "cyc.elf", defs)
            _compile(td / "cyc.c", td / "base.elf", (*defs, "-DBASELINE"))
            cyc = (_sim(td / "cyc.elf") - _sim(td / "base.elf")) / n
            us = cyc / F_CPU * 1e6
    return AvrReport(
        text + data,
        data + bss,
        text,
        data,
        bss,
        cyc,
        us,
        len(rows),
        quantized,
        shutil.which("avr-gcc") or "avr-gcc",
    )
