<div align="center">

<table>
<tr>
<td width="170" align="center"><img src="assets/mascot.svg" width="140" alt="Cartoon sniffing robot holding a microcontroller chip, with green gas wisps nearby."></td>
<td>
<h1>Running Ensemble Models on Microcontrollers (TinyML)</h1>
<b>MQ2 sensor, Arduino UNO and a SIM800 module that texts you when gas shows up.</b><br>
<b>A Random Forest gas-type classifier trained offline.</b>
</td>
</tr>
</table>

<p align="center">
<a href="#quickstart"><img src="https://img.shields.io/badge/QUICK_START-RUN_IT-22C55E?style=for-the-badge&labelColor=0D1117" alt="QUICK START: RUN IT"></a>
<a href="#results"><img src="https://img.shields.io/badge/RF_ACCURACY-0.98-10B981?style=for-the-badge&labelColor=0D1117" alt="RF ACCURACY: 0.98"></a>
<img src="https://img.shields.io/badge/PYTHON-3.11_VERIFIED-3776AB?style=for-the-badge&labelColor=0D1117" alt="PYTHON: 3.11 VERIFIED">
<a href="LICENSE"><img src="https://img.shields.io/badge/LICENSE-MIT-F59E0B?style=for-the-badge&labelColor=0D1117" alt="LICENSE: MIT"></a>
<img src="https://img.shields.io/badge/STACK-ARDUINO_%2B_SCIKIT--LEARN-00979D?style=for-the-badge&labelColor=0D1117" alt="STACK: ARDUINO + SCIKIT-LEARN">
</p>
<p align="center">
<img src="https://img.shields.io/badge/Arduino_UNO-00979D?style=flat&logo=arduino&logoColor=white" alt="Arduino UNO">
<img src="https://img.shields.io/badge/MQ2-475569?style=flat" alt="MQ2">
<img src="https://img.shields.io/badge/SIM800-0F766E?style=flat" alt="SIM800">
<img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white" alt="scikit-learn">
<img src="https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white" alt="pandas">
<img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white" alt="TensorFlow">
</p>
<!-- LIVE_DEMO -->

<img src="https://readme-typing-svg.demolab.com/?font=Fira+Code&color=22C55E&background=0D1117&width=600&center=true&vCenter=true&lines=python+EDA%2Fmain.py" alt="Animated terminal line typing: python EDA/main.py">

<img src="assets/story.svg" width="100%" alt="Comic strip: a gas-sniffing robot worries about invisible leaks, builds an MQ2 plus Arduino plus SIM800 alert system, and a Random Forest reaches 0.98 accuracy offline.">

<p><a href="#features">Features</a> · <a href="#architecture">Architecture</a> · <a href="#quickstart">Quickstart</a> · <a href="#results">Results</a> · <a href="#roadmap">Roadmap</a></p>

<img src="assets/banner.svg" alt="Gas-leak detector: MQ2 sensor to Arduino UNO to SIM800 SMS alert, plus an offline Random Forest gas-type classifier with 0.98 accuracy." width="900">

</div>

[![CI](https://github.com/RijulBhardwaj/running-ensemble-models-on-microcontrollers-using-tinyml/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RijulBhardwaj/running-ensemble-models-on-microcontrollers-using-tinyml/actions/workflows/ci.yml) [![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/running-ensemble-models-on-microcontrollers-using-tinyml&branch=main&mainModule=streamlit_app.py)

**Running Ensemble Models on Microcontrollers (TinyML)** is two things in one repository. The first is an MQ2-based gas-leak alarm built on an Arduino UNO that sends an SMS (and places a call) through a SIM800 GSM module when readings cross a threshold. The second is **TinyML Ensemble Studio**, a Streamlit app that answers the question the alarm raises: a 100-tree Random Forest trained on the 7-sensor MQ dataset is far too big for a 32 KB UNO, so which ensemble actually fits, how fast does it run, and how accurate is it under an honest evaluation?

**Live app:** [TinyML Ensemble Studio on Streamlit](https://rijulbhardwaj-running-ensemble-models-on--streamlit-app-hoq6vq.streamlit.app/)

## Features

- **Gas alarm firmware** (`arduino_code/finalcode.ino`): reads the MQ2 on A0, derives leak-severity, fire-risk, flammability and gas-type labels from threshold rules, and on high fire risk drives a servo, relay and buzzer and sends an SMS plus a call through a SIM800 using AT commands.
- **Offline gas-type classifier** (`EDA/main.py`): a 100-tree Random Forest on a 7-sensor MQ dataset, reaching 0.98 accuracy on a stratified held-out split.
- **Ensemble Studio**: trains RandomForest, ExtraTrees, GradientBoosting and a soft-voting ensemble over a grid of sizes, then plots accuracy against flash on a Pareto chart.
- **Real C export with verification**: generates a C header for any trained model and checks it against scikit-learn with `gcc -Wall -Wextra -Werror`.
- **Real ATmega328P numbers**: flash and static RAM from `avr-size` and cycles per inference from simavr, instead of x86 guesses.
- **Compact and int16 layouts**, **honest random/blocked/chronological splits**, **sensor-subset search** and a **benchmark against emlearn, m2cgen and micromlgen**.

## Use cases

- **Embedded or IoT engineer** with a sensor dataset who must decide which model fits the chip already in the product, before buying a bigger MCU or moving to a cloud tool.
- **Bill-of-materials reduction:** find which sensors can be left off the board using the exhaustive subset search.
- **Home, workshop or small-industry safety:** a low-cost gas alarm that texts and calls a phone when no one is on site.
- **Student or researcher** comparing ensemble families under tight flash and RAM budgets, with a gcc-verified match to scikit-learn.

## Screenshots

![Train and compare: accuracy vs flash Pareto chart](docs/screenshots/compare.png)

![Export and verify: generated C header size and flash fit](docs/screenshots/export.png)

## Architecture

The alarm hardware and its Python-side tooling:

```mermaid
flowchart LR
  MQ2["MQ2 gas sensor"] -->|analog A0| UNO["Arduino UNO"]
  UNO -->|"AT commands, pins 2 and 3"| SIM["SIM800 GSM"]
  SIM --> SMS["SMS alert to phone"]
  UNO --> BZ["Buzzer pin 8"]
  UNO --> RL["Relay pin 9"]
  UNO --> SV["Servo pin 10"]
  UNO -->|"serial 9600"| PC["PC: Python scripts"]
  PC --> RF["Random Forest classifier"]
```

The Studio pipeline, mapped to `tinyml_studio/`:

```mermaid
flowchart LR
  D["data.py: load CSV"] --> M["models.py: train and compare"]
  M --> E["exporter.py and compact.py: C header"]
  E --> V["verify.py: gcc check vs scikit-learn"]
  E --> A["avr.py: avr-gcc size and simavr cycles"]
  M --> P["plots.py: accuracy vs flash Pareto"]
  D --> SS["subset.py: sensor-subset search"]
```

## Hardware

| Part | Arduino UNO pin |
|---|---|
| MQ2 gas sensor (analog out) | A0 |
| SIM800 (software serial) | 2 and 3 (`SIM800_TX`, `SIM800_RX`) |
| Buzzer | 8 |
| Relay | 9 |
| Servo | 10 |

![Wiring diagram: MQ2 to A0, SIM800 to D2/D3, buzzer to D8, relay to D9, servo to D10 on an Arduino UNO, SIM800 on its own 5V supply](assets/wiring.svg)

The MQ2 responds to LPG, methane, ammonia, alcohol, benzene and smoke. The SIM800 is a quad-band GSM/GPRS module and needs its own external supply, because the UNO 5 V rail cannot source its current bursts. The alert number is the `PHONE_1` constant in the sketch; replace the placeholder before flashing. The sketch's PPM conversion is a placeholder (`voltage * 100`) and its thresholds are example values: calibrate them (the MQ-2 datasheet is `dataset/MQ-2.pdf`, and `test2PPM+Calculation.py` sketches the RS/R0 to PPM calculation) before relying on it.

## TinyML Ensemble Studio

### What it does

Entry point `streamlit_app.py`, logic in `tinyml_studio/`:

1. Load the repo CSVs or upload your own (numeric features + a label column).
2. Train RandomForest, ExtraTrees, GradientBoosting and a soft-voting ensemble (RF + ET + GB) over a grid of
   `n_estimators` and `max_depth`; accuracy, macro F1 and a confusion matrix on a stratified 30 % held-out split (`random_state=42`).
3. Generate real C for every configuration and report C header bytes, tree/node counts and a flash estimate, then
   plot an accuracy-vs-flash Pareto chart against the board's flash.
4. Live predictor: one slider per feature, prediction and class probabilities.
5. Download `tml_model.h`, with instructions for the Arduino sketch, and verify it: the header is compiled with
   `gcc -Wall -Wextra -Werror` in a small harness and its class and probabilities are compared with scikit-learn on 50 rows.

### How the export works

`micromlgen` only handles single trees and random forests, so
`tinyml_studio/exporter.py` generates the C itself for all four families with one layout: `uint8` feature ids,
`float` thresholds and a `uint16` right-child/leaf index per node (left child is the next node), leaf tables in `PROGMEM`
on AVR. Thresholds are rounded down to the nearest float32 so `x <= t` matches scikit-learn exactly.

### Measured numbers

Measured on the bundled `Gas_Sensors_Measurements.csv`, 1,920 held-out rows, stratified 70/30, `random_state=42`; reproduce in the app or with `python -m pytest`:

| Model | Held-out accuracy | Flash estimate |
|---|---|---|
| GradientBoosting n=50 depth=3 (best that fits a UNO in the default sweep) | 0.957 | 27.1 KB |
| RandomForest n=10 depth=8 (shipped in the firmware demo) | 0.957 | 16.4 KB |
| GradientBoosting n=50 depth=5 | 0.974 | 88.6 KB (does not fit a UNO) |
| RandomForest n=100 unlimited depth | 0.974 | 460 KB |

Flash estimate = exact bytes of the generated const tables + `.text` of the generated functions from `gcc -Os` for
x86-64 (indicative x86 number; the real avr-gcc/avr-size numbers are in the Upgrades section below).
The C-vs-Python check passes on 50 rows (exact class agreement, max probability difference about 1e-7) for all four
families, and on up to 300 rows in the test suite.

### Firmware demo

`GAS DETECTION ML MODEL + ARDUINO/arduino_code/ensemble_classifier_demo/` holds a sketch and a generated
`tml_model.h` (regenerate with `python scripts/export_default.py`). `re_implementation.c` now includes `tml_model.h`
instead of the non-existent `RandomForestModel.h`; the rest of that file is a design sketch that still calls an undefined
`riskModel` and was never compiled. The generated header is compiled with avr-gcc for the ATmega328P (see Upgrades below); the Arduino sketch itself was not built with the Arduino core or flashed.

### Upgrades: honest splits, real AVR numbers, int16 export, subset search

**Why it matters.** An embedded or IoT engineer who has a sensor dataset and must decide which model fits the
chip they already ship, before they buy a bigger MCU or move to a cloud tool. The app answers three expensive questions in
minutes: does it fit (real avr-gcc flash/RAM), is it fast enough (simulated cycles), and which sensors can I leave off the BOM
(subset search) while using an evaluation that does not flatter the model.

**What v2 adds** (all measured, all tested):

1. **Real ATmega328P numbers.** `tinyml_studio/avr.py` compiles the header with `avr-gcc -Os -mmcu=atmega328p`, reports
   flash and static RAM from `avr-size`, and runs it in simavr for cycles per inference (loop overhead subtracted).
2. **int16 quantised export** (`export_header(..., quantize=True)`, checkbox in the app). 2-byte thresholds and an integer
   tree walk. Lossless on integer features such as raw ADC counts (verified identical to scikit-learn); scaled and approximate otherwise.
3. **Honest splits.** `random` (the old default), `blocks` (whole 100-row blocks held out) and `time` (last 30 % of each class).
   The bundled CSV holds one 1,600-row session per class, so a session-grouped split is impossible (it would remove a whole class);
   the chronological split is the strictest available.
4. **Feature-subset search.** Exhaustive over all 127 sensor subsets (greedy above 10 features), best accuracy per size, and
   the smallest subset within 1 point of the best.
5. **Benchmark against emlearn, m2cgen, micromlgen** (`scripts/benchmark_compare.py`, results in `docs/BENCHMARK.md`).

**Before to after** (bundled 7-sensor CSV, RandomForest n=10 depth=8, 1,920 held-out rows):

| Evaluation | Accuracy | Note |
|---|---|---|
| Random stratified split (old, only option) | 0.957 | neighbouring readings leak into training |
| Blocked (100-row blocks) | 0.944 | |
| Chronological (last 30 % per class) | 0.915 | strictest; GradientBoosting n=50 depth=3 falls from 0.957 to 0.751 |

| Same model | Flash | Static RAM | Cycles / inference |
|---|---|---|---|
| RF n=10 d=8, float (old x86 estimate: 16.8 KB) | 17,510 B avr-size | 30 B | about 12,800 (800 us at 16 MHz) |
| RF n=10 d=8, int16 thresholds | 15,296 B (-13 %) | 16 B | about 9,400 (-26 %) |
| GB n=50 d=3, float (old estimate 27.8 KB) | 29,548 B | 30 B | about 116,700 (7.3 ms) |
| GB n=50 d=3, int16 | 23,630 B (-20 %) | 16 B | about 81,700 |

Sensor subsets (RF n=10 d=8, picked on the same held-out rows, so slightly optimistic): MQ2 alone reaches 0.596 (random),
0.456 (blocked), 0.465 (chronological); 4 sensors get within a point of all 7 (0.957 random, 0.942 blocked, 0.918 chronological).
So the repo's MQ2-only hardware cannot tell the four gas states apart reliably; add at least MQ3/MQ6/MQ7/MQ8-class sensors.

**Versus other tools** (details and caveats in `docs/BENCHMARK.md`; same forest, ATmega328P, simavr): emlearn's inline
hard-vote trees are far smaller and faster (7.0 KB, about 1,100 cycles) at 0.947 vs our 0.957, because ours stores float class
probabilities per leaf. m2cgen needs 2,014 B of static RAM (the UNO has 2,048) and crashes in simulation; micromlgen's C++ does
not compile with bare avr-g++. Edge Impulse is cloud-only and was not benchmarked. Our edge: soft-voting ensembles and
gradient boosting that those tools do not export, probabilities, and a gcc-verified match to scikit-learn.

**Compact layouts (RandomForest / ExtraTrees, Export tab "Layout").** Packed 5-byte nodes with int16 thresholds, one byte per
leaf, integer vote accumulation, plus an if/else code layout with int16 immediates. Same forest, ATmega328P (avr-gcc -Os, simavr),
1,920 held-out rows:

| Export | Flash | Cycles | Agreement with scikit-learn | Held-out accuracy |
|---|---|---|---|---|
| Standard int16 (before) | 15,296 B | 9,304 | 100 % | 0.9568 |
| Compact: uint8 probability leaves | 8,100 B | 4,029 | 100 % | 0.9568 |
| Compact: class-id leaves (hard vote) | 5,882 B | 3,140 | 99.0 % | 0.9531 |
| Compact: if/else code, class votes | 5,502 B | 659 | 99.0 % | 0.9531 |
| emlearn 0.23.2 inline (hard vote) | 7,034 B | 1,094 | 97.7 % | 0.9469 |

The old 12k-cycle walk was dominated by soft-float leaf accumulation and three separate flash reads per node; the packed
walk with integer votes removes both, and the code layout removes the table reads entirely. Hard-vote layouts can differ from
the soft average on about 1 % of rows.

**Run the AVR parts locally:** `apt install gcc-avr avr-libc binutils-avr libsimavr-dev` (the app degrades gracefully without them).
Benchmark: `pip install -r requirements-bench.txt && python scripts/benchmark_compare.py`.

## Quickstart

### Studio

```bash
pip install -r requirements.txt      # Python 3.13; gcc on PATH for the size and verify features
streamlit run streamlit_app.py
```

Open `http://localhost:8501`, pick a dataset in the sidebar, then use tabs 2 and 3. Regenerate the demo header with `python scripts/export_default.py`.

### Gas-type classifier

Verified on Python 3.11, pandas 2.2, scikit-learn 1.5:

```bash
cd "GAS DETECTION ML MODEL + ARDUINO"
pip install -r requirements.txt
python EDA/main.py
```

### Firmware

Open `arduino_code/finalcode.ino` in the Arduino IDE, set `PHONE_1`, select board Arduino UNO and upload. It needs the `Servo` and `SoftwareSerial` libraries, bundled with the IDE. The sketch itself was not re-flashed when this README was refreshed.

### Deploy (Streamlit Community Cloud)

[![Deploy to Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RijulBhardwaj/running-ensemble-models-on-microcontrollers-using-tinyml&branch=main&mainModule=streamlit_app.py) Main file `streamlit_app.py`, branch `main`, Python 3.13. `packages.txt` installs gcc and the AVR toolchain. No secrets are needed.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
ruff check .
```

The AVR compile and simulate tests need `gcc-avr`, `avr-libc` and `libsimavr-dev`, which CI installs (`.github/workflows/ci.yml`: ruff plus pytest).

## Results

Gas-type classifier, measured with `python EDA/main.py`.

Random Forest on `dataset/Gas_Sensors_Measurements.csv`, 70/30 split, `random_state=42`, 1,920 test rows:

| Class | Precision | Recall |
|---|---|---|
| Mixture | 1.00 | 1.00 |
| NoGas | 0.97 | 0.95 |
| Perfume | 0.95 | 0.96 |
| Smoke | 1.00 | 1.00 |

Overall accuracy 0.98. This is an offline evaluation on a public dataset, not a field test of the hardware. The shipped Arduino sketch uses threshold rules; the new Studio exports a forest/ensemble header and a demo sketch for the board, but it was not flashed in this work.

## Limitations

- Rows of the dataset are consecutive readings, so a random split is optimistic for new sessions.
- The model needs all 7 sensors but the repo hardware only wires the MQ2 (A0); the `MQ2_Readings.csv` option trains on that sensor alone.
- Flash, static RAM and cycles are now measured with avr-gcc + simavr (Upgrades section); stack use and the Arduino core are not included.
- The offline 0.98 is on a public dataset, not a field test; the shipped alarm sketch uses threshold rules, not the model.
- `re_implementation.c` is a design sketch that was never compiled.

## Project structure

```text
GAS DETECTION ML MODEL + ARDUINO/
  EDA/                      Random Forest training and threshold derivation (main.py)
  arduino_code/             finalcode.ino (full firmware), mq2_gas_sensor.ino,
                            ensemble_classifier_demo/ (sketch + generated tml_model.h)
  Implementation 1/         Serial-to-Flask data logging experiment
  dataset/                  MQ sensor CSVs and the MQ-2 datasheet (MQ-2.pdf)
  test1.py, test2.py        Serial + decision-tree experiments
  test2PPM+Calculation.py   RS/R0 to PPM calculation sketch with plot
  tflite_implement.py       TensorFlow experiment
  re_implementation.c       C re-implementation of the sketch (design sketch)
streamlit_app.py            TinyML Ensemble Studio entry point
tinyml_studio/              data, models, C exporter, compact layouts, AVR and gcc verification
tests/, scripts/            pytest suite, header generator and benchmark script
docs/                       Screenshots, BENCHMARK.md, DECISIONS.md
assets/                     README mascot, banner, story and wiring diagram
```

## Roadmap

- Flash the exported ensemble on a real UNO to confirm the simavr cycle count (avr-gcc flash/RAM and simavr cycles are done).
- Calibrate the PPM conversion against a reference gas.
- Add further sensors beyond the MQ2 so the on-board model can tell gas states apart.

## Data and licences

Code is MIT (see `LICENSE`). The gas-sensor CSVs under `GAS DETECTION ML MODEL + ARDUINO/dataset/` are the datasets shipped in this repository.

<!-- ai-profile:start -->
## Author

Built by **Rijul Bhardwaj**, AI Engineer at Accion Labs (Bengaluru, India).

[Portfolio](https://personal-website.rijul-ec21.workers.dev/) · [GitHub](https://github.com/RijulBhardwaj) · [LinkedIn](https://www.linkedin.com/in/rijul-bhardwaj-22206629a)

To cite this project, use **Cite this repository** on the GitHub page (from `CITATION.cff`).
<!-- ai-profile:end -->
