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

## 📰 News

- **2026-12-03**: Illustrated README: mascot, comic strip and badge grid.
- **2026-12-03**: README polish, requirements and gitignore added; committed venv untracked (PR #1).
- **2025-02-17**: Firmware, Random Forest scripts and datasets imported.


## TinyML Ensemble Studio (Streamlit app)

**Problem.** The repo trains a 100-tree Random Forest on a 7-sensor MQ gas dataset, but a forest of that size
(about 470 KB of generated tables, see below) cannot run on the 32 KB Arduino UNO, and there was no tool to find
out what does fit. **For** embedded engineers who must pick an ensemble that fits their board.

**What it does** (`streamlit_app.py`, logic in `tinyml_studio/`):

1. Load the repo CSVs or upload your own (numeric features + a label column).
2. Train RandomForest, ExtraTrees, GradientBoosting and a soft-voting ensemble (RF + ET + GB) over a grid of
   `n_estimators` and `max_depth`; accuracy, macro F1 and a confusion matrix on a stratified 30 % held-out split (`random_state=42`).
3. Generate real C for every configuration and report C header bytes, tree/node counts and a flash estimate, then
   plot an accuracy-vs-flash Pareto chart against the board's flash.
4. Live predictor: one slider per feature, prediction and class probabilities.
5. Download `tml_model.h`, with instructions for the Arduino sketch, and verify it: the header is compiled with
   `gcc -Wall -Wextra -Werror` in a small harness and its class and probabilities are compared with scikit-learn on 50 rows.

**How the export works.** `micromlgen` (named in the old roadmap) only handles single trees and random forests, so
`tinyml_studio/exporter.py` generates the C itself for all four families with one layout: `uint8` feature ids,
`float` thresholds and a `uint16` right-child/leaf index per node (left child is the next node), leaf tables in `PROGMEM`
on AVR. Thresholds are rounded down to the nearest float32 so `x <= t` matches scikit-learn exactly.

**Measured numbers** (bundled `Gas_Sensors_Measurements.csv`, 1,920 held-out rows, stratified 70/30, `random_state=42`;
reproduce in the app or with `python -m pytest`):

| Model | Held-out accuracy | Flash estimate |
|---|---|---|
| GradientBoosting n=50 depth=3 (best that fits a UNO in the default sweep) | 0.957 | 27.1 KB |
| RandomForest n=10 depth=8 (shipped in the firmware demo) | 0.957 | 16.4 KB |
| GradientBoosting n=50 depth=5 | 0.974 | 88.6 KB (does not fit a UNO) |
| RandomForest n=100 unlimited depth | 0.974 | 460 KB |

Flash estimate = exact bytes of the generated const tables + `.text` of the generated functions from `gcc -Os` for
x86-64 (indicative; it is not an avr-gcc measurement and excludes your sketch, Serial, and AVR soft-float code).
The C-vs-Python check passes on 50 rows (exact class agreement, max probability difference about 1e-7) for all four
families, and on up to 300 rows in the test suite.

**Firmware.** `GAS DETECTION ML MODEL + ARDUINO/arduino_code/ensemble_classifier_demo/` holds a sketch and a generated
`tml_model.h` (regenerate with `python scripts/export_default.py`). `re_implementation.c` now includes `tml_model.h`
instead of the non-existent `RandomForestModel.h`; the rest of that file is a design sketch that still calls an undefined
`riskModel` and was never compiled. The sketch and header were not compiled with avr-gcc or flashed in this work (no AVR toolchain here).

**Limitations.** Rows of the dataset are consecutive readings, so a random split is optimistic for new sessions.
The model needs all 7 sensors but the repo hardware only wires the MQ2 (A0); the `MQ2_Readings.csv` option trains on that sensor alone.
Estimates are for flash only: RAM use and inference time were not measured.

**Run locally**

```bash
pip install -r requirements.txt      # Python 3.13; needs gcc on PATH for the size/verify features
streamlit run streamlit_app.py
pip install -r requirements-dev.txt && python -m pytest
```

**Deploy.** share.streamlit.io, main file `streamlit_app.py` (`packages.txt` installs gcc).

## Features (original firmware)

- MQ2 gas sensor read on an Arduino UNO (analog pin A0), with threshold-based severity, fire-risk and flammability labels (`arduino_code/finalcode.ino`).
- SMS alert and call through a SIM800 GSM module using AT commands; buzzer, relay and servo outputs.
- Random Forest (100 trees) gas-type classifier trained on a 7-sensor MQ dataset (`EDA/main.py`).
- Serial-to-Flask logging experiment (`Implementation 1/`) and a small TensorFlow experiment (`tflite_implement.py`).

## Architecture

```mermaid
flowchart LR
  MQ2[MQ2 gas sensor] -->|analog A0| UNO[Arduino UNO]
  UNO -->|AT commands, pins 2/3| SIM[SIM800 GSM]
  SIM --> SMS[SMS alert to phone]
  UNO --> BZ[Buzzer pin 8]
  UNO --> RL[Relay pin 9]
  UNO --> SV[Servo pin 10]
  UNO -->|serial 9600| PC[PC: Python scripts]
  PC --> RF[Random Forest classifier]
```

## Hardware BOM and pin table (from `arduino_code/finalcode.ino`)

| Part | Arduino UNO pin |
|---|---|
| MQ2 gas sensor (analog out) | A0 |
| SIM800 (software serial) | 2 and 3 (`SIM800_TX`, `SIM800_RX`) |
| Buzzer | 8 |
| Relay | 9 |
| Servo | 10 |

![Wiring diagram: MQ2 to A0, SIM800 to D2/D3, buzzer to D8, relay to D9, servo to D10 on an Arduino UNO, SIM800 on its own 5V supply](assets/wiring.svg)

SIM800 needs its own external supply (the UNO 5 V rail cannot source its current bursts). The alert number is the `PHONE_1` constant in the sketch; replace the placeholder before flashing.

## Quickstart

Machine-learning part (verified on Python 3.11, pandas 2.2, scikit-learn 1.5):

```bash
cd "GAS DETECTION ML MODEL + ARDUINO"
pip install -r requirements.txt
python EDA/main.py
```

Firmware: open `arduino_code/finalcode.ino` in the Arduino IDE, set `PHONE_1`, select board Arduino UNO, upload. Needs the `Servo` and `SoftwareSerial` libraries (bundled with the IDE). The sketch itself was not re-flashed for this README.

## Results

Measured with `python EDA/main.py`.

Random Forest on `dataset/Gas_Sensors_Measurements.csv`, 70/30 split, `random_state=42`, 1,920 test rows:

| Class | Precision | Recall |
|---|---|---|
| Mixture | 1.00 | 1.00 |
| NoGas | 0.97 | 0.95 |
| Perfume | 0.95 | 0.96 |
| Smoke | 1.00 | 1.00 |

Overall accuracy 0.98. This is an offline evaluation on a public dataset, not a field test of the hardware. The shipped Arduino sketch uses threshold rules; the new Studio exports a forest/ensemble header and a demo sketch for the board, but it was not flashed in this work.

## Project structure

```
GAS DETECTION ML MODEL + ARDUINO/
  EDA/                  Random Forest training and threshold derivation (main.py)
  arduino_code/         finalcode.ino (full firmware), mq2_gas_sensor.ino
  Implementation 1/     Serial-to-Flask data logging experiment
  dataset/              MQ sensor CSVs and MQ-2 datasheet
  test1.py, test2.py    Serial + decision-tree experiments
  tflite_implement.py   TensorFlow experiment
  re_implementation.c   C re-implementation of the sketch
streamlit_app.py        TinyML Ensemble Studio entry point
tinyml_studio/          data, models, C exporter, gcc verification
tests/, scripts/        pytest suite, firmware header generator
```

## Roadmap

- Flash the exported ensemble on a real UNO and measure RAM and latency (the generator is done; avr-gcc verification is not).
- Add a wiring diagram image (the `/hardware` folder referenced below does not exist yet).
- Calibrate the PPM conversion against a reference gas.

---

# Detailed design notes (original write-up)

# Gas Leakage Detector Using GSM & Arduino with SMS Alert

This repository contains the complete design, implementation, and documentation for a **Gas Leakage Detection System** that leverages an **Arduino UNO microcontroller**, a **SIM800 GSM module**, and an **MQ2 gas sensor**. The system continuously monitors harmful gas levels in residential, commercial, or industrial settings and automatically alerts users via SMS when dangerous thresholds are exceeded. A **16x2 LCD display** provides real-time visual feedback of gas concentrations.

---

## Table of Contents

- [Introduction](#introduction)
- [Project Motivation](#project-motivation)
- [System Overview](#system-overview)
- [Key Components](#key-components)
- [Working Mechanism](#working-mechanism)
- [Flowchart & Block Diagram](#flowchart--block-diagram)
- [Literature Review Summary](#literature-review-summary)
- [Implementation Details](#implementation-details)
- [Flexibility & Scalability](#flexibility--scalability)
- [Practical Applications and Benefits](#practical-applications-and-benefits)
- [Setup and Usage](#setup-and-usage)
- [Future Enhancements](#future-enhancements)
- [License](#license)

---

## Introduction

Gas leaks present significant safety hazards due to their potential to cause explosions, fires, and toxic inhalation. Traditional detection methods—such as manual inspections and basic alarms—are not always reliable, especially during off-hours or in remote locations. This project introduces an **automated system** that not only detects gas leaks in real time but also provides immediate SMS alerts to ensure rapid response.

---

## Project Motivation

- **Safety Concerns:** Gas leaks from LPG, methane, and other volatile compounds can lead to catastrophic incidents.
- **Need for Automation:** Manual monitoring is insufficient; an automated, continuously running system can prevent severe accidents.
- **Remote Notification:** Integration of GSM ensures that even when users are not on-site, they receive timely alerts.

---

## System Overview

The gas leakage detector is built around an **Arduino UNO microcontroller** that processes input from the **MQ2 gas sensor**. When the sensor detects gas concentrations above a predefined threshold, the system triggers an SMS alert via the **SIM800 GSM module**. Concurrently, a **16x2 LCD display** provides a real-time visual representation of gas concentration levels.

---

## Key Components

### Arduino UNO
- Acts as the central processing unit.
- Reads the analog signal from the MQ2 sensor.
- Compares gas concentration levels to predefined safety thresholds.
- Communicates with the GSM module to trigger alerts.

### MQ2 Gas Sensor
- Sensitive to LPG, methane, ammonia, alcohol, benzene, and smoke.
- Provides both analog and digital outputs based on gas concentration.
- Ideal for continuous monitoring due to its fast response time.

### SIM800 GSM Module
- Enables the system to send SMS alerts to a predefined mobile number.
- Operates on quad-band GSM/GPRS.
- Uses AT commands for communication with the Arduino.
- Powered by an external 9V/12V DC supply to ensure reliable connectivity.

### 16x2 LCD Display
- Displays real-time gas concentration data.
- Shows warning messages when dangerous gas levels are detected.

---

## Working Mechanism

### Continuous Monitoring
- The **MQ2 sensor** continuously senses gas levels and sends data to the Arduino.
- The Arduino processes the sensor’s analog signal, converting it into a meaningful gas concentration value.

### Threshold Comparison
- The system compares the measured gas concentration with predefined safety thresholds.
- If the concentration exceeds the threshold, the Arduino triggers the alert process.

### Alert Activation
- The Arduino sends a command to the **SIM800 GSM module** to dispatch an SMS alert to a designated mobile number.
- Simultaneously, the LCD displays a warning message, such as **"Gas Leakage Detected"**.

### Real-Time Display
- The LCD continuously updates with current gas concentration values for on-site monitoring.

---

## Flowchart & Block Diagram

### Block Diagram Overview
- **MQ2 Sensor:** Detects gas concentration → **Arduino UNO:** Processes data →  
  - **SIM800 GSM Module:** Sends SMS alert  
  - **16x2 LCD Display:** Shows real-time gas levels  
- **Power Supply:** Provides necessary voltages to all components.

### Flowchart Highlights
1. **Start:** System powers up.
2. **Monitor Gas Levels:** Continuous reading from the MQ2 sensor.
3. **Threshold Check:** Is the gas concentration above the safe limit?
   - **Yes:** Trigger SMS alert and display warning.
   - **No:** Continue monitoring.
4. **Repeat:** Process repeats continuously for real-time detection.

---

## Literature Review Summary

This project builds upon previous research and advancements in gas leakage detection systems, including:
- **Smart Gas Detection for Home Safety:** Integration of gas sensors with GSM alerts.
- **Industrial IoT Solutions:** Cost-effective, low-power monitoring systems.
- **Laser-Based and Advanced Detection Methods:** Enhanced accuracy and response times.

These studies underscore the importance of rapid, automated detection systems that operate effectively in various environments.

---

## Implementation Details

### Hardware Setup
- **Wiring Diagrams & Schematics:** Located in the `/hardware` directory.
- **Power Management:** Ensures stable operation of the Arduino, GSM module, and sensor.

### Software
- Developed using the **Arduino IDE**.
- Code reads sensor data, processes it, and uses AT commands to control the SIM800 module.
- Debouncing and calibration routines are implemented for reliable sensor readings.

### Testing & Calibration
- Detailed steps for calibrating the MQ2 sensor to set appropriate thresholds.
- Testing procedures to validate SMS alert functionality and LCD display accuracy.

---

## Flexibility & Scalability

The system is designed with modularity in mind:
- **Sensor Integration:** Extendable to support additional sensors (e.g., MQ5 for different gas types).
- **IoT Expansion:** Future enhancements could include integration with IoT platforms for remote data logging and cloud-based monitoring.
- **Enhanced Alarm Systems:** Potential to add audible alarms or automated shut-off mechanisms for enhanced safety.

---

## Practical Applications and Benefits

- **Cost-Effective & Compact:** Suitable for both household and small-scale industrial environments.
- **Real-Time Alerts:** Immediate SMS notifications reduce the risk of severe accidents.
- **Customizable:** Adaptable to various settings and integrable with additional sensors or IoT systems.
- **Remote Monitoring:** Ideal for locations where continuous on-site supervision is not feasible.

---

## Setup and Usage

### Hardware Assembly
- Follow the wiring diagram in the `/hardware` folder.
- Ensure proper connection of the MQ2 sensor, SIM800 GSM module, and LCD display to the Arduino UNO.

### Software Installation
- Open the provided Arduino sketch in the **Arduino IDE**.
- Install necessary libraries (e.g., **LiquidCrystal** for the LCD, **GSM libraries** for SIM800).

### Configuration
- Set threshold levels for gas concentration based on calibration.
- Configure the predefined mobile number for SMS alerts.

### Deployment
- Upload the sketch to the Arduino.
- Power the system and monitor the LCD for real-time gas readings.
- Test the SMS functionality by simulating a gas leak condition.

---

## Future Enhancements

- **IoT Connectivity:** Integrate Wi-Fi or NB-IoT modules for remote monitoring and data analytics.
- **Enhanced UI:** Develop a mobile or web application to view historical gas concentration data.
- **Automated Control:** Incorporate automated shut-off valves to prevent gas flow in case of leak detection.
- **Multi-Sensor Fusion:** Expand the system to include additional sensors for comprehensive environmental monitoring.

---

## License

This project is licensed under the [MIT License](LICENSE).

---

By leveraging an **Ensemble Random Forest model** on an **Arduino R3 microcontroller** and integrating GSM-based alerts, this repository not only demonstrates a robust gas leakage detection solution but also showcases the potential for running heavy ensemble models on resource-constrained devices using **TinyML optimization**. Enjoy exploring and contributing to the project!
