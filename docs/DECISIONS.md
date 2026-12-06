# Decisions (v2 upgrade): research and elephant / goldfish review

## Research (searched 2026-12; vendor pages are marketing, flagged)
- emlearn (https://github.com/emlearn/emlearn, https://pypi.org/project/emlearn/): trees (RF/ET/DT), MLP, GaussianNB, C99, "from 2 kB flash".
  Needs `setuptools` on Python 3.13 (its `distutils` import). Inline trees use int16 features and hard voting.
- m2cgen (https://github.com/BayesWitnesses/m2cgen): many languages, double-only inputs, RecursionError on large ensembles.
- micromlgen (https://github.com/eloquentarduino/micromlgen): archived 2024-05-25; DT, RF, XGB, SVC; C++ class.
- Edge Impulse (https://edgeimpulse.com/blog/tinyml-its-a-gas/, https://blog.arduino.cc/2022/07/11/detecting-harmful-gases-with-a-single-sensor-and-tinyml/):
  cloud MLOps, neural nets on time-series windows; praised for fast workflow (vendor posts); needs account, not offline.
- Benchmarks of tool families: https://arxiv.org/html/2502.01700v1 (EdgeMark; I did not retrieve its tables).
- Persona: an embedded/IoT engineer with an MQ-sensor board (UNO class) who must pick a model that fits and drop sensors from the BOM.
  Job: "will this fit and run on my chip, and is the accuracy number real?" Existing tools export code but do not answer fit or honesty questions.

## Review table
| Item | Elephant (what we know) | Goldfish (first-time user) | Verdict |
|---|---|---|---|
| Sweep + Pareto chart | Solid; sweep now also exports int16 so it costs 2x gcc per model | Clear: accuracy vs flash | KEEP |
| x86 flash estimate | Understated true AVR flash by 4-7 % (16.8 vs 17.5 KB) | Number looks authoritative | IMPROVE: label as x86, add real AVR button |
| Real avr-gcc/avr-size + simavr | gcc-avr in apt (Ubuntu and Debian); libsimavr-dev gives real cycles | "Will it fit my UNO?" answered in 10 s | ADD |
| int16 quantised export | MQ ADC data is integer, so lossless; leaf float tables dominate flash, so gain is 13-20 % | Checkbox, one line of help | ADD (limited by leaf tables) |
| Random split | Data is 4 single sessions of 1,600 rows: neighbour leakage; session grouping impossible | 0.957 looks great | IMPROVE: add blocked and chronological, keep random as default for continuity |
| Feature-subset search | 127 subsets x small RF = 5 s; MQ2-only is what the repo hardware wires | "Which sensors can I drop?" | ADD |
| Benchmark vs emlearn/m2cgen/micromlgen | Script, not UI: needs optional deps (setuptools on 3.13), too heavy for Streamlit Cloud | Not a first-run feature | ADD as script + docs/BENCHMARK.md |
| Live predictor, confusion matrix, download, gcc verify | Work, tested | Intuitive | KEEP |
| Edge Impulse comparison | Cloud, no offline export | n/a | CUT from benchmark (qualitative only) |
| Compact leaves (uint8 probabilities / class ids) + packed nodes + code layout | Leaf float tables were why emlearn was 2.5x smaller; float accumulation and 3 reads per node were the cycles | Layout dropdown, only for RF/ET | ADD (done in follow-up; beats emlearn on flash and cycles, see BENCHMARK.md) |
