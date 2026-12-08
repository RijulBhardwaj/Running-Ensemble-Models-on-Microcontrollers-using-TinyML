# Exporter benchmark (RandomForest n=10, max_depth=8)

Dataset: bundled `Gas_Sensors_Measurements.csv (7 MQ sensors, 4 classes)` (6400 rows, 7 features, 4 classes), stratified 70/30 split, random_state=42; accuracy measured by running each tool's generated C on all 1920 held-out rows. scikit-learn itself scores 0.9568 on those rows.

Flash and static RAM: `avr-gcc -Os -mmcu=atmega328p` + `avr-size` (flash = text+data; RAM = data+bss, no stack, includes a one-sample input buffer). Cycles: simavr ATmega328P, mean over 64 held-out rows, loop and row-load overhead subtracted. 16 MHz.

| Tool | Held-out accuracy (C) | Agreement with scikit-learn | Flash (B) | Static RAM (B) | Cycles / inference | us @16 MHz | Note |
|---|---|---|---|---|---|---|
| ours (float thresholds) | 0.9568 | 1.0000 | 17510 | 30 | 12554 | 785 |  |
| ours (int16 thresholds) | 0.9568 | 1.0000 | 15296 | 16 | 9304 | 582 |  |
| ours compact: table walk, class-id leaves | 0.9531 | 0.9901 | 5882 | 16 | 3140 | 196 |  |
| ours compact: table walk, uint8 probability leaves | 0.9568 | 1.0000 | 8100 | 16 | 4029 | 252 |  |
| ours compact: if/else code, class votes | 0.9531 | 0.9901 | 5502 | 16 | 659 | 41 |  |
| emlearn inline (hard vote) | 0.9469 | 0.9766 | 7034 | 16 | 1094 | 68 | emlearn 0.23.2 |
| m2cgen C | 0.9568 | 1.0000 | 25518 | 2014 | n/a | n/a | double = 4 bytes on AVR; includes float->double copy; simavr: program crashed (static RAM is 2014 B of the 2048 B SRAM, no room for the stack) |
| micromlgen | 0.9531 (host gcc) | n/a | n/a | n/a | n/a | n/a | does not compile with bare avr-g++ (needs the Arduino core's libstdc++ shims, e.g. <cstdarg>) |

Edge Impulse is a cloud service (account + Studio training, EON compiler); it cannot be exported or measured offline in this repo, so it is compared qualitatively in docs/DECISIONS.md, not benchmarked here.
