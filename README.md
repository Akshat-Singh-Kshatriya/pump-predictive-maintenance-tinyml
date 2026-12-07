# Smart Pump Predictive Maintenance with TinyML

**On-device fault diagnosis, anomaly detection and remaining-useful-life (RUL) forecasting for domestic water pumps. Runs on a $4 ESP32.**

Domestic monoblock pumps usually fail in ways that can be predicted. Bearings wear, impellers become unbalanced, a coupling drifts out of alignment, a pump runs dry or cavitates, or low mains voltage cooks the winding. This project turns a pump into a *smart connected product*. An accelerometer plus four cheap electrical and hydraulic sensors feed a model small enough to run on the pump controller. The controller names the fault, flags anything abnormal, estimates days to failure, and **switches the pump off locally when it runs dry**, with no cloud round-trip needed.

![CI](https://github.com/Akshat-Singh-Kshatriya/pump-predictive-maintenance-tinyml/actions/workflows/ci.yml/badge.svg)

```mermaid
flowchart LR
    subgraph Pump["Pump + sensors"]
        A[ADXL345<br/>vibration 1.6 kHz]
        B[SCT-013 current<br/>ZMPT101B voltage]
        C[DS18B20 temp<br/>pressure, flow]
    end
    subgraph ESP32["ESP32 edge node (C99, no malloc)"]
        F[Features<br/>time stats + Goertzel bands]
        M[Classifier<br/>7 classes, 448 B]
        D[Mahalanobis<br/>health index, 964 B]
        R[Dry-run trip<br/>relay]
    end
    A & B & C --> F --> M & D
    M --> R
    M & D -->|MQTT JSON| Cloud[(Dashboard / RUL trend<br/>service alerts)]
```

## Results

All numbers below come from `python run_pipeline.py`. They are reproducible, and `results/metrics.json` has the full output. The test set is 1,260 windows, 180 per class.

| Model | Accuracy | Macro F1 | Size on MCU |
|---|---|---|---|
| **Logistic regression (deployed default)** | **97.0 %** | **0.970** | **448 bytes** |
| Random forest, 15 trees × depth 8 (alt build `-DPDM_USE_FOREST`) | 92.1 % | 0.925 | 24.6 KB |
| Random forest, 300 trees (server baseline) | 95.0 % | 0.951 | 111k nodes, too big for an MCU |
| Histogram gradient boosting (server baseline) | 95.5 % | 0.956 | n/a |

The small linear model wins. The physics-based features (Goertzel band energies, kurtosis, electrical and hydraulic readings) do the hard work, so the classifier on top can stay tiny. This was a measured outcome, not an assumption, which is why the tree-ensemble exporter is kept as an alternative build.

**C ↔ Python parity.** The firmware library, compiled with gcc, makes **100 % identical predictions** to scikit-learn on all 1,260 test windows. The maximum relative feature error is 1.5 × 10⁻⁵. Feature extraction plus inference takes ~0.8 ms per window on a PC.

**Anomaly detector.** It is trained only on healthy data, so it can also catch faults the classifier has never seen. False-alarm rate on healthy pumps is 1.7 %. Detection rates by fault:

| Dry run | Imbalance | Misalignment | Bearing | Cavitation | Voltage sag |
|---|---|---|---|---|---|
| 100 % | 93.9 % | 91.1 % | 76.1 % | 75.0 % | 25.0 % |

Mild voltage sags sit inside normal Indian grid swing (230 V ± 9 V). The classifier catches them (F1 0.95) because it learns the current-vs-load relationship.

**RUL forecasting.** A simulated bearing defect grows until it fails on day 75. The health index raises an alarm on **day 49, 26 days before failure**. After that, the forecast's mean absolute error is **2.3 days**.

| Confusion matrix | Run-to-failure / RUL |
|---|---|
| ![](results/confusion_matrix.png) | ![](results/rul_demo.png) |

## How it works

**1. Sensor simulator** (`src/pdm/simulate.py`). This is a physics-inspired model of a 1 HP, 2-pole, 50 Hz pump at roughly 2,880 rpm. Each fault injects its textbook signature:

| Fault | Vibration signature | Process signature |
|---|---|---|
| Imbalance | 1× shaft speed ↑ | – |
| Misalignment | 2× and 3× ↑ | temperature ↑ |
| Bearing (outer race) | impacts at BPFO = 3.57× shaft speed ring the 620 Hz casing resonance → kurtosis and HF energy ↑ | slight heating |
| Cavitation | broadband 250–450 Hz noise | pressure ↓ and noisy, flow ↓ |
| Dry run | seal-rub noise | flow ≈ 0, pressure ≈ 0, current ↓, temperature ↑ |
| Voltage sag | – | V ↓, I ↑ (constant-power load), temperature ↑ |

Every window also gets random *installation* conditions: baseline vibration (log-normal), ambient temperature of 22–42 °C, load of 40–100 %, grid voltage, and a casing resonance of ±10 %. Fault severity is random in [0.05, 1], so mild faults genuinely overlap with healthy operation. Without this, every model scores 100 %, and a 100 % score says nothing.

**2. MCU-friendly features** (`src/pdm/features.py` and `firmware/lib/pdm/pdm.c`). There are 15 features:
- Time-domain features: RMS, peak, crest factor, kurtosis and skewness.
- Five band energies computed with the **Goertzel algorithm**, which needs no FFT library and works one bin at a time with O(1) memory.
- Five process readings.

Python uses an FFT and the C code uses Goertzel. The two are mathematically identical, and the host test proves it.

**3. Models** (`src/pdm/models.py`). The classifier is a multinomial logistic regression, with the scaler folded into the weights at export time. The anomaly detector uses the Mahalanobis distance to the healthy operating envelope, and that distance doubles as a continuous **health index**.

**4. C exporter** (`src/pdm/export_c.py`). It writes `pdm_config.h` and `pdm_model.h` as plain `static const` arrays. That means no TFLite, no heap allocation, and nothing to keep in sync by hand.

**5. RUL** (`src/pdm/rul.py`). The alarm fires after the daily median health index stays above threshold for 3 consecutive days. The forecast fits a log-linear trend over the last 10 days and extrapolates it to the failure level.

**6. Firmware** (`firmware/esp32_pump_monitor`). This is a PlatformIO project. It reads the ADXL345 FIFO at 1,600 Hz over SPI, measures AC true RMS for current and voltage, reads the DS18B20, pressure transducer and hall-effect flow meter, runs inference, publishes JSON over MQTT, and trips the relay after 3 consecutive dry-run windows.

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py          # simulate, train, evaluate, export C, verify parity, RUL (~10 s)
pytest -q                       # 8 tests, including compiling the C library and checking parity

# firmware (needs PlatformIO)
cd firmware/esp32_pump_monitor && pio run -t upload && pio device monitor
```

```
├── run_pipeline.py              end-to-end pipeline
├── src/pdm/                     simulator, features, models, C exporter, RUL
├── firmware/
│   ├── lib/pdm/                 portable C99 library (pdm.c) + generated model headers
│   ├── host_test/               gcc parity test against the Python model
│   └── esp32_pump_monitor/      PlatformIO firmware for ESP32
├── tests/                       pytest suite
└── results/                     metrics.json and plots
```

## Limitations and next steps

- **The data is simulated.** The signatures follow standard vibration-analysis practice, but real pumps will be messier. The next step is to validate on the public [CWRU bearing dataset](https://engineering.case.edu/bearingdatacenter) and on data logged from a real pump rig. The pipeline takes any `(vibration window, process readings)` pairs.
- The ESP32 firmware is checked for syntax against the C library on a PC, and the C model is verified there for exact parity. It has **not yet been flashed onto hardware**, and the sensor calibration constants are placeholders.
- Planned work:
  - envelope analysis (Hilbert transform) for earlier bearing detection
  - per-installation baseline learning: refit the Mahalanobis mean on the device during the first week
  - int8 quantisation for Cortex-M0 class MCUs
  - over-the-air model updates

## Skills demonstrated

Python · NumPy/SciPy · scikit-learn · signal processing (FFT, Goertzel, vibration analysis) · anomaly detection · RUL / prognostics · Edge AI & TinyML · C99 for microcontrollers · ESP32 / PlatformIO · IoT sensors & MQTT · testing & CI

## License

MIT
