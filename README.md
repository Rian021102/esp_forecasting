# ESP ampere diagnosis

Early warning and likely-cause diagnosis for electrical submersible pumps (ESPs) from daily
SCADA readings.

An **LSTM autoencoder** learns what each well's readings look like when the pump is healthy.
When motor current (or the physics load index) leaves that normal band, **rules from the
published literature** read the current together with pressure, temperature, vibration,
voltage and well tests and name the most likely cause, with the evidence and the source.

```
streamlit run esp_app.py
```

> Diagnoses are *likely* causes. The data has no teardown (DIFA) reports, so they cannot be
> confirmed. Most failures are **not** preceded by an abnormal reading (see
> [Validation](#validation)).

---

## Contents

1. [Project layout](#project-layout)
2. [Data](#data)
3. [Pipeline at a glance](#pipeline-at-a-glance)
4. [How the LSTM reads the data](#how-the-lstm-reads-the-data)
5. [From reconstruction to symptoms](#from-reconstruction-to-symptoms)
6. [The 30-day current pattern](#the-30-day-current-pattern)
7. [Diagnosis rules](#diagnosis-rules)
8. [Status of a well-day](#status-of-a-well-day)
9. [Validation](#validation)
10. [The app](#the-app)
11. [How to run](#how-to-run)
12. [Limitations](#limitations)
13. [References](#references)

---

## Project layout

```
esp_app.py                    Streamlit diagnosis app
src/
  esp_lstm_ae.py              LSTM autoencoder: data cleaning, features, scaling, training,
                              cross-validation, final model
  esp_diagnosis.py            Expected values and bands, symptoms, rules, statuses, evaluation
  esp_ampcard.py              Builds the 30-day current windows ("daily amp cards")
  esp_amp_pattern_lstm.py     Current-pattern rules (label_window) and pattern -> fault table;
                              also an LSTM pattern classifier (trained, not used by the app)
data/wells_data_final.csv     Daily readings, 95 wells, 58,979 well-days, 105 failures
model/
  esp_lstm_ae.pt              Trained autoencoder (needed by the app)
  esp_ampcard_ae.pt           Amp-card shape autoencoder (esp_ampcard.py only)
  esp_amp_pattern_lstm.pt     Pattern classifier (esp_amp_pattern_lstm.py only)
output/
  lstm_ae/                    Out-of-fold autoencoder scores and metrics
  diagnosis/                  Out-of-fold diagnosis evaluation (read by the app)
  ampcard/, amp_pattern_lstm/ Outputs of the two helper scripts
docs/                         Session notes and literature notes
Literature/                   Papers (SPE-214462-MS is a licensed copy: do not publish)
```

Only `esp_lstm_ae.py`, `esp_diagnosis.py`, `esp_ampcard.py` and `esp_amp_pattern_lstm.py`
are needed by the app. They import each other from `src/`.

---

## Data

One row per well per day (`data/wells_data_final.csv`).

| Group | Columns | Notes |
|---|---|---|
| Keys | `DATE`, `WELL_ID` | |
| Downhole / drive sensors (daily) | `CURRENT` (A), `FREQUENCY` (Hz), `PRESS_INT`, `PRESS_DESC` (psi), `TEMP_INT`, `TEMP_MOT` (°F), `VIBRATION`, `OUT_VOLT` (V) | Read by the autoencoder |
| Well tests (every ~10–16 days, carried forward) | `BFPD`, `BOPD`, `BWPD`, `BSW` (%), `GLR(SCF/BFPD)`, `GOR`, `API`, `PIP(PSI)`, `WHP(PSI)`, `AMPERAGE`, `FREC(Hz)` | Fluid density, water-cut, gas and rate context |
| Equipment | `PUMP`, `INTAKE_DEPTH` | |
| Label | `FAILURE` | > 0 on the day a failure is recorded (optional for the app) |

Data quirks the code handles:

* **Current of 20 A or less means the pump is off.** 22% of rows sit exactly on this floor.
* Zeros or impossible values mean "no reading", not a real value: pressure ≤ 0, temperature
  ≤ 175 °F, frequency ≤ 25 Hz, voltage 0.

---

## Pipeline at a glance

```
raw daily rows
   │  engineer()           clean, flag OFF days, physics features, measurement masks
   ▼
   │  mark_exclusion()     mark the days around each failure (not "healthy")
   ▼
   │  scale_per_well()     express every value relative to the well's own recent past
   ▼
   │  windows()            30-day sliding windows, 13 features per day
   ▼
LSTM autoencoder ───────►  reconstruction = what a healthy pump would show
   │                       anomaly score  = how badly the window was reconstructed
   ▼
expected_values()          expected value and normal band per signal, in real units
   ▼
symptoms()                 HIGH / LOW / ERRATIC per signal + context flags
   │      + current_patterns()   30-day shape of the current (pattern table)
   ▼
candidates() / status()    literature rules -> likely cause, evidence, sources, status
   ▼
esp_app.py                 fleet table, plots with bands, day-by-day diagnosis
```

---

## How the LSTM reads the data

All of this is in `src/esp_lstm_ae.py`.

### 1. Cleaning and the OFF flag (`engineer`)

* `OFF = 1` when `CURRENT ≤ 20 A`. On off days all sensor values are set to missing, because
  a stopped pump's readings say nothing about how it runs.
* Impossible values are set to missing (see [Data](#data)).
* For every continuous feature a **mask** `M_<feature>` records whether the value was really
  measured (1) or not (0). Missing values are then **forward-filled** within the well, so the
  network always gets a number. The mask makes sure the filled values **do not count in the
  loss** (step 5).

### 2. Engineered features (`engineer`)

Raw current alone is ambiguous: it rises when the VSD speeds up or when the fluid gets
heavier, and neither is a fault. Four features put the current in context:

| Feature | Formula | Why |
|---|---|---|
| `AMP_RATIO` | current ÷ the well's 30-day running median current | Under- / overload relative to this well, not to nameplate |
| `AMP_PER_HZ` | current ÷ frequency | Separates a load change from a VSD set-point change |
| `PUMP_DP` | discharge − intake pressure | Pressure the pump is actually developing |
| `LOAD_IDX` | `AMP_RATIO ÷ [(f / f_base)^0.9 × (SG / SG_base)]` | **Physics load index**: actual current ÷ the current a healthy pump would draw at today's frequency and fluid density |

`LOAD_IDX` follows the "expected power" idea of Baker Hughes PFA (SPE-214462-MS) and the pump
affinity laws:

* `SG` is the mixture specific gravity from water cut and oil API:
  `SG = BSW·1.0 + (1 − BSW)·141.5 / (131.5 + API)`.
* `f_base` and `SG_base` are the well's 30-day running medians.
* Theory gives an exponent of 2 for the load part of the current. On this data, current
  responds to frequency changes with an exponent of 0.7–0.95, because magnetising current and
  the VSD flatten the response. So the exponent is set to 0.9 from the data
  (`N_EXP = 0.9`).
* A `LOAD_IDX` below 1 means the pump draws less than it should (gas, broken shaft, wear).
  Above 1, it draws more (sand, drag, restriction, viscous fluid).

The autoencoder input is therefore **13 numbers per day**:

```
CURRENT, FREQUENCY, PRESS_INT, PRESS_DESC, TEMP_INT, TEMP_MOT, VIBRATION, OUT_VOLT,   (8 sensors)
AMP_RATIO, AMP_PER_HZ, PUMP_DP, LOAD_IDX,                                              (4 engineered)
OFF                                                                                    (0/1)
```

### 3. Per-well rolling scaling (`scale_per_well`, `_rolling_z`)

Wells differ a lot: one runs at 35 A, another at 90 A. Instead of one global scale, each value
is expressed **relative to the same well's recent past**:

```
z(t) = ( x(t) − median(x over days t−90 … t−31) ) / IQR(x over days t−90 … t−31)
```

* The reference period ends 30 days before today, the length of one input window. So each
  window is compared with the period just before it, and a slow drift inside the window still
  shows.
* The median and IQR (interquartile range) are robust to the spikes and outliers that are
  common in SCADA data.
* The IQR is floored at 5% of the median, so a flat or carried-forward series does not blow
  up the scale. `z` is clipped to ±10.
* The baseline is **causal**: it only uses the past. It resets naturally after a pump change.
* A day only gets a baseline after enough history (at least 20 days in the reference period).
  Earlier days are marked `HAS_BASE = False`. Windows that start without a baseline are
  skipped, and the app shows "No baseline yet".

### 4. Windows (`windows`)

Each sample is **the last 30 days of one well**: an array of shape `(30 days, 13 features)`,
plus the matching mask. Windows slide one day at a time, and each window "belongs" to its
last day.

* **Training uses only healthy windows.** `mark_exclusion` marks every day from 30 days
  before to 60 days after each recorded failure. Any window touching that zone is left out
  of training. The model therefore only ever learns *normal* behaviour.
* **Scoring uses every window**, healthy or not.

### 5. The network (`LSTMAE`)

```
input  (batch, 30, 13)
  │ Encoder: 2-layer LSTM, 64 hidden units, dropout 0.1
  │   the final hidden state summarises the whole 30 days
  ▼ Linear 64 → 16                      latent code: 16 numbers for the 30-day window
  │ repeat the code 30 times
  │ Decoder: 2-layer LSTM, 64 hidden units, dropout 0.1
  ▼ Linear 64 → 13
output (batch, 30, 13)                  reconstruction of every day and feature
```

The 16-number bottleneck forces the network to learn the *typical* joint behaviour of the
signals: how current moves with frequency, pressure, temperature and so on. Windows that
look like healthy operation are reconstructed well. Windows the model has never seen
anything like are reconstructed badly.

**Training** (`train`):

* Loss is a **masked mean squared error**: `Σ (x̂ − x)² · M / Σ M`. Only real measurements
  count, not forward-filled gaps.
* Adam optimiser, learning rate 1e-3, batch size 256, gradient clipping at 1.0.
* Up to 40 epochs, with early stopping when the validation loss has not improved for
  5 epochs. The best weights are kept.

### 6. Validation by well and the alarm threshold (`main`)

* **5-fold cross-validation grouped by well** (`GroupKFold`): every well is scored by a model
  that never saw that well. These out-of-fold results are in `output/lstm_ae/scores.csv` and
  are what all the validation numbers use.
* Within each fold, 15% of the training wells are held out. They are used for early stopping,
  for the **alarm threshold** (the 99th percentile of anomaly scores on their healthy windows)
  and for the **healthy residual spread** `σ` per feature (step 7).
* A **final model** is then trained on all wells the same way and saved to
  `model/esp_lstm_ae.pt`. The file contains the weights, feature list, window length,
  threshold, σ per feature and the scaling settings. The app uses this model.

### 7. What comes out of the model

For each well-day (the last day of its window):

| Output | Meaning |
|---|---|
| `AE_SCORE` | Masked MSE over the **last 7 days** of the window: how unlike normal the recent readings are, all signals together |
| `AE_ALARM` | Score above the threshold on **at least 3 of the last 5 days** (persistence filters single-day blips) |
| `XHAT_<feature>` | The reconstruction of today: the **expected value** of each signal, in scaled units |
| `SIG_<feature>` | Healthy spread of `actual − expected` for that signal (from held-out healthy wells) |

---

## From reconstruction to symptoms

In `src/esp_diagnosis.py`.

### Expected value and normal band (`expected_values`)

The scaled reconstruction is turned back into real units with the same rolling median and
IQR used for scaling:

```
expected (A, psi, °F …) = median + x̂ · IQR
band                    = median + (x̂ ± K·σ) · IQR          K = 4 by default
z-score of today        = (scaled actual − x̂) / σ          only on days with a real measurement
```

This is the grey band drawn around each signal in the app. With the default K = 4 the
current band is about ±8 A on a 35 A well, because healthy residuals are heavy-tailed. The
load-index band is tighter.

### Symptoms (`symptoms`)

For each of the nine signals (current, load index, intake and discharge pressure, motor and
intake temperature, vibration, voltage, frequency):

* **HIGH / LOW**: the 3-day mean z-score is above +K or below −K.
* **ERRATIC**: the 7-day standard deviation of z is above K − 0.5.
* **NORMAL** otherwise.

Context flags, from the raw data and well tests:

| Flag | Rule |
|---|---|
| `FREQ_CHANGE` | VSD frequency moved more than 3% compared with 7 days ago |
| `SG_CHANGE` | Mixture specific gravity moved more than 1% compared with 30 days ago |
| `BSW_RISE` | Water cut up more than 5 points compared with 60 days ago |
| `GLR_HIGH` | GLR more than 1.5 × the well's median |
| `RATE_DROP` / `RATE_RISE` | Well-test BFPD more than 15% below / above its median over days t−90 … t−31 |
| `PIP_UP` / `PIP_DOWN` | 7-day median sensor intake pressure up / down more than 10% compared with 30 days ago (running days only) |

---

## The 30-day current pattern

`esp_ampcard.build_cards` turns current into a ratio against the well's own baseline (median
of running days t−90 … t−31), and divides it by the frequency ratio (load per Hz). This way a
VSD speed change is not mistaken for under- or overload. `esp_amp_pattern_lstm.label_window`
then reads each 30-day window with rules that encode the classic "current pattern → likely
fault" table (Khalili 2025, Zhao 2022, Patri 2014, API RP 11S). The shape is read on the
latest continuous run.

| Pattern | Daily-data rule (summary) | Likely fault (table) |
|---|---|---|
| Normal operation | load within ±10% of baseline, low scatter, ~zero slope | healthy |
| Gradual decline to underload trip | negative slope over ≥ 10 running days, no single day > 50% of the fall | pump-off: inflow below capacity |
| Sawtooth / cycling | ≥ 3 trips in 30 days | pump-off with automatic restart |
| Erratic spikes & drops (hashy band) | ≥ 25% of days move > 3%, scatter ≥ 0.05, at or below baseline | free gas interference |
| Sharp drop + flat low band | step to 40–80% of baseline within 2 days, then flat | gas lock or broken shaft |
| Gradual rise to overload trip | positive slope over ≥ 10 days, ending above baseline | heavier fluid, scale / paraffin |
| Sudden high-amp spike & trip | day ≥ 1.25 × baseline, then a trip | seized pump or electrical short |
| Erratic high spikes | 1–4 isolated positive outliers, no trip | sand / solids slugging |
| Periodic / rhythmic swings | autocorrelation peak at lag 4–12 days, ≥ 4 crossings | surface power or slugging |
| Shutdown (off) | off > 80% of the window | – |

Not observable in daily data: phase current imbalance (only one current channel) and
sub-second events such as locked-rotor inrush.

`esp_amp_pattern_lstm.py` also trains a bidirectional LSTM to recognise these patterns. The
diagnosis uses the rules directly, not the classifier.

---

## Diagnosis rules

`candidates()` checks every rule against a day's symptoms and returns all that match, most
specific first. The first match is the diagnosis. The next two are shown as "also consistent
with". Exclusions follow Gong et al. 2025: a symptom can rule a fault out.

| Diagnosis | Signature | Sources |
|---|---|---|
| Seized pump / motor or electrical short | current spike then trip (voltage abnormal → short) | AUC thesis 2025, Khalili, API |
| Pump-off cycling (gas-lock cycling if GLR high) | ≥ 3 trips in 30 days | Patri 2014, Zhao 2022 |
| **Operating change, not a fault** | current high/low **but load index normal**, frequency or density changed, no autoencoder alarm | SPE-214462, Takács |
| Broken shaft / sheared coupling | current ▼ (step), intake pressure ▲, motor temperature **not** ▲ | SPE-214462, Gong, Takács |
| Gas lock | current ▼, motor temperature ▲ (no cooling flow), intake **not** ▲ | Takács, Khalili, SPE-214462 |
| Free gas interference | current erratic + pressure unstable or GLR high | Khalili, Zhao |
| Pump-off: inflow below capacity (or sand restriction if motor temperature ▲) | current ▼, intake pressure ▼ | Gong, SPE-214462 |
| Pump wear or tubing leak | current ▼, discharge pressure ▼, intake normal | Khalili, Gong, Takács |
| Discharge restriction (scale / paraffin / valve) | current ▲, discharge pressure ▲ | Khalili, Zhao |
| Sand / solids or mechanical drag | current ▲ or spikes, vibration ▲ | SPE-214462, HF-ESPNet, Khalili |
| Heavier / viscous fluid (emulsion) | current ▲, water cut rising | Khalili, Zhao, Takács |
| Motor cooling problem | motor temperature ▲ with normal current | Khalili |
| Surface power fluctuation | voltage abnormal + current swings | Khalili, Patri |
| **Pump losing lift** (wear, tubing leak, shaft) | well-test rate ▼ > 15%, intake pressure ▲ > 10% | Takács, Gong, SPE-214462 |
| **Production falling, pump degradation likely** | rate ▼ > 15%, intake pressure steady | Takács, SPE-214462 |
| **Inflow decline, pump likely not at fault** | rate ▼ > 15%, intake pressure ▼ > 10% | Takács, Gong |
| **Higher fluid rate** (status → Operating change) | only current ▲, rate ▲ > 15% | Takács, SPE-214462 |
| *Fallbacks* | pattern-table diagnosis "(from current pattern only)"; "Overload / Underload / Erratic (cause unconfirmed)"; "Readings unlike this well's normal" when only the autoencoder alarms | |

---

## Status of a well-day

| Status | When |
|---|---|
| **Tripped** | First 3 days off after a run that showed an abnormal pattern |
| **Pump off** | Off otherwise |
| **No baseline yet** | Not enough history for the scaling baseline |
| **Operating change** | Current moved but physics explains it (load index normal + frequency / density change, or a well-test rate rise), and no autoencoder alarm |
| **Abnormal** | Autoencoder alarm, or current / load index HIGH, LOW or ERRATIC, or cycling |
| **Watch** | Autoencoder score above threshold today, not yet persistent |
| **Normal** | Everything inside its band |

The 30-day pattern alone does not make a day abnormal, otherwise one event would keep a well
abnormal for 30 days. The pattern names the cause.

---

## Validation

All numbers are **out-of-fold**: each well is scored by an autoencoder that never saw it.
105 failures, 95 wells. Base rate: 5.5% of labelled days fall within 30 days before a failure.

**Diagnosis, default sensitivity K = 4** (`python src/esp_diagnosis.py` →
`output/diagnosis/`):

| | Value |
|---|---|
| Failures with an Abnormal day in the 30 days before | 26% (27 of 105) |
| Median warning time (first abnormal day) | 16 days |
| Abnormal episodes per healthy well-year (false-alarm burden) | 2.0 |
| K = 3 / K = 5 | 30% with 3.3 episodes / 20% with 1.5 episodes |

Diagnoses most often followed by a failure within 30 days:

| Diagnosis | Abnormal days | Failure within 30 d | × base rate |
|---|---|---|---|
| Production falling at steady intake pressure | 78 | 37% | 6.7 |
| Pump losing lift | 74 | 34% | 6.1 |
| Heavier / viscous fluid (emulsion) | 96 | 29% | 5.3 |
| Sand / solids slugging (current pattern only) | 118 | 24% | 4.3 |
| Motor cooling / overheating | 69 | 23% | 4.2 |

The well-test thresholds (15% / 10%) were chosen on this same data, and the top rules rest on
7–17 wells. Treat these lifts as optimistic.

**Autoencoder alone** (`output/lstm_ae/metrics.json`): its persistent alarm catches 9.5% of
failures with 0.35 false alarms per well-year. The largest reconstruction-error increases
before failures are in intake temperature, load index and current per Hz. Most of the
diagnosis's recall comes from reading current and load index against their bands, not from
the overall alarm.

---

## The app

`esp_app.py` runs the whole pipeline with the final model on the bundled CSV or an uploaded
CSV in the same schema (`FAILURE` optional).

* **Sidebar**: data upload; sensitivity K (3–5); show recorded failures; only wells
  reporting on the latest date.
* **Fleet table**: each well's status and diagnosis on its last day; abnormal wells first.
* **Well detail**: current with its LSTM-expected value and normal band, plus coupled
  signals of your choice (load index, pressures, temperatures, vibration, voltage,
  frequency). Abnormal days and pump-off periods are shaded.
* **Selected day**: diagnosis, evidence, alternatives, other readings outside normal,
  sources, and a symptom table (actual vs expected per signal).
* **Validation tiles**: read from `output/diagnosis/metrics.json`.

---

## How to run

Python 3.14. Packages: `torch`, `numpy`, `pandas`, `scikit-learn`, `streamlit`, `plotly`,
`matplotlib` (plots in the helper scripts).

```bash
# 1. Train the autoencoder: 5-fold CV by well + final model (GPU if available)
python src/esp_lstm_ae.py                 # options: --seq 30 --epochs 40 --folds 5 --quantile 0.99

# 2. Evaluate the diagnosis out-of-fold (writes output/diagnosis/, used by the app)
python src/esp_diagnosis.py

# 3. Run the app
streamlit run esp_app.py
```

Optional:

```bash
python src/esp_amp_pattern_lstm.py --labels_only   # pattern counts from the rules
python src/esp_amp_pattern_lstm.py                 # also train the LSTM pattern classifier
python src/esp_ampcard.py                          # amp-card shape autoencoder + clusters
```

If you change the autoencoder inputs (`FEATURES` in `esp_lstm_ae.py`), retrain. The app
refuses a saved model with different inputs.

---

## Limitations

* **Daily data hides amp-chart detail.** Classic ammeter charts are read at seconds to minutes.
  Spikes, inrush and phase imbalance are invisible here.
* **No teardown causes.** Diagnoses cannot be checked against what was actually found in
  the pump.
* **Low recall.** About three in four failures show no abnormal reading in the 30 days before.
* **Generic labels remain.** Many abnormal days only get "cause unconfirmed" or "readings
  unlike this well's normal".
* **Wide current band.** Healthy residuals are heavy-tailed, so the band is wide by design to
  keep false alarms down.

---

## References

* Silvia et al. 2023, **SPE-214462-MS** (Baker Hughes PFA): expected-power physics model,
  failure modes ESP-1 / ESP-2. *Primary reference.*
* Gong et al. 2025, *Sensors* 25:2444 (MK-ESPFDM): evidence → diagnosis structure, exclusions.
* Khalili et al. 2025, rule-based expert system for ESP faults (preprint).
* Khalili et al. 2026, *Sci. Rep.* 16:28543 (HF-ESPNet).
* Zhao / Yang et al. 2022, SPC rules for ESP current, *Math. Probl. Eng.*
* Patri et al. 2014, SPE-170680-MS.
* Sobhy 2025, AUC thesis (failure trajectories).
* Takács 2017, *Electrical Submersible Pumps Manual*.
* API RP 11S, ammeter chart interpretation.

Notes on the papers: `docs/literature_notes.md`. Session history: `docs/esp_conversation_*.md`.
