# Literature notes: ESP failure prediction and "normal current" models

PDFs are in `Literature/`. Notes written 2026-12-08.

## 1. SPE-214462-MS (Silvia et al., Baker Hughes, 2023): PFA case study
File: `spe-214462-ms-bkr-licensed.pdf` · conference paper (SPE AI Symposium, Al Khobar)

- **Method:** an ensemble of (1) a Weibull lifing model per asset cluster, (2) XGBoost and neural-net
  failure-mode models on sensor time series, (3) expert rules for damage events, (4) a physics + data
  expected-power model. A Bayesian optimiser weights them per field. The daily output is the
  median RUL and the failure-mode probabilities.
- **Expected power:** `P_expected = P_baseline · f(ΔFreq, ρ_avg, pump health) ± P_uncertainty`,
  with the uncertainty from voltage, current and frequency noise. Below expected → gas lock /
  broken shaft; above → sand. The rules run only after a cycle, a set-point change or steady
  operation, on steady (transient-filtered) values.
- **Data:** 1-minute SCADA; 243 failed pumps (Weibull); teardown (DIFA) reports give the cause labels.
- **Evaluation per pump:** TP = predicted RUL within 60 days of the actual one. Recall 56%, specificity
  90%, balanced accuracy 73% (54 failed, 200 running ESPs).
- **Fit for us:** the expected-current idea works with our daily current, frequency, API and BSW. We
  have no 1-minute data, OEM pump curves or teardown causes.

## 2. HF-ESPNet (Khalili, Ahmadi & Keshavarz Moraveji, *Scientific Reports* 16:28543, 2026)
File: `hf-espnet_physics-informed-transformer_sci-rep_2026.pdf` · open access, CC BY

- **Method:** a multi-modal transformer (separate encoders for telemetry, vibration FFT bands,
  thermal features, metadata and maintenance history). Multi-task: failure classification (BCE)
  plus RUL regression (MSE).
- **Physics losses (the reusable idea):**
  - hydraulic: penalise departure from the affinity laws (Q ∝ N, H ∝ N², P ∝ N³), eq. 5–6
  - thermal: dT/dt = (P_loss − Q_cool) / C_th, eq. 7–8
  - vibration: band energy should not decrease during degradation, eq. 9–10
  - L = 1.0·cls + 0.5·RUL + 0.2·hyd + 0.2·thermal + 0.3·vib
- **RUL targets:** RUL(t) = t_failure − t, capped at 200 steps and reset after maintenance.
  Censored runs are left out of the RUL loss but kept for representation learning (Fig. 1).
- **Claims:** accuracy 97.8%, AUC 0.989, RUL RMSE 3.2 d; the ablation says vibration features matter most.
- **Problems; treat the numbers with caution:**
  - The paper's own confusion matrix (Fig. 7: 733 / 474 / 257 / 536) gives about 63% accuracy,
    not 97.8%.
  - The ROC legend (0.987) differs from Table 7 (0.989).
  - The data availability statement says "No datasets were generated or analysed", yet the paper
    uses an anonymised dataset that is not released.
  - Fig. 4 is in hours, but its "58,000 samples" and FFT 0–500 Hz vibration features need
    high-rate data.
  - The split is time-based, not by well, so the same wells appear in training and test.
- **Possible link to our data:** the dataset description (>58,000 samples; current, intake and
  discharge pressure, motor temperature, vibration; pump type, depth, fluid properties, GOR;
  failure logs) matches `wells_data_final.csv` (58,979 rows). The same group's earlier paper,
  ref. 11 (Khalili et al. 2025, "Time-aware predictive maintenance of ESPs using CatBoost ensemble
  learning and trend-based labeling"), may describe the same dataset. **Not confirmed.**
  If it is the same data, our honest well-held-out result (AUC 0.665) is the realistic level.

## 3. Rule-based expert system (Khalili, Ahmadi & Keshavarz Moraveji, Research Square preprint, 2025)
File: `rule-based-expert-system_esp-fault-diagnosis_2025.pdf` · preprint, **not peer reviewed**

- **Content:** 500 IF–THEN–ACTION rules in 10 groups: current 1–60, temperature 61–100, pressure
  101–160, vibration 161–200, voltage/VFD 201–250, derived parameters 251–300, statistical/SPC
  301–350, ML insights 351–400, field experience 401–450, real-time triggers 451–500. This is
  the "Khalili et al. (2025) rules 301–350" source in our amp-pattern table.
- **Current thresholds are absolute:** normal 80–120 A, overload > 20% above normal, spikes
  > 130 A, > 3σ above the moving average. Its own limitations table says the current rules are
  "sensitive to load variations; require stable baseline", and its future work proposes
  "adaptive thresholding … ML-based baselines". That is what a per-well normal band does.
- **Validation:** a *simulated* dataset of 10 scenarios over 72 hours. The reported 94.3% accuracy,
  87 s time-to-detection and 2.1% false positives say nothing about real field data.
- **Useful references from its list:** Wang 2022 (rapid ammeter-card pattern recognition);
  Liu 2024 (hybrid LSTM-CNN ESP diagnosis); Peng 2022 (real-time ESP anomaly detection);
  Hoefel 2023 SPE (ESP diagnosis from surface power); Mohamed 2025, *Geoenergy Sci. Eng.* 213993
  (statistical survival modelling of ESPs); Al-Ballam 2023 SPE (hybrid physical + ML);
  Nguyen 2020 ADIPEC (event detection, cited by PFA).

## 4. MK-ESPFDM (Gong et al., *Sensors* 25:2444, 2025)
File: `fault-diagnosis-mechanism-knowledge_sensors_2025.pdf` · peer reviewed, open access

- **Data:** 1,373 labelled fault records over 10 years from an offshore field (China); 14
  parameters (three-phase current, voltage, wellhead pressures and temperature, plus calculated
  liquid/oil/gas rates and ratios); 60-step (≈60 min) windows.
- **Normalisation:** each well's normal current is 1, zero is 0, capped at 1.5 (> 1 = overload).
  This matches our current/baseline ratio.
- **Pipeline:** "gather evidence, then diagnose"
  1. Symptom inference: each parameter's last 60 steps → increase / decrease / fluctuation /
     zero-drop (27 symptoms), using a meta-learning convolutional shrinkage network because faults
     are few.
  2. Knowledge graph + GNN centrality: from the symptoms, narrow 50 fault types to the 4 most
     likely.
  3. BiLSTM-CRF *and* an expert-rule engine with association degrees (e.g. current increase →
     overload 67%) and **mutual exclusions** (current decreased ⇒ not pump-outlet blockage,
     not insulation failure). The more confident of the two wins.
- **Results:** Recall@3 93.4%, macro-F1 89.9% (plain LSTM 73.3%). This is diagnosis of a fault
  in progress (30–60 min ahead), not prediction weeks ahead.
- **Fit for us:** symptoms like these are what our band deviations give. The mutual-exclusion
  table is a cheap way to make diagnoses consistent. It needs fault-cause labels, which we lack.

## What this means for our approach
- In practice (PFA, MK-ESPFDM), "normal current" means a **per-well baseline**, corrected for
  operating conditions (frequency, density) with physics. Deviations become **symptoms**, and
  rules turn symptoms into a **diagnosis**. A lifing/RUL model sits on top.
- None of the open papers shows a validated result for **daily** data predicting failures weeks
  ahead. Their high accuracies come from simulated data (rule system), unchecked splits
  (HF-ESPNet) or minute-scale diagnosis (MK-ESPFDM).
- Next to read: Mohamed 2025 (ESP survival), Hoefel 2023 (surface-power diagnosis), Wang 2022
  (ammeter-card recognition), Al-Ballam 2023 (hybrid physical + ML), Khalili 2025 CatBoost
  (possible source of our dataset).

## Could not download (bot check on the site; open in a browser)
- Yang et al. 2022, *Math. Probl. Eng.* 8497299 (SPC rules + data fusion):
  https://downloads.hindawi.com/journals/mpe/2022/8497299.pdf
- Sobhy 2025 AUC thesis (ANN failure detection + run life):
  https://fount.aucegypt.edu/cgi/viewcontent.cgi?article=3662&context=etds
