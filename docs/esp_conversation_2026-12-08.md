# ESP session: ampere "normal" with LSTM, literature, diagnosis app (2026-12-08)

Follow-up to `esp_conversation_2026-11-04.md`. Literature notes: `literature_notes.md`.
Full transcript below the summary.

## Where we left off (for tonight)

**Goal (your direction, 2026-12-08):**
1. Use the ampere reading to learn what is *normal*, and when it is abnormal, give a diagnosis
   from the pattern.
2. Couple ampere with other readings (as in Baker Hughes SPE-214462 and other papers) to
   broaden the diagnosis.
3. Remove the risk score and the second plot from the Streamlit app.
4. Bottom line: an LSTM autoencoder reads the signals; diagnosis is rule-based from the
   literature for now.

**Built today (all uncommitted):**
| File | What |
|---|---|
| `src/esp_lstm_ae.py` (changed) | Autoencoder gains `OUT_VOLT` and a physics `LOAD_IDX` (current ÷ current expected at this frequency and fluid density: I ∝ f^0.9 × SG; the exponent fitted from data, theory says 2). It saves the reconstruction (`XHAT_*`) and healthy residual spread (`SIG_*`). Retrained: recall 9.5%, 0.35 false alarms per well-year (same as before). |
| `src/esp_diagnosis.py` (new) | Normal band per signal, then symptoms (HIGH/LOW/ERRATIC), then the 30-day current pattern (table rules), then 13 literature rules with exclusions. Statuses: Normal / Watch / Abnormal / Tripped / Operating change / Pump off. `python src/esp_diagnosis.py` gives the out-of-fold evaluation in `output/diagnosis/`. |
| `esp_app.py` (was `risk_app.py`, renamed with `git mv`) | Diagnosis app: fleet table; current vs LSTM-expected band; coupled signals; selected-day diagnosis with evidence and sources; sensitivity slider. Risk score, risk drivers and amp-card lane removed. Run: `streamlit run esp_app.py` |
| `src/esp_amp_pattern_lstm.py` (new) | LSTM classifier for the table patterns (the first attempt). Its `label_window()` rules are reused by the diagnosis. |
| `src/esp_amp_normal_lstm.py` (new) | LSTM forecaster of a "normal current" band (the second attempt; superseded by the autoencoder). |
| `src/esp_failure_clf.py` (changed) | `--no_band` option; band features. **Now out of date**: the autoencoder inputs changed. Rerun only if the risk model is still wanted. |
| `docs/literature_notes.md`, `Literature/*.pdf` | SPE-214462, HF-ESPNet (Sci Rep 2026), Khalili rule system (preprint), Gong MK-ESPFDM (Sensors 2025). |

**Validation (out-of-fold, 105 failures, default sensitivity K = 4σ):**
- 26% of failures are flagged Abnormal ≤30 days before (median 16 days); ~2 abnormal episodes per
  healthy well-year.
- At K = 3: 30% / 3.3 episodes. At K = 5: 20% / 1.5.
- Diagnoses with the most days before failure: emulsion as water cut rises 5.6×; sand / solids
  slugging 4.5×; motor cooling 4.2× (4 wells only).

**Known issues / open questions:**
- The current band is wide (≈ ±8 A on 35 A) because healthy residuals are heavy-tailed. Kept on
  purpose; the load-index band is tighter.
- Many abnormal days get only a general diagnosis ("cause unconfirmed", "from current pattern
  only", "readings unlike this well's normal").
- No teardown (DIFA) causes, so diagnoses are *likely* causes and cannot be confirmed.
- HF-ESPNet may use this same dataset (58k samples); not confirmed. Find Khalili 2025 CatBoost.
- Could not download: Yang 2022 (Hindawi) and the AUC thesis (bot check). Save them from a browser.

**Possible next steps:** commit; tune or extend the rules (e.g. use well-test BFPD drop, PIP
trend); per-pump evaluation like PFA (RUL within 60 days); Weibull lifing / RUL; read
Mohamed 2025 (ESP survival) and Hoefel 2023 (surface-power diagnosis).

---

# Transcript
## You — 2026-12-08T07:25

Please train using LSTM the ampere reading followsuit this


<pasted_content id="2ac3">
omplete Table Mapped to Time-Series Literature
 
Current Pattern    Linear Time-Series Behavior    Likely Fault / Diagnosis    Open-Access Time-Series Literature
Normal Operation    Stationary band near nameplate FLA; low rolling variance (\(\sigma \)) and zero net slope    Healthy pump operating at design rate and fluid gravity    Khalili et al. (2025) (Rules 301–350 SPC baseline);
Zhao et al. (2022)
Gradual Decline to Underload Trip    Monotonic negative slope (\(dI/dt < 0\)) until hitting low-amp cutoff    Pump-off (well inflow rate lower than pump capacity; fluid level drops to intake)    Khalili et al. (2025) (Underload & negative slope rules);
Yasmin (ITB)
Sawtooth / Cycling Pattern    Periodic square/sawtooth pulse train: 0 A flatline (timer delay), inrush spike, and negative ramp to trip    Pumping off with automatic restart (well intermittently refills during shut-in)    Zhao et al. (2022) (Cyclic SPC control-chart rules); Patri et al. (2014) / SPE-170680-MS
Erratic Spikes & Drops (Hashy Band)    High-frequency, non-stationary oscillations (high rolling standard deviation) around depressed mean current    Free gas interference (gas bubbles compressing and expanding inside pump stages)    PMC / Energies (2026) (13-day linear SCADA current oscillations 40–58 A); Yasmin (ITB)
Sharp Drop + Flat Low Band    Abrupt negative step-change to ~40–60% of FLA followed by flat low-variance plateau before trip    Gas lock (pump vapor-locked and spinning without liquid) or
broken shaft / sheared coupling    Khalili et al. (2025) (Flat-lining & step-drop rules);
AUC Thesis (2025)
 (Shaft breakage trajectories)
Gradual Rise to Overload Trip    Slow, steady positive upward drift (\(dI/dt > 0\)) over hours or days until high-amp trip    Increasing fluid density/viscosity (rising water cut, emulsion, heavy oil) or
scale/paraffin buildup    Zhao et al. (2022) (SPC consecutive-point upward trend rules); Khalili et al. (2025)
Sudden High-Amp Spike & Trip    Instantaneous step-jump to locked-rotor amps (LRA) followed by immediate
0 A trip    Seized pump/motor (sand bridging, debris jam, bearing failure) or
downhole electrical short    AUC Thesis (2025) (Pump sticking, motor/cable short trajectories); Khalili et al. (2025)
Erratic High Spikes    Sparse, sudden positive outliers above rolling baseline without immediate trip    Solids/sand slugging passing through impellers or
intermittent mechanical rubbing    Khalili et al. (2025) (Transient surge/spike rules);
SPE-214462-MS
 (Baker Hughes)
Periodic / Rhythmic Swings    Regular sine-wave or repeating slow oscillations across the time window    Surface power/voltage fluctuations or
slugging flow in the tubing/flowline    Zhao et al. (2022) (Alternating/periodic SPC run rules); Patri et al. (2014)
Phase Current Imbalance    Divergent time-series tracks across phases (\(I_A, I_B, I_C\)) where one phase stays offset    Unbalanced surface supply voltage,
high-resistance/loose connection, or early winding/cable fault    Khalili et al. (2025) (Multi-phase current/voltage rules);
PM
 
 
</pasted_content id="2ac3">

## Claude — 2026-12-08T07:25

I'll start by looking at the project and the existing LSTM work.

## Claude — 2026-12-08T07:25

There's already a rule-based amp-card classifier (`esp_ampcard.py`). Let me read the rest of it and the latest notes before deciding how to map the 10 patterns.

## Claude — 2026-12-08T07:27

Hashy band (1) and periodic swings (25) are nearly empty, and "Other" is large. Let me look at the metric distributions to set thresholds from the data instead of guessing.

## Claude — 2026-12-08T07:30

Training took about a minute. Let me check the example plot to confirm the labelled patterns look like what the table describes.

## Claude — 2026-12-08T07:32

With stricter rules the labels are more faithful, but the rare patterns get even rarer (periodic swings: 12 windows). Let me check the plot again.

## Claude — 2026-12-08T07:32

I trained the LSTM: it sorts each well's daily ampere readings into the patterns from your table. Most of the clear patterns are recognised well, but the rare ones aren't yet reliable.

**How it works:** the table describes each pattern's shape, so I turned those descriptions into rules and used them to label every 30-day window of every well's current (47,291 windows, 88 wells). Then a bidirectional LSTM learned to recognise the patterns from the current sequence alone. I tested it on wells it never saw during training (5 rounds, holding out different wells each time). The code is in `src/esp_amp_pattern_lstm.py` and the whole run takes about a minute.

## How well it recognises each pattern (on unseen wells)

| Pattern | Windows | Correct when predicted (precision) | Share found (recall) | Failure within 30 d | vs. average |
|---|---|---|---|---|---|
| Normal operation | 26,767 | 0.95 | 0.97 | 5.4% | 0.96× |
| Sawtooth / cycling | 1,069 | 0.93 | 0.93 | **13.9%** | **2.5×** |
| Shutdown (off) | 6,000 | 0.99 | 0.99 | 4.4% | 0.79× |
| Gradual decline to underload | 257 | 0.33 | 0.77 | 5.2% | 0.94× |
| Gradual rise to overload | 325 | 0.26 | 0.49 | **12.1%** | **2.2×** |
| Sharp drop + flat low band | 48 | 0.23 | 0.42 | – | – |
| Hashy band (gas interference) | 150 | 0.24 | 0.12 | – | – |
| Sudden high-amp spike & trip | 46 | 0.16 | 0.15 | – | – |
| Erratic high spikes | 1,683 | 0.26 | 0.18 | 5.2% | 0.94× |
| Periodic / rhythmic swings | 12 | 0 | 0 | – | – |
| Other (no pattern matched) | 10,934 | 0.85 | 0.80 | 5.6% | 1.0× |

Overall accuracy is 89%. The average score across patterns (macro-F1) is only 0.48, because the rare patterns are hard. On average, 5.6% of windows are followed by a failure within 30 days; the last column compares each pattern to that.

## What the results show

- **Cycling and gradual rise to overload are the useful warning signs.** A failure follows within 30 days about 2.2–2.5 times more often than average. This matches the cycling result from the earlier amp-card work.
- **The rare patterns have too few examples to learn from.** Periodic swings has only 12 windows, so the model never predicts it. Spike & trip, sharp drop and hashy band come from only a few events each.
- **Phase current imbalance can't be detected.** The data has one current column, not the three phase currents (I_A, I_B, I_C). I left it out and noted that in the outputs.
- **Some shapes only show up roughly in daily data.** The locked-rotor inrush lasts under a second and the sawtooth happens within hours, so with one reading per day they appear as "high day, then pump off" and "repeated on/off" instead.

## Limitations

- **The LSTM copies my rules; it doesn't independently confirm the faults.** It learns to reproduce the rule labels from the raw current, so it can only be as good as the rules. Real verification needs failure reports or pull records.
- **My first version of the rules was wrong in two places, and I fixed them.** The example plot showed "gradual rise/decline" catching one-day jumps and "periodic swings" catching flat steps. After the fix, the examples match the table's descriptions (see `output/amp_pattern_lstm/examples.png`).
- **"Other" covers 23% of windows.** These are mostly current that sits steadily above or below its baseline, or restarts at a new level. The table has no pattern for those.

The model is saved to `model/esp_amp_pattern_lstm.pt`. The other outputs are in `output/amp_pattern_lstm/`: a CSV with each window's label, prediction and probabilities, the metrics, a confusion matrix plot and the failure table. Nothing is committed yet.

A possible next step is adding synthetic examples of the rare patterns to training, so the model can learn them. Should I commit this?

## You — 2026-12-08T07:34

I think the idea is to set (in real life case), ampere pattern what is normal using LSTM rather than pattern recognition

## Claude — 2026-12-08T07:35

Got it. You want the LSTM to learn what normal current looks like for a well, and then flag readings that fall outside that, instead of sorting windows into named patterns. That's a different design:

- **Normal model:** an LSTM trained only on healthy periods (away from failures). From the last 30 days of current and the frequency set-point, it predicts tomorrow's current as a band (5th–95th percentile) in amps.
- **Anomaly:** actual current outside the band on most recent days raises an alarm. The table is then used only to *describe* the deviation (below band and drifting = underload/pump-off, above band and rising = overload, etc.), not as the model.
- **Check:** does the alarm come before real failures, and how many false alarms does it give, compared with the simple ±20% rule?

## Claude — 2026-12-08T07:37

Let me check the well plot again.

## Claude — 2026-12-08T07:37

I rebuilt it as a normal-behaviour model: an LSTM learns what each well's current normally looks like, and an alarm goes off when the actual current leaves that range. The model works as a monitor, but with daily current alone it doesn't predict failures much better than the simple ±20% rule.

**How it works** (`src/esp_amp_normal_lstm.py`)
- **What it's trained on:** only healthy periods, meaning days that are not in the 30 days before or 60 days after a failure.
- **Inputs:** the last 30 days of current (relative to the well's own baseline), which days the pump was off, and the frequency set-point, including today's.
- **Output:** the expected current for today in amps, with a band around it. The band is set so that 98% of healthy days fall inside it; on held-out wells it was 97.3%.
- **Alarm:** the current is outside the band on at least 3 of the last 5 days. Days during a restart aren't scored.
- **Using the table:** the table no longer drives the model. Once an alarm fires, it only names what kind of departure it is, such as a gradual decline below the band or erratic spikes.

**Results on wells the model never saw (105 failures)**

| | Failures alarmed ≤30 d before | Median warning | False alarms per well-year | Healthy days in alarm |
|---|---|---|---|---|
| LSTM normal band | 10.5% | 21 d | 0.82 | 1.2% |
| Rule: current ±20% from baseline | 10.5% | 19 d | 0.58 | 3.0% |

**What this means**
- **It's a useful monitor.** It tracks each well's normal current within 0.8 A on average and adjusts for frequency changes. You get an expected value and a band in amps, which the simple rule can't give you. The example plot is `output/amp_normal_lstm/well_DEEPWATER-05YWY5.png`; it flags the step-up before the March 2020 failure.
- **It doesn't predict failures better than the rule.** It catches the same 10.5% of failures and its score barely separates pre-failure days from healthy ones (AUC 0.52, where 0.5 is chance). This matches the earlier finding that daily current alone carries little failure signal; the other sensors and well tests carry more.
- **Some deviation types come before failures more often, but the evidence is thin.**

| Deviation type | Failure within 30 d vs. average (5.5%) | Wells behind it |
|---|---|---|
| Step up above normal | 6.5× | 6 |
| Hashy band (gas) | 4.3× | 5 |
| Erratic high spikes | 2.0× | 7 |

  Each of these rests on 5–7 wells, so treat them as leads, not conclusions.

**Remaining weakness:** right after a restart, the expected value can still swing (see mid-2020 in the plot). The band also takes a few days to adjust when the current settles at a new steady level.

**Fixes made along the way:** my first run had a bug that put the deviation labels on the wrong days, and its band was too tight, giving 4 false alarms per well-year. Both are fixed in the results above.

Outputs are in `output/amp_normal_lstm/`: daily expected current, band and alarms per well in `scores.csv`, plus the evaluation files. The model is saved to `model/esp_amp_normal_lstm.pt`. I've kept the earlier pattern classifier in the repo, and nothing is committed yet.

A natural next step is feeding the band score into the existing failure-risk model alongside the other sensors, where it may help more than it does alone. Should I commit both scripts?

## You — 2026-12-08T07:38

add the band score to the failure risk model

## Claude — 2026-12-08T07:38

I'll look at how the risk model already takes in the autoencoder and amp-card features.

## Claude — 2026-12-08T07:39

Now I'll make the features rely only on columns already saved in `scores.csv`, and wire them into the risk model.

## Claude — 2026-12-08T07:39

Re-running the band script to confirm the refactor gives the same results, then two tagged risk-model runs (with vs. without the band). Tagged runs don't touch the app's saved model.

## Claude — 2026-12-08T07:43

The app's scoring path works: `score_wells` now runs the band model on the incoming data and feeds the band features into the risk model. I'll remove the extra seed-test output folders I created.

## Claude — 2026-12-08T07:43

I added the band score to the failure-risk model and retrained the model the app uses. It helps a little and never made results worse in my tests, but the gain is small.

**Results** (5 rounds holding out different wells, 105 failures, same settings as before):

| | AUC | PR-AUC | Failures alarmed ≤30 d before | False alarms per well-year |
|---|---|---|---|---|
| Before (no band) | 0.653 | 0.130 | 22.9% | 0.91 |
| **With band (now live)** | **0.665** | **0.131** | **25.7%** (3 more failures) | 0.96 |

I repeated the comparison with two other random seeds. With the band, AUC was the same or up to 0.012 higher, and the share of failures caught was the same or up to 4 points higher. False alarms also rose a little in both repeats.

**Why the gain is small:** the 14 band features account for only 1% of the model's importance. Most of that comes from the 7-day average distance outside the band. The seven deviation-type counts (step up, hashy band, etc.) are never used, because each type happens too rarely for the model to learn from. Run age, temperatures, pressures, well tests and the existing autoencoder still drive the risk.

**What changed:**
- **`src/esp_amp_normal_lstm.py`:** now has a `score(raw)` function so the app can score new data with the saved band model, and `band_features()` to turn the band output into daily features.
- **`src/esp_failure_clf.py`:**
  - Training reads the band scores from the band script's held-out-wells output, so each well is scored by a band model that never saw it.
  - The app's scoring (`score_wells`) runs the saved band model whenever the model's settings file says `uses_band`.
  - A new `--no_band` option leaves the band out, for comparison runs.
- **Retrained and saved:** `model/esp_failure_lgbm.txt` and `esp_failure_lgbm.json` now include the band. I ran the app's scoring on 3 wells and it works.

**Run order is now:** `esp_lstm_ae.py`, then `esp_amp_normal_lstm.py`, then `esp_failure_clf.py`. If the band output is missing, the last step stops with a message telling you to run the band script first.

The two comparison runs are saved in `output/failure_clf_band/` and `output/failure_clf_noband/`. Nothing is committed. I can add this comparison to `docs/esp_failure_risk_notes.md` the way we did for the current-only test.

Should I commit the two new scripts, the risk-model change and the retrained models?

## You — 2026-12-08T07:52

Access the literature directory and read spe-214462-ms-bkr-licensed.pdf, this is what I have more in mind

## Claude — 2026-12-08T07:52

I've read the whole paper. Before proposing anything, I'll check which of the paper's inputs this dataset actually has: voltage, fluid density inputs, and run-life history for a survival model.

## Claude — 2026-12-08T07:53

## What SPE-214462-MS describes

Baker Hughes' Predictive Failure Analytics (PFA) is not a single LSTM. It combines four models, and their weights are tuned per field with a Bayesian optimiser. Every day it outputs two things: the remaining useful life (RUL) and the probability of each failure mode.

1. **Lifing model:** a Weibull survival curve fitted to the field's run lives. It gives the baseline RUL that every pump starts from.
2. **Machine-learning models** (XGBoost and neural networks) trained on sensor time series to predict failure modes.
3. **Expert rule engine** that raises damage events: broken shaft, low power, high power, upthrust/downthrust, sand. It only runs after a pump cycle, a set-point change or a period of steady running, and it uses steady values with transients filtered out.
4. **Physics-plus-data expected-power model.** I think this is the part you mean:
   **P_expected = P_baseline × f(ΔFreq, ρ_avg, pump health) ± P_uncertainty**
   Each pump gets its own baseline. The expected value adjusts for frequency and fluid density, and the uncertainty band comes from voltage, current and frequency noise. When actual power is below expected, it suggests gas lock; above expected suggests sand. The two example cases in the paper:
   - **ESP-1:** power fell below expected, followed by a broken shaft. The predicted RUL dropped to about 2 months.
   - **ESP-2:** intake pressure and current fell while motor temperature rose. PFA flagged sand; chemical treatment brought the RUL back up.

The paper also scores each pump rather than each day. A failed pump counts as caught if the predicted RUL is within 60 days of the actual failure. PFA's result was 56% of failures caught, 90% of running pumps correctly left alone, and 73% balanced accuracy.

## How that fits this dataset

| Paper input | Available here? |
|---|---|
| Current, frequency | Yes, daily |
| Voltage (for power = V × I) | `OUT_VOLT`, recorded on 87% of running days |
| Fluid density | Yes: from API gravity and water cut (BSW), from well tests |
| Run lives for the Weibull curve | 105 failed runs and 95 still-running (censored) runs |
| 1-minute data, OEM operating window, teardown failure causes | No. The data is daily, there are no pump curves, and failures are labelled 1/2 without a cause |

## What I'd build

1. **Expected-current model, paper style.** A physics part: current scales with frequency squared and fluid density from the pump affinity laws. A learned part: the LSTM learns each pump's own baseline and how it drifts as the pump ages ("pump health"). It is trained on steady running days only. The band comes from the measurement noise. This replaces the current band model, which is purely data-driven and has no physics.
2. **Damage events** from the deviation:
   - low power: below band, with intake pressure stable or rising (gas lock / broken shaft)
   - high power: above band, with intake pressure falling and motor temperature rising (sand)
3. **Weibull lifing**, giving a baseline RUL.
4. **Ensemble.** The lifing model is shortened by the damage events and by the risk model, which gives a daily RUL and failure-mode probabilities.
5. **Evaluation per pump**, the same way the paper does, so the numbers compare directly with its 56% / 90% / 73%.

The failure-mode probabilities in steps 2 and 4 can't be checked against real causes, because the data has no teardown reports. They would describe the likely mode, not confirm it.

Which scope should I build: only step 1, the expected-current model with low/high-power events (about one session), or the full chain through RUL and per-pump evaluation (steps 1–5)?

## You — 2026-12-08T07:53

Or can you find similar journals/books/papers

## Claude — 2026-12-08T07:53

I'll search for related papers: expected-power and physics-hybrid ESP models, normal-behaviour models for motor current, RUL prediction for ESPs, and amp-chart diagnosis.

## Claude — 2026-12-08T07:54

I found good matches. One more round for the papers the PFA paper builds on, plus digital-twin "expected current" models and the standard books.

## Claude — 2026-12-08T07:54

I found about a dozen closely related works. Only a few are open access; most SPE/OnePetro papers show only the abstract without a subscription. They're grouped by how close they are to the PFA approach.

## 1. Closest to PFA: hybrid physics + ML, risk of failure and RUL

| Work | Why it's relevant | Access |
|---|---|---|
| **Silvia, Prior & Gilad (2022), OTC.** "Case Study: Predicting ESP Failures Using AI" | The earlier PFA paper that SPE-214462 builds on. It combines AI, life-data analysis, physics and expert rules into a remaining-life estimate. In one case it flagged a grounded downhole sensor 2 weeks before the failure. | Paywalled ([record](https://searchworks.jioinstitute.edu.in/articles/edsair__edsair.doi...........f2bb3074279976f37d38b2045d205398)) |
| **SPE-225275-MS (2025), SPE ESP Symposium.** "Risk of Failure and Remaining Useful Life Prediction for ESPs" | The most recent SPE match. An ML + physics engine gives risk of failure and RUL at several confidence levels. Its misses were mostly bad data or sudden failures with no warning signs, which also fits what we see in this dataset. | Abstract only ([OnePetro](https://onepetro.org/SPEESP/proceedings-abstract/25ESP/788074)) |
| **"A Hybrid Physical and Machine Learning Model to Diagnose Failures in ESPs"** (SPE MEDT 2023) | Physics combined with ML to classify specific failure modes, using high-frequency data. | Abstract only ([OnePetro](https://onepetro.org/SPEMEDT/proceedings-abstract/23MEDT/23MEDT/D031S017R004/519860)) |
| **HF-ESPNet (2026), *Scientific Reports*.** A physics-informed multi-modal transformer for ESP maintenance and RUL | Predicts failure (yes/no) and RUL together with physics constraints. The authors report it beats standard ML and deep-learning baselines. | **Open access** ([Nature](https://www.nature.com/articles/s41598-026-56666-4)) |
| **AUC thesis (2025).** "Detecting ESP Failures and Estimating Run Life Using ANNs" | LSTM and random-forest RUL models plus failure-type classification on more than 4,000 ESPs from Egypt's Western Desert (reported R² > 0.96). It's already cited in your pattern table. | **Open access** ([PDF](https://fount.aucegypt.edu/cgi/viewcontent.cgi?article=3662&context=etds)) |

## 2. Normal-behaviour models / anomaly detection (the "what is normal current" idea)

| Work | Why it's relevant | Access |
|---|---|---|
| **Alamu et al. (2020), OTC-30468-MS, Shell.** "ESP Data Analytics: Deep Autoencoders for Intelligent Surveillance" | An autoencoder learns stable ESP behaviour and sends alerts when a sensor leaves it. Shell uses it in production. It's the closest published relative of your `esp_lstm_ae.py`. | Paywalled; there's an unofficial copy on [Scribd](https://www.scribd.com/document/628768060/ESP-otc-30468-ms) |
| **Contrastive Siamese representation learning for ESP predictive maintenance** (arXiv 2026) | Unsupervised detection with adaptive thresholds. | **Open access** ([arXiv](https://arxiv.org/pdf/2609.22360)) |
| **"Data Anomaly Detection of ESP Based on Self-Learning Neural Network of Sequential Coding"** | A CNN autoencoder on ESP sequences including current, compared with Isolation Forest. | [ResearchGate](https://www.researchgate.net/publication/387661083_Data_Anomaly_Detection_of_Electric_Submersible_Pump_Based_on_Self-Learning_Neural_Network_of_Sequential_Coding) |
| **Review on fault diagnosis of ESPs using ML** (2025) | Covers LSTM-CNN early warning from electrical data, and TAN-ATA: an LSTM model with attention and adaptive thresholds. Good for finding more references. | [ResearchGate](https://www.researchgate.net/publication/397917844_Review_on_Fault_Diagnosis_of_Electric_Submersible_Pump_using_Machine_Learning) |
| **Nguyen et al. (2020), ADIPEC** event-detection framework (cited in the PFA paper) | I couldn't find the paper itself. The related Schlumberger patent, *US10385857B2 "ESP event detection"*, describes the same automatic event-detection idea. | [Google Patents](https://patents.google.com/patent/US10385857) |

## 3. Rule-based and amp-pattern diagnosis (the expert-rule side of PFA)

- **Yang et al. (2022), *Mathematical Problems in Engineering*.** ESP fault diagnosis from SPC rules plus real-time data fusion. It covers tubing leak, pump wear, broken shaft, gas and plugging, and is probably the "Zhao et al. 2022" source in your table. Open access ([Wiley](https://onlinelibrary.wiley.com/doi/10.1155/2022/8497299)).
- **"A Rule-Based Expert System for Real-Time Fault Diagnosis in ESP Systems"** (2025 preprint). It pairs threshold rules with ML trend detection, e.g. "rising GOR trend → possible gas lock". This looks like the "Khalili et al. 2025" rules in your table. Open access ([Research Square](https://www.researchsquare.com/article/rs-7454357/v1)).
- **"A Fault Diagnosis Model of an ESP Based on Mechanism Knowledge"** (2025). It builds physical mechanism knowledge into the diagnosis. Open access ([PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12031377/)).
- **"Dual-Level ESP Failure Classification"** (2025), *Energies*. A failure-mode taxonomy linked to root causes; useful if you ever get teardown (DIFA) reports. Open access ([MDPI](https://www.mdpi.com/1996-1073/18/15/3943)).
- **"Applying ML Models to Diagnose Failures in ESPs"** (University of Oklahoma thesis). Open access ([SHAREOK](https://shareok.org/items/781d32f1-e31c-4ff3-a368-d6ec7a44c204/full)).

## 4. Books and standards (from my own knowledge, not from this search)

- **Takacs, G. *Electrical Submersible Pumps Manual*** (2nd ed., Gulf Professional, 2017). The standard reference for ammeter-chart reading and the pump physics: affinity laws and how power changes with fluid density.
- **API RP 11S, *Recommended Practice for the Operation, Maintenance and Troubleshooting of ESP Installations*.** The original source of the classic amp-chart patterns.
- **Brown, K.E. *The Technology of Artificial Lift Methods*, Vol. 2b.** The classic ESP design and diagnosis chapters.

## Gaps

- **No open paper describes the PFA expected-power formula in detail.** The physics behind it (pump power scaling with frequency³ and fluid density) is in Takacs. I didn't find a published ESP model that flags deviations from an expected current based on fluid density. The closest is an ESP control patent ([US11913444](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11913444)) that estimates flow and density from the affinity laws.
- **No paper trains a deep survival model (e.g. a Weibull neural network) on ESP run lives.** PFA uses a classic Weibull fit.

The five open-access papers can go straight into `Literature/`: HF-ESPNet, the AUC thesis, Yang 2022, the rule-based expert system and the mechanism-knowledge paper. The paywalled SPE/OTC papers need your OnePetro access.

Should I download the five open-access papers into `Literature/` and summarise them the way I did SPE-214462?

Sources:
- [SPE-214462-MS (Baker Hughes PDF)](https://dam.bakerhughes.com/asset/460ab485-2e32-45ae-a64b-59e518cbff75/spe-214462-ms-bkr-licensed.pdf)
- [SPE-214462-MS on OnePetro](https://onepetro.org/SPEIOGS/proceedings-abstract/22AIS/2-22AIS/D021S004R003/515674?trk=public_post_comment-text)
- [SPE-214462-MS on ResearchGate](https://www.researchgate.net/publication/374165522_Case_Study_Predicting_Electrical_Submersible_Pump_Failures_Using_Artificial_Intelligence_and_Physics-Based_Hybrid_Models)
- [Silvia, Prior & Gilad 2022 (OTC) record](https://searchworks.jioinstitute.edu.in/articles/edsair__edsair.doi...........f2bb3074279976f37d38b2045d205398)
- [SPE-225275-MS: Risk of Failure and RUL for ESPs](https://onepetro.org/SPEESP/proceedings-abstract/25ESP/788074)
- [Hybrid Physical and ML Model to Diagnose ESP Failures](https://onepetro.org/SPEMEDT/proceedings-abstract/23MEDT/23MEDT/D031S017R004/519860)
- [HF-ESPNet, Scientific Reports](https://www.nature.com/articles/s41598-026-56666-4)
- [AUC thesis (PDF)](https://fount.aucegypt.edu/cgi/viewcontent.cgi?article=3662&context=etds)
- [Alamu et al. OTC-30468-MS (Scribd copy)](https://www.scribd.com/document/628768060/ESP-otc-30468-ms)
- [Contrastive Siamese learning for ESP maintenance (arXiv)](https://arxiv.org/pdf/2609.22360)
- [ESP CNN autoencoder anomaly detection](https://www.researchgate.net/publication/387661083_Data_Anomaly_Detection_of_Electric_Submersible_Pump_Based_on_Self-Learning_Neural_Network_of_Sequential_Coding)
- [Review on ESP fault diagnosis using ML](https://www.researchgate.net/publication/397917844_Review_on_Fault_Diagnosis_of_Electric_Submersible_Pump_using_Machine_Learning)
- [US10385857B2 ESP event detection](https://patents.google.com/patent/US10385857)
- [Yang et al. 2022, SPC rules + data fusion](https://onlinelibrary.wiley.com/doi/10.1155/2022/8497299)
- [Rule-based expert system for ESP fault diagnosis](https://www.researchsquare.com/article/rs-7454357/v1)
- [ESP fault diagnosis based on mechanism knowledge](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12031377/)
- [Dual-level ESP failure classification (MDPI)](https://www.mdpi.com/1996-1073/18/15/3943)
- [Applying ML models to diagnose ESP failures (SHAREOK)](https://shareok.org/items/781d32f1-e31c-4ff3-a368-d6ec7a44c204/full)
- [US11913444 ESP control patent](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11913444)

## You — 2026-12-08T07:55

yes please

## Claude — 2026-12-08T07:55

I'll download the five PDFs to the scratchpad first, check that each is really a PDF, then move them into `Literature/`.

## Claude — 2026-12-08T07:55

Two are real PDFs. The other three came back as HTML, probably bot-check pages. I'll see what those pages say and try alternative URLs.

## Claude — 2026-12-08T07:56

The Sensors paper downloaded. For Yang 2022 the only open copy listed is the Hindawi link that's blocked; I'll try Wiley's direct PDF link once.

## Claude — 2026-12-08T07:57

Wiley blocks it too, so I'll stop trying: these sites only serve the file to a real browser. I'll move the three PDFs that worked into `Literature/` and read them.

## Claude — 2026-12-08T07:57

I've read most of both texts. The two remaining parts matter here: the rule paper's appendix with the motor-current rules (1–60), and the end of the Sensors paper's results.

## Claude — 2026-12-08T07:58

I downloaded and read three of the five papers; the other two sites blocked automated downloads. The PDFs are in `Literature/` and my notes are in `docs/literature_notes.md`.

## Downloaded and read

**1. HF-ESPNet** (Khalili, Ahmadi & Keshavarz Moraveji, *Scientific Reports*, 2026). A transformer that predicts failure (yes/no) and remaining life together.
- **The idea worth borrowing:** physics is built into the training as penalty terms, so predictions that break known ESP behaviour are discouraged:
  - Hydraulics: power follows frequency³ (the pump affinity laws).
  - Motor heat balance: dT/dt = (P_loss − Q_cool) / C_th.
  - Vibration should only grow as the pump degrades.
- **How it builds remaining-life targets:** capped at 200 steps and reset after each repair. Runs that never failed are left out of the RUL loss but still used in training.
- **Treat its accuracy numbers with caution.**
  - It claims 97.8% accuracy, but its own confusion matrix (Fig. 7) works out to about 63%.
  - It splits by time, not by well, so the same wells appear in training and test.
  - The data isn't released, and the paper says "no datasets were generated or analysed".
- **It may use your dataset.** It describes "more than 58,000 samples" with the same kinds of columns as yours: current, pressures, motor temperature, vibration, pump type, depth, fluid properties, GOR and failure logs. Your file has 58,979 rows. An earlier paper by the same group, Khalili 2025 on CatBoost with "trend-based labeling", might describe the same data. I haven't confirmed this. If it is the same data, our 0.665 AUC on held-out wells is the realistic level, not their 0.989.

**2. Rule-based expert system** (Khalili et al., 2025; a preprint, not peer reviewed). This is the source of the "Rules 301–350" in your pattern table.
- It has 500 IF–THEN rules in 10 groups.
- Its current rules use fixed amps (normal is 80–120 A), and its own limitations section says they need a stable baseline. Its future work proposes "adaptive thresholds … ML-based baselines", which is what the per-well normal band does.
- **Its 94.3% accuracy comes from a simulated 72-hour dataset**, so it says nothing about real wells.
- Its reference list is the most useful part. It points to Mohamed 2025 (survival modelling of ESPs), Hoefel 2023 (ESP diagnosis from surface power), Wang 2022 (ammeter-card pattern recognition) and Nguyen 2020 (the event-detection paper PFA cites).

**3. MK-ESPFDM** (Gong et al., *Sensors*, 2025). Peer reviewed, with 1,373 real fault records from 10 years offshore. It's the most solid of the three.
- **Normalisation:** each well's normal current is set to 1, capped at 1.5. That's the same as our current/baseline ratio.
- **It gathers evidence first, then diagnoses:**
  1. Each parameter's recent trend becomes a symptom: increase, decrease, fluctuation or drop to zero.
  2. A knowledge graph narrows the 50 fault types to 4 candidates.
  3. A BiLSTM and an expert-rule engine both diagnose, and the more confident one wins. The rules include mutual exclusions, e.g. "current decreased" rules out pump-outlet blockage and insulation failure.
- **Results:** the correct fault is in the top 3 for 93% of cases, against 73% for a plain LSTM.
- **The catch:** it diagnoses faults already under way, 30–60 minutes ahead, not weeks ahead. It also needs fault-cause labels, which your data doesn't have.

## What the papers have in common
PFA and MK-ESPFDM both define "normal current" the same way:
1. Start from a per-well baseline.
2. Correct it for operating conditions (frequency, fluid density) with physics.
3. Turn deviations into symptoms, and symptoms into a diagnosis with rules.
4. Add a remaining-life model on top.

Our band model covers steps 1 and 3. The physics correction is the main missing piece. None of the open papers shows a verified result for daily data predicting failures weeks ahead.

## Could not download
Hindawi/Wiley and the AUC thesis site block automated downloads, so these two need to be opened in a browser and saved into `Literature/`:
- Yang 2022: https://downloads.hindawi.com/journals/mpe/2022/8497299.pdf
- AUC thesis: https://fount.aucegypt.edu/cgi/viewcontent.cgi?article=3662&context=etds

The CatBoost paper (Khalili 2025) is worth finding next, to check whether it describes your dataset.

## You — 2026-12-08T08:04

Ok here is what I want you to do. 
1. The ampere reading part. Just like I said, I need the ampere reading to "decode" what is normal. When it's abnormal based on the pattern what would be the diagnosis
2. Couple ampere reading with something else like in Baker Hughes paper to broaden the diagnosis (also based on any paper)
3. I would rather discard the esp risk ratio since it will make some people confused (and also the second plot) on the streamlit app.
4. The bottom line is, LSTM autoencoder to read any reading you think will give you enough reading with for now ruled based pattern based on any literatures

## Claude — 2026-12-08T08:05

I'll start with the Streamlit app, since that's where the changes land.

## Claude — 2026-12-08T08:17

Variable name clash: my new `oth` overwrote the list of the same name. Renaming it:

## Claude — 2026-12-08T08:19

I'll test the app headlessly with Streamlit's AppTest, which runs the full script on the real data and reports any exceptions.

## Claude — 2026-12-08T08:20

(The exit code 1 is just `grep` finding no lines to print; the render itself succeeded.)

## Claude — 2026-12-08T08:22

I've rebuilt the system around the LSTM autoencoder plus literature rules, and replaced the risk app with a diagnosis app. It works end to end, but it only catches about a quarter of failures in advance, and the diagnoses can't be confirmed against real failure causes.

**How it reads the data** (new module: `src/esp_diagnosis.py`)
1. **What normal looks like.** The LSTM autoencoder is trained only on healthy periods. For every signal it gives today's *expected* value and a normal band. I added two inputs:
   - **Voltage.**
   - **A physics load index**, Baker Hughes style: actual current divided by the current a healthy pump would draw at today's frequency and fluid density. Fluid density comes from API gravity and water cut. Current rises with frequency to the power 0.9 on this data (theory says 2), so I used the fitted value.

   Before failures, the load index is the second-strongest warning signal.
2. **Ampere reading.** When current or the load index leaves its band, the current-pattern rules from your table name the 30-day shape: decline, step drop + flat low band, sawtooth, hashy band, spike & trip, and so on.
3. **Coupled diagnosis.** The current symptom is read together with intake and discharge pressure, motor temperature, vibration, voltage, frequency and the well tests. 13 rules from SPE-214462, Gong 2025, the Khalili papers, Zhao 2022, Patri 2014 and Takács give the likely cause, with exclusions in the Gong style. For example, rising motor temperature rules out a broken shaft (it points to gas lock instead).
   - Each diagnosis shows its evidence, alternative diagnoses and sources.
   - If current moved but the load index stayed normal after a frequency or density change, the day is marked "Operating change", not a fault.

**Validation** (wells the autoencoder never saw, 105 failures, at the default sensitivity):
- **26% of failures** show an Abnormal status within 30 days before, with a median of 16 days' warning.
- **On healthy days,** about 2 abnormal episodes per well-year.
- **Lower the threshold for more warning, at the cost of more false alarms.** At 3σ, 30% of failures are flagged, but healthy wells get 3.3 episodes per year.
- **Diagnoses most often followed by a failure within 30 days:** emulsion as water cut rises (5.6× the average rate), sand / solids slugging (4.5×), motor cooling problem (4.2×, 4 wells only).

**App** (`esp_app.py`; I renamed `risk_app.py` with `git mv`, so the old version is still in git history):
- **Removed:** the risk score, risk plot, risk-driver plot and amp-card class lane.
- **Fleet table:** status, latest diagnosis and current pattern for each well.
- **Well chart:** current vs its LSTM-expected band, with abnormal and tripped periods shaded. The other readings are drawn below in the same way, and you choose which ones to show.
- **Selected day:** the diagnosis with its evidence and sources, plus a table of each signal's actual, expected and symptom.
- **Sensitivity slider** (3–5σ) and a guide listing all the rules.
- **Tested:** a headless run of the full app on the real data, including selecting a well and changing the sensitivity, raised no exceptions.

Run it with `streamlit run esp_app.py`.

**Things to know:**
- **The current band is wide**, about ±8 A on a 35 A pump. Healthy daily errors are heavy-tailed, so a tighter band would raise false alarms. The load-index band is much tighter (about ±20%), and that is where most current symptoms show up.
- **Many abnormal days get only a general diagnosis.** If no other signal confirms the cause, the app says "Overload / Underload (cause unconfirmed)" or "from current pattern only". "Readings unlike this well's normal" is the most common diagnosis before failures (5 of 27).
- **Diagnoses are likely causes.** Without teardown (DIFA) reports, they can't be checked against what actually failed.
- **The old risk model is now out of date.** Retraining the autoencoder changed its inputs. The app no longer uses `esp_failure_clf.py`, but if you still want it, rerun it.

Nothing is committed yet. Should I commit these changes?

## You — 2026-12-08T08:24

Can you save all this informations so we can continue tonight

## Claude — 2026-12-08T08:24

I'll save it the same way as your earlier sessions: a conversation note in `docs/`, plus a memory note so I pick up from here tonight. First I'll check the format of the earlier notes.

## Claude — 2026-12-08T08:24

The earlier notes are readable transcripts exported from the session log, so I'll do the same for today, with a "where we left off" summary at the top. First I'll find today's session log.

## Claude — 2026-12-08T08:25
Everything from today is saved (this file, `docs/literature_notes.md`, `Literature/`, and project memory). Nothing is committed yet. Should I commit today's work now as a safe checkpoint?

## You — 2026-12-08T08:25
Let me do it

## Claude — 2026-12-08T08:25
Sure, go ahead. Three things to watch when you stage:

- **`__pycache__/` files** show up as modified and untracked. You'll probably want to leave them out, or add `__pycache__/` to `.gitignore`.
- **`Literature/spe-214462-ms-bkr-licensed.pdf`** is a licensed Baker Hughes copy. If this repo is pushed anywhere public, leave it out; the other three PDFs are open access (CC BY).
- **`risk_app.py` → `esp_app.py`** is already staged as a rename (I used `git mv`). Commit it together with the new content of `esp_app.py`.

The new and changed code is in `src/esp_diagnosis.py`, `src/esp_lstm_ae.py`, `esp_app.py` and `docs/`. The retrained `model/esp_lstm_ae.pt` is needed for the app to run.

## You — 2026-12-08T08:27
what is the new name for the streamlit app?

## Claude — 2026-12-08T08:27
The app is now **`esp_app.py`** (it used to be `risk_app.py`). It's in the project root, and you start it with:

```
streamlit run esp_app.py
```

---

# Continued 2026-12-09: well-test rate + intake-pressure trend rules

`src/esp_diagnosis.py`: new context flags in `symptoms()` (`RATE_CH`/`RATE_DROP`/`RATE_RISE`:
well-test BFPD vs median of days t-90..t-30, ±15%; `PIP_CH`/`PIP_UP`/`PIP_DOWN`: 7-day median
sensor intake pressure vs 30 days ago, ±10%, running days only) and four rules in `candidates()`:

| Rule | Abnormal days | Wells | Failure ≤30 d | Lift |
|---|---|---|---|---|
| Production falling at steady intake pressure: pump degradation likely | 78 | 17 | 37.2% | 6.7× |
| Pump losing lift: wear, tubing leak or shaft failure (rate ▼, intake ▲) | 74 | 7 | 33.8% | 6.1× |
| Inflow decline, pump likely not at fault (rate ▼, intake ▼) | 46 | 9 | 4.3% | 0.8× |
| Higher fluid rate: load follows flow (overload + rate ▲) → status Operating change unless AE alarm | 57 | 4 | 0% | 0 |

Effect: "Readings unlike this well's normal" 353 → 289 days (lift 3.1× → 1.7×), "Underload
(unconfirmed)" 1.6× → 0.9×: the failures moved into the specific rules. Recall unchanged
(26% of 105 failures, median 16 days ahead); healthy abnormal episodes 2.05 → 2.0 per well-year.
Wellhead-pressure rise tested and dropped (no lift).
Caveat: the 15% / 10% thresholds were chosen on the same data, and the two top rules rest on
7-17 wells: treat the lifts as optimistic.
