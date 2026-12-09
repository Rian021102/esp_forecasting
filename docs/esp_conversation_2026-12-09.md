# ESP session: well-test rules, script clean-up, README (2026-12-09)

Follow-up to `esp_conversation_2026-12-08.md`. Project overview: `README.md` (new).
Full transcript below the summary.

## Where we left off

**Done today (all uncommitted):**
1. **Recovered yesterday's conversation**: it was already in `docs/esp_conversation_2026-12-08.md`;
   the last three exchanges (after the save) were appended.
2. **Well-test rate + intake-pressure rules** in `src/esp_diagnosis.py` (the "use well-test BFPD
   drop, PIP trend" next step). New flags in `symptoms()`: `RATE_DROP` / `RATE_RISE` (BFPD vs
   median of days t-90..t-31, ±15%), `PIP_UP` / `PIP_DOWN` (7-day median sensor intake pressure
   vs 30 days ago, ±10%). New rules (out-of-fold, failure within 30 d; base 5%):
   | Rule | Days | Wells | Fail ≤30 d |
   |---|---|---|---|
   | Production falling at steady intake pressure: pump degradation likely | 78 | 17 | 37% (6.7×) |
   | Pump losing lift: wear / tubing leak / shaft (rate ▼, intake ▲) | 74 | 7 | 34% (6.1×) |
   | Inflow decline, pump likely not at fault (rate ▼, intake ▼) | 46 | 9 | 4% |
   | Higher fluid rate: load follows flow (overload + rate ▲) → status Operating change | 57 | 4 | 0% |
   Recall unchanged (26% of 105 failures, median 16 days ahead); 2.0 healthy abnormal episodes
   per well-year (was 2.05). "Readings unlike normal" lift fell 3.1× → 1.7×. Wellhead-pressure rise
   tested and dropped (no lift). Caveat: thresholds chosen on the same data; few wells.
   App rule table (`esp_app.py` GUIDE) updated.
3. **Removed unused scripts** (`git rm`, recoverable from history): the 2024 root apps
   (`amperedet.py`, `app.py`, `isoapp.py`, `isoapp_masking.py`, `lstmanodet.py`), the 2024 `src/`
   experiments, `src/datascratch.py`, `src/datarelated/`, `notebook/`; the risk model
   (`src/esp_failure_clf.py`, `src/esp_amp_normal_lstm.py`, `model/esp_failure_lgbm.*`,
   `model/esp_amp_normal_lstm.pt`, `output/failure_clf*`, `output/amp_normal_lstm`, run logs) and
   all Keras `.h5` models. `lightgbm` no longer needed.
4. **`README.md`**: layout, data, pipeline, how the LSTM autoencoder reads the data (cleaning,
   masks, engineered features incl. the load index, per-well rolling scaling, 30×13 windows,
   architecture, masked loss, GroupKFold, threshold, σ), symptoms, pattern table, rules,
   statuses, validation, app, how to run, limitations, references.

**Remaining code:** `esp_app.py`; `src/esp_lstm_ae.py`, `src/esp_diagnosis.py`,
`src/esp_ampcard.py`, `src/esp_amp_pattern_lstm.py` (only `label_window` + `DIAGNOSIS` are used).

**Open items:**
- Commit today's work (user commits themselves).
- `__pycache__/` is tracked in git: add a `.gitignore`. `image/` holds old 2024 plots (not removed).
- `Literature/ELECTRICAL_SUBMERSIBLE_PUMPS_MANUAL_Desi.pdf` (Takács manual?) is untracked.
- The licensed `Literature/spe-214462-ms-bkr-licensed.pdf` was committed in 3f37fe9: do not push
  to a public remote.

**Possible next steps:** per-pump evaluation like PFA (flagged within 60 days before failure);
Weibull lifing / RUL; validate the new well-test thresholds more robustly (e.g. choose them
inside the CV folds); read Mohamed 2025 and Hoefel 2023.

---

# Transcript

## You — 2026-12-09T01:38

can you pull out all the conversation we had yesterday

## Claude — 2026-12-09T01:39

The whole conversation from yesterday (8 Dec) is saved in **`docs/esp_conversation_2026-12-08.md`**. It has two parts:

- **"Where we left off"** at the top: your plan, the files that were built, the validation results, known issues and possible next steps.
- **The full transcript** after that, with every message from 07:25 to the end of the session (times in UTC).

The file stopped at your "save all this" request, so I added the last three exchanges from the session log to the end: the reminders about what to stage in the commit, your "Let me do it", and the app's new name.

**Summary of yesterday:**
1. You asked me to train an LSTM on the ampere readings using your table of current patterns. I built a pattern classifier first, then a forecaster for the normal current band.
2. You asked me to add the band score to the failure risk model, which I did.
3. We read SPE-214462 (Baker Hughes), then I found and downloaded three related papers: HF-ESPNet, Khalili's rule system and Gong MK-ESPFDM. My notes on them are in `docs/literature_notes.md`.
4. You set the direction for the project:
   - learn what normal current looks like, and give a diagnosis when it isn't normal
   - combine current with the other readings
   - remove the risk score from the app
   - use an LSTM autoencoder to model normal behaviour, with diagnosis rules taken from the papers
5. That produced `src/esp_diagnosis.py`, the retrained `src/esp_lstm_ae.py`, and the app renamed from `risk_app.py` to **`esp_app.py`**.
6. Results on wells the model didn't train on: 26% of failures were flagged Abnormal up to 30 days before (median 16 days ahead), with about 2 false episodes per healthy well-year.

**About your commit:** `3f37fe9` includes two things I'd flagged to leave out:
- the `__pycache__/` files
- the licensed Baker Hughes PDF, `Literature/spe-214462-ms-bkr-licensed.pdf`

Don't push the PDF to a public remote. My note in the file is also uncommitted.

Do you want to pick up from the next steps in the "Where we left off" section?

## You — 2026-12-09T01:39

yes, continue from where we left off

## Claude — 2026-12-09T01:42

I'll add the rate and intake-pressure trend flags to `symptoms()` and the new rules to `candidates()`.

## Claude — 2026-12-09T01:46

Both new rules worked. Next I'll add them to the app's rule table and record the work in the notes.

## Claude — 2026-12-09T01:46

Last, a quick test that the app's own path (the final model, not the evaluation folds) runs with the new rules:

## Claude — 2026-12-09T02:00

I've done the next step from yesterday's list: the diagnosis now uses the trend in the well-test rate (BFPD) and in intake pressure, alongside the current. More of the abnormal days now get a specific cause. The rules are in `src/esp_diagnosis.py` and shown in the app.

**Why these rules:** more than half of the abnormal days (1624 of 2983) were getting only a vague label, such as "cause unconfirmed" or "readings unlike this well's normal". Well tests update about every 10 days, so I checked whether a change in rate or pressure, together with an abnormal current, says anything about failures that follow. In the results, the base rate is the 5% chance of a failure within 30 days on any day:

| New rule | When it applies | Days | Wells | Failure within 30 d |
|---|---|---|---|---|
| Production falling at steady intake pressure: pump degradation likely | rate down more than 15%, intake pressure steady | 78 | 17 | **37%** (6.7× base) |
| Pump losing lift: wear, tubing leak or shaft failure | rate down, intake pressure up more than 10% (fluid is there but not lifted) | 74 | 7 | **34%** (6.1×) |
| Inflow decline: pump likely not at fault | rate down, intake pressure down | 46 | 9 | 4% (below base) |
| Higher fluid rate: load follows flow | current above expected and rate up | 57 | 4 | 0%, now shown as status *Operating change* |

A rise in wellhead pressure made no difference to failure risk, so I left it out.

**Effect on the whole system:**
- The two pump-degradation rules now pick out more of the failures than any of the older rules.
- "Readings unlike this well's normal" went from 353 days to 289. Its rise in failure risk fell from 3.1× to 1.7× because the failures behind it moved into the specific rules.
- The share of failures flagged is unchanged: 26%, a median of 16 days ahead.
- False alarms fell very slightly, from 2.05 to 2.0 abnormal episodes per healthy well-year.

**Caveat:** I picked the 15% and 10% thresholds on the same data I measured them on, and the top two rules rest on only 7 and 17 wells. Treat the 6× figures as optimistic.

A test run of the app's own path on 8 wells worked, and the new diagnoses showed up with their evidence (for example, "well-test rate down 49%; intake pressure steady; current below expected"). I didn't open the Streamlit app itself. Results are also appended to the end of `docs/esp_conversation_2026-12-08.md`. Nothing is committed yet; as last time, I'll leave that to you.

Of the remaining next steps, I'd do the per-pump evaluation like PFA next: score each pump run on whether it was flagged within 60 days before failure. It would show whether these rules help where it matters. The other option is Weibull lifing / RUL.

## You — 2026-12-09T02:10

Ok look at all the scripts in every directory here and scrap the unecessary ones (not used anymore)

## Claude — 2026-12-09T02:11

Next I'll trace which scripts the current pipeline actually imports or loads.

## Claude — 2026-12-09T02:11

The "app" hits are just the common word "app", not real references. Next I'll check what the 2024 scripts and the notebook read, and how the notes describe them.

## Claude — 2026-12-09T02:19

I removed 21 scripts and one old model file with `git rm`. They are staged but not committed, so `git restore --staged --worktree <file>` brings any of them back. Before the commit, they also stay in git history.

**Removed** (none of these are imported or used by the current pipeline, and most read data from old `/Users/rianrachmanto/...` paths):
- **Root folder:** `amperedet.py`, `app.py`, `isoapp.py`, `isoapp_masking.py`, `lstmanodet.py`, and the Keras model `autoencoder_ampere.h5`, which only `app.py` used. These are the 2024 Streamlit apps.
- **`src/`:** the 2024 experiments `ampere_anomaly_det.py`, `autoencoder_ampere_s.py`, `copodtry.py`, `isoforest.py`, `isoforslidwind.py`, `lstmautoencoder02.py` and `newdata.py`, plus the scratch file `datascratch.py`.
- **`src/datarelated/`:** all six data-wrangling scratch scripts, so the folder is gone.
- **`notebook/scrath01.ipynb`:** a scratch notebook that only loaded a CSV, so `notebook/` is gone too.

**Kept** (the current pipeline):
- `esp_app.py`, which imports `esp_diagnosis.py`.
- `src/esp_diagnosis.py`, which imports the next three.
- `src/esp_lstm_ae.py` (the autoencoder).
- `src/esp_ampcard.py` (builds the 30-day current windows).
- `src/esp_amp_pattern_lstm.py`. The diagnosis uses its `label_window()` rules and `DIAGNOSIS` table. Its LSTM classifier itself is no longer used, but the module has to stay.

Also, a PDF I didn't add has appeared and is untracked: `Literature/ELECTRICAL_SUBMERSIBLE_PUMPS_MANUAL_Desi.pdf`, probably the Takács manual.

**Two scripts belong to the removed risk score:**
- `src/esp_failure_clf.py`, the LightGBM risk model. It is out of date since the autoencoder inputs changed.
- `src/esp_amp_normal_lstm.py`, the "normal current band" forecaster that the autoencoder replaced. Only `esp_failure_clf.py` still imports it.

Nothing in the app uses them now. Removing them would also make these redundant: the `model/esp_failure_lgbm.*` and `model/esp_amp_normal_lstm.pt` files and the `output/failure_clf*` and `output/amp_normal_lstm` folders.

Should I remove `esp_failure_clf.py` and `esp_amp_normal_lstm.py` with their models and outputs, or keep them in case you want the risk model back?

## You — 2026-12-09T02:27

You can remove them, and also add readme.md, explain in details how the lstm reads the data and so on

## Claude — 2026-12-09T02:28

The `.h5` files in `model/` are Keras models that only the deleted 2024 scripts loaded. I'll confirm the removals took and check that nothing else references them.

## Claude — 2026-12-09T02:29

No current script uses any of the nine `.h5` files. They are tracked in git, so I'll remove them the same way. Then I'll read the autoencoder and its helper modules to write the README accurately.

## Claude — 2026-12-09T02:29

Next, the docstrings and key parts of the current-window and pattern modules, the autoencoder's latest metrics, and how the app is laid out:

## Claude — 2026-12-09T02:31

Last, the pattern module's thresholds and its pattern-to-diagnosis table:

## Claude — 2026-12-09T02:31

I have what I need. Writing the README now.

## Claude — 2026-12-09T02:33

I'll check two claims in the README against the app code, and that the remaining modules still import cleanly after the deletions:

## Claude — 2026-12-09T02:39

I removed the two risk-model scripts with everything that belonged to them, and added a detailed **`README.md`** at the project root. The remaining modules still import cleanly. Nothing is committed yet.

**Removed** (staged with `git rm`, so all of it can be restored from git):
- `src/esp_failure_clf.py` and `src/esp_amp_normal_lstm.py`.
- Their models: `model/esp_failure_lgbm.*` and `model/esp_amp_normal_lstm.pt`.
- Their outputs: the 7 `output/failure_clf*` folders, `output/amp_normal_lstm/` and the two `run_current*.log` files.
- The 9 old Keras `.h5` models in `model/`, which only the scripts deleted earlier loaded.
- `lightgbm` is no longer needed by anything.

What's left:
- **Scripts:** `esp_app.py` and four modules in `src/`: `esp_lstm_ae.py`, `esp_diagnosis.py`, `esp_ampcard.py` and `esp_amp_pattern_lstm.py`.
- **Models:** three files in `model/`. The app needs only `esp_lstm_ae.pt`.

**What the README covers:**
- **How the LSTM reads the data, step by step:**
  - The 20 A "off" floor and the masks for gaps.
  - The four extra features, including the physics load index and why its exponent is 0.9 rather than 2.
  - How each well is scaled against its own recent past.
  - The 30-day windows of 13 features, trained on healthy periods only.
  - The network's shape, the masked loss and the training settings.
  - Cross-validation by well, and how the alarm threshold and normal spread are set.
- **How the model's reconstruction becomes an expected value and band in real units**, then the HIGH / LOW / ERRATIC symptoms and the context flags.
- **Reference material:** the current-pattern table, every diagnosis rule with its sources (including today's well-test rules), and what each status means.
- **Results, how to run it, limitations and references**, using the current numbers: 26% of failures flagged, a median of 16 days ahead, about 2 false episodes per well-year.

**Still to decide:**
- The `image/` folder holds 2024 plots from the old Keras models. It isn't a script, so I left it alone; say if you want it gone.
- `__pycache__/` folders are tracked in git and showed up again in this change. I'd add them to a `.gitignore`.
- The new Takács manual PDF in `Literature/` is untracked. Whether to commit it is your call.

## You — 2026-12-09T03:26

you can save this conversation?

## Claude — 2026-12-09T03:26

I'll save it the same way as the earlier sessions: a "Where we left off" summary plus the full transcript, exported from this session's log.
