"""ESP ampere-led diagnosis: LSTM-autoencoder "normal" + literature rules (daily data).

Three layers, after the "gather evidence, then diagnose" structure of Gong et al. (2025,
MK-ESPFDM) and the expected-power idea of Silvia et al. (SPE-214462-MS, Baker Hughes PFA):

1. NORMAL - an LSTM autoencoder (src/esp_lstm_ae.py), trained only on healthy periods,
   reconstructs the last 30 days of each well's readings. The reconstruction of today is
   the *expected* value of each signal; healthy residual spread gives a normal band.
   Signals: motor current, physics load index (current vs. the current a healthy pump
   would draw at this frequency and fluid density), intake / discharge pressure, motor
   and intake temperature, vibration, voltage, frequency.

2. SYMPTOMS - for each signal: HIGH / LOW (3-day mean residual beyond +-K sigma) or
   ERRATIC (7-day residual spread), plus the 30-day current *pattern* from the
   current-pattern table (rules in esp_amp_pattern_lstm.label_window), plus context:
   VSD set-point change, water cut rising, GLR high (well tests).

3. DIAGNOSIS - literature rules map symptom combinations to a likely fault, with
   exclusions (a symptom that rules a fault out, Gong et al. 2025 Table 3). Every
   diagnosis lists its evidence and references. These are *likely* causes: the data
   has no teardown (DIFA) reports to confirm them.

    python src/esp_diagnosis.py        # evaluate on out-of-fold autoencoder output
Run src/esp_lstm_ae.py first. Outputs: output/diagnosis/{daily.csv, events.csv,
diagnosis_vs_failure.csv, symptom_rates.csv, metrics.json}
"""
import json

import numpy as np
import pandas as pd
import torch

import esp_ampcard as ac
import esp_lstm_ae as ae
from esp_amp_pattern_lstm import label_window

OUT = ae.ROOT / "output" / "diagnosis"

# Signals read for symptoms: feature -> display name.
SIGNALS = {"CURRENT": "Motor current", "LOAD_IDX": "Load index (physics)",
           "PRESS_INT": "Intake pressure", "PRESS_DESC": "Discharge pressure",
           "TEMP_MOT": "Motor temperature", "TEMP_INT": "Intake temperature",
           "VIBRATION": "Vibration", "OUT_VOLT": "Voltage", "FREQUENCY": "Frequency"}
UNITS = {"CURRENT": "A", "LOAD_IDX": "×", "PRESS_INT": "psi", "PRESS_DESC": "psi",
         "TEMP_MOT": "°F", "TEMP_INT": "°F", "VIBRATION": "", "OUT_VOLT": "V",
         "FREQUENCY": "Hz"}
# Symptom thresholds (healthy residual sigma). Out-of-fold trade-off, 105 failures:
#   K=3: 30% of failures flagged <=30 d before, 3.3 abnormal episodes / healthy well-year
#   K=4: 26%, 2.1   (default)      K=5: 20%, 1.5
K_LEVEL = 4.0     # |3-day mean residual| > K sigma -> HIGH / LOW
K_ERRATIC = 3.5   # 7-day residual std > K - 0.5 sigma -> ERRATIC
FREQ_STEP = 0.03  # VSD set-point change: frequency moved > 3% vs 7 days ago
BSW_RISE = 5.0    # water cut up > 5 points vs 60 days ago
GLR_HIGH = 1.5    # GLR > 1.5x the well's median
# Well-test rate and intake-pressure trends (tested out-of-fold on abnormal days, 2026-12-09):
#   rate down + intake up 26% failure <=30 d (5x base); rate down + intake flat 15%;
#   rate down + intake down 2%; overload + rate up 0% (209 days).
RATE_REF_LAG, RATE_REF_WIN = 30, 60   # rate compared with the median of days t-90 .. t-30
RATE_STEP = 0.15  # well-test BFPD moved > 15% vs that reference
PIP_STEP = 0.10   # 7-day median intake pressure moved > 10% vs 30 days ago (running days)

NORMAL_PATTERNS = {"Normal operation", "Other", "Shutdown (off)"}
TRIP_DAYS = 3     # first days off after running: "Tripped", diagnosed from the run before

REFS = {
    "BH": "Silvia et al. 2023, SPE-214462-MS (Baker Hughes PFA)",
    "GONG": "Gong et al. 2025, Sensors 25:2444 (MK-ESPFDM)",
    "KH_RULES": "Khalili et al. 2025, rule-based expert system (preprint)",
    "KH_NET": "Khalili et al. 2026, Sci. Rep. 16:28543 (HF-ESPNet)",
    "ZHAO": "Zhao/Yang et al. 2022, SPC rules (Math. Probl. Eng.)",
    "PATRI": "Patri et al. 2014, SPE-170680-MS",
    "AUC": "Sobhy 2025, AUC thesis (failure trajectories)",
    "TAKACS": "Takács 2017, Electrical Submersible Pumps Manual",
    "API": "API RP 11S (ammeter chart interpretation)",
}


# ------------------------------------------------------------------ preparation
def _scale_params(eng):
    """Rolling median / IQR used by ae._rolling_z, kept to turn reconstructions into units."""
    g = eng.groupby("WELL_ID")
    med, iqr = {}, {}
    for c in ae.CONT:
        ref = g[c].transform(lambda s: s.shift(ae.BASE_LAG).rolling(ae.BASE_REF, min_periods=20)
                             .median())
        q75 = g[c].transform(lambda s: s.shift(ae.BASE_LAG).rolling(ae.BASE_REF, min_periods=20)
                             .quantile(0.75))
        q25 = g[c].transform(lambda s: s.shift(ae.BASE_LAG).rolling(ae.BASE_REF, min_periods=20)
                             .quantile(0.25))
        med[c] = ref
        iqr[c] = np.maximum(q75 - q25, 0.05 * ref.abs() + 1e-3)
    return pd.DataFrame(med), pd.DataFrame(iqr)


def prepare(raw):
    """Raw frame (wells_data_final.csv schema) -> (scaled frame, raw-unit frame, med, iqr)."""
    raw = raw.copy()
    raw["DATE"] = pd.to_datetime(raw["DATE"])
    if "FAILURE" not in raw:
        raw["FAILURE"] = 0
    raw = raw.drop(columns=["Unnamed: 0"], errors="ignore")
    raw = raw.sort_values(["WELL_ID", "DATE"]).reset_index(drop=True)
    raw["FAIL_EVENT"] = (raw["FAILURE"] > 0).astype(int)
    eng = ae.mark_exclusion(ae.engineer(raw))
    med, iqr = _scale_params(eng)
    df = ae.scale_per_well(eng)
    return raw, eng, df, med, iqr


def reconstruct(df, ckpt_path=None, device=None):
    """Final-model reconstruction of each day (XHAT_*, SIG_*, AE_SCORE, THRESH) for the app."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path or ae.MODEL_DIR / "esp_lstm_ae.pt", map_location=device,
                    weights_only=False)
    feats = ck["features"]
    if feats != ae.FEATURES:
        raise RuntimeError("Saved autoencoder uses other inputs: retrain src/esp_lstm_ae.py")
    model = ae.LSTMAE(len(feats)).to(device)
    model.load_state_dict(ck["state_dict"])
    out = pd.DataFrame(np.nan, index=df.index,
                       columns=["AE_SCORE"] + [f"XHAT_{c}" for c in feats]
                       + [f"SIG_{c}" for c in feats] + ["THRESH"])
    X, M, ends = ae.windows(df, df["WELL_ID"].unique(), ck["seq"], healthy_only=False)
    if X is not None:
        out.loc[ends, "AE_SCORE"] = ae.score(model, X, M, device)[:, 0]
        out.loc[ends, [f"XHAT_{c}" for c in feats]] = ae.recon_last(model, X, device)
        out.loc[ends, [f"SIG_{c}" for c in feats]] = np.tile(ck["sigma"], (len(ends), 1))
        out.loc[ends, "THRESH"] = ck["threshold"]
    return out


def oof_reconstruction(df):
    """Out-of-fold autoencoder output (each well scored by a model that never saw it)."""
    s = pd.read_csv(ae.OUT / "scores.csv", parse_dates=["DATE"])
    if "XHAT_CURRENT" not in s:
        raise SystemExit("output/lstm_ae/scores.csv has no reconstructions: rerun "
                         "src/esp_lstm_ae.py")
    cols = ["AE_SCORE", "THRESH"] + [c for c in s.columns if c.startswith(("XHAT_", "SIG_"))]
    m = df[["WELL_ID", "DATE"]].merge(s[["WELL_ID", "DATE"] + cols], on=["WELL_ID", "DATE"],
                                      how="left")
    m.index = df.index
    return m[cols]


# --------------------------------------------------------------------- symptoms
def expected_values(eng, df, rec, med, iqr, band_k=K_LEVEL):
    """Expected value and normal band (expected +- band_k sigma) per signal, in its units."""
    out = pd.DataFrame(index=df.index)
    for c in SIGNALS:
        xh = rec[f"XHAT_{c}"]
        sig = rec[f"SIG_{c}"]
        out[f"EXP_{c}"] = med[c] + xh * iqr[c]
        out[f"LO_{c}"] = med[c] + (xh - band_k * sig) * iqr[c]
        out[f"HI_{c}"] = med[c] + (xh + band_k * sig) * iqr[c]
        real = eng[f"M_{c}"] == 1
        out[f"ACT_{c}"] = eng[c].where(real)
        out[f"Z_{c}"] = ((df[c] - xh) / sig).where(real & df["HAS_BASE"])
    return out


def symptoms(raw, eng, vals, k_level=K_LEVEL):
    """Daily symptom per signal (HIGH / LOW / ERRATIC / NORMAL / '') plus context flags."""
    wells = raw["WELL_ID"]
    s = pd.DataFrame(index=raw.index)
    for c in SIGNALS:
        z = vals[f"Z_{c}"].clip(-15, 15)
        g = z.groupby(wells)
        zm = g.transform(lambda x: x.rolling(3, min_periods=2).mean())
        zs = g.transform(lambda x: x.rolling(7, min_periods=4).std())
        sym = np.where(zm > k_level, "HIGH", np.where(zm < -k_level, "LOW",
                       np.where(zs > k_level - 0.5, "ERRATIC", "NORMAL")))
        s[f"S_{c}"] = pd.Series(sym, index=raw.index).where(z.notna() | zm.notna(), "")
        s[f"ZM_{c}"] = zm
    gw = raw.groupby("WELL_ID")
    f = raw["FREQUENCY"].where(raw["FREQUENCY"] > 25)
    s["FREQ_CHANGE"] = ((f / f.groupby(wells).shift(7) - 1).abs() > FREQ_STEP).fillna(False)
    sg = eng["SG_MIX"]
    s["SG_CHANGE"] = ((sg / sg.groupby(wells).shift(30) - 1).abs() > 0.01).fillna(False)
    s["BSW_RISE"] = ((raw["BSW"] - gw["BSW"].shift(60)) > BSW_RISE).fillna(False)
    glr_med = gw["GLR(SCF/BFPD)"].transform("median").replace(0, np.nan)
    s["GLR_HIGH"] = (raw["GLR(SCF/BFPD)"] / glr_med > GLR_HIGH).fillna(False)
    # Well-test rate vs its own recent level (tests are ~10 days apart: no daily noise).
    ref = gw["BFPD"].transform(lambda x: x.shift(RATE_REF_LAG)
                               .rolling(RATE_REF_WIN, min_periods=20).median())
    s["RATE_CH"] = raw["BFPD"] / ref.replace(0, np.nan) - 1
    s["RATE_DROP"] = (s["RATE_CH"] < -RATE_STEP).fillna(False)
    s["RATE_RISE"] = (s["RATE_CH"] > RATE_STEP).fillna(False)
    # Intake-pressure (sensor) trend on running days: fluid level over the pump.
    pi = raw["PRESS_INT"].where(eng["OFF"].to_numpy() == 0)
    pi7 = pi.groupby(wells).transform(lambda x: x.rolling(7, min_periods=4).median())
    s["PIP_CH"] = pi7 / pi7.groupby(wells).shift(30) - 1
    s["PIP_UP"] = (s["PIP_CH"] > PIP_STEP).fillna(False)
    s["PIP_DOWN"] = (s["PIP_CH"] < -PIP_STEP).fillna(False)
    return s


def current_patterns(raw):
    """30-day current pattern (current-pattern table rules) per well-day."""
    cards = ac.build_cards(raw)
    X, ends = ac.card_arrays(cards)
    pats = [label_window(x)[0] for x in X]
    p = cards.loc[ends, ["WELL_ID", "DATE"]].assign(PATTERN=pats)
    m = raw[["WELL_ID", "DATE"]].merge(p, on=["WELL_ID", "DATE"], how="left")
    m.index = raw.index
    return m["PATTERN"]


# -------------------------------------------------------------------- diagnosis
def _lvl(r, c):
    return r.get(f"S_{c}", "")


def candidates(r):
    """All rules a day matches, most specific first: list of (diagnosis, evidence, refs)."""
    cur, load = _lvl(r, "CURRENT"), _lvl(r, "LOAD_IDX")
    pip, pd_, tm = _lvl(r, "PRESS_INT"), _lvl(r, "PRESS_DESC"), _lvl(r, "TEMP_MOT")
    vib, volt = _lvl(r, "VIBRATION"), _lvl(r, "OUT_VOLT")
    pat = r.get("PATTERN") if isinstance(r.get("PATTERN"), str) else ""
    low = "LOW" in (cur, load) or pat in ("Gradual decline to underload trip",
                                           "Sharp drop + flat low band")
    high = "HIGH" in (cur, load) or pat == "Gradual rise to overload trip"
    erratic = "ERRATIC" in (cur, load) or pat == "Erratic spikes & drops (hashy band)"
    step_low = pat == "Sharp drop + flat low band"
    out = []

    def add(name, ev, refs):
        out.append((name, "; ".join(e for e in ev if e), ", ".join(REFS[k] for k in refs)))

    # --- current patterns that are diagnostic on their own
    if pat == "Sudden high-amp spike & trip":
        add("Seized pump / motor or downhole electrical short",
            ["current spiked above normal, then tripped",
             "voltage abnormal: electrical short more likely" if volt not in ("", "NORMAL")
             else ""], ["AUC", "KH_RULES", "API"])
    if pat == "Sawtooth / cycling":
        add("Pump-off cycling with automatic restart" + (" (gas-lock cycling)"
                                                          if r["GLR_HIGH"] else ""),
            [">= 3 trips in 30 days", "intake pressure low" if pip == "LOW" else "",
             "GLR high" if r["GLR_HIGH"] else ""], ["PATRI", "ZHAO", "API"])
    # --- physics explains the current change: not a pump fault (expected-power model)
    if (cur in ("HIGH", "LOW") and load == "NORMAL" and (r["FREQ_CHANGE"] or r["SG_CHANGE"])
            and not r["AE_ALARM"]):
        add("Operating change (VSD frequency or fluid density): not a pump fault",
            [f"current {cur.lower()}", "but load index normal: the frequency / fluid-density "
             "change explains it"], ["BH", "TAKACS"])
        return out
    # --- coupled current + pressure / temperature / vibration signatures
    if low and pip == "HIGH" and tm != "HIGH":       # excl.: motor heating -> no-flow, not shaft
        add("Broken shaft / sheared coupling" if step_low or cur == "LOW"
            else "Pump wear or tubing leak",
            ["current below expected", "intake pressure above expected (fluid not lifted)",
             "motor temperature not rising", "abrupt step" if step_low else ""],
            ["BH", "GONG", "TAKACS"])
    if low and tm == "HIGH" and pip != "HIGH":       # excl.: intake rising -> not gas lock
        add("Gas lock (pump vapour-locked, no flow past motor)",
            ["current below expected", "motor temperature above expected (no cooling flow)",
             "discharge pressure low" if pd_ == "LOW" else "",
             "GLR high" if r["GLR_HIGH"] else ""], ["TAKACS", "KH_RULES", "BH"])
    if erratic and (pip in ("ERRATIC", "LOW") or pd_ == "ERRATIC" or r["GLR_HIGH"]):
        add("Free gas interference",
            ["current erratic", "intake / discharge pressure unstable"
             if "ERRATIC" in (pip, pd_) else "", "GLR high" if r["GLR_HIGH"] else ""],
            ["KH_RULES", "ZHAO"])
    if low and pip == "LOW":
        add("Pump-off: inflow below pump capacity"
            + (" or sand restriction" if tm == "HIGH" else ""),
            ["current below expected", "intake pressure below expected (fluid level falling)",
             "motor temperature rising (PFA sand case)" if tm == "HIGH" else ""],
            ["GONG", "BH", "KH_RULES"])
    if low and pd_ == "LOW" and pip not in ("LOW", "HIGH"):
        add("Pump wear or tubing leak",
            ["current below expected", "discharge pressure below expected",
             "intake pressure normal"], ["KH_RULES", "GONG", "TAKACS"])
    if high and pd_ == "HIGH":
        add("Discharge restriction: scale / paraffin / partly closed valve",
            ["current above expected", "discharge pressure above expected"],
            ["KH_RULES", "ZHAO"])
    if (high or pat == "Erratic high spikes") and vib == "HIGH":
        add("Sand / solids or mechanical drag (bearing wear)",
            ["current above expected" if high else "isolated current spikes",
             "vibration above expected"], ["BH", "KH_NET", "KH_RULES"])
    if high and r["BSW_RISE"]:
        add("Heavier / viscous fluid: emulsion as water cut rises",
            ["current above expected", "water cut up > 5 points in 60 days"],
            ["KH_RULES", "ZHAO", "TAKACS"])
    if tm == "HIGH" and cur == "NORMAL" and load == "NORMAL":
        add("Motor cooling problem / overheating",
            ["motor temperature above expected", "with normal current"], ["KH_RULES"])
    if volt in ("ERRATIC", "HIGH", "LOW") and (erratic or pat == "Periodic / rhythmic swings"):
        add("Surface power / supply-voltage fluctuation",
            [f"voltage {volt.lower()}", "current swings"], ["KH_RULES", "PATRI"])
    # --- production trend from well tests (Takács: rate vs fluid level over the pump)
    rate = f"well-test rate down {-100 * r['RATE_CH']:.0f}%" if r["RATE_DROP"] else ""
    if r["RATE_DROP"] and r["PIP_UP"]:
        add("Pump losing lift: wear, tubing leak or shaft failure developing",
            [rate, f"intake pressure up {100 * r['PIP_CH']:.0f}% in 30 days (fluid there "
             "but not lifted)", "current below expected" if low else ""],
            ["TAKACS", "GONG", "BH"])
    elif r["RATE_DROP"] and r["PIP_DOWN"]:
        add("Inflow decline (reservoir / perforations): pump likely not at fault",
            [rate, f"intake pressure down {-100 * r['PIP_CH']:.0f}% in 30 days (fluid level "
             "falling)", "current below expected" if low else ""], ["TAKACS", "GONG"])
    elif r["RATE_DROP"]:
        add("Production falling at steady intake pressure: pump degradation likely",
            [rate, "intake pressure steady", "current below expected" if low
             else "current above expected" if high else ""], ["TAKACS", "BH"])
    # --- current alone (no confirming signal): the current-pattern table diagnosis
    if not out:
        if pat and pat not in NORMAL_PATTERNS:
            from esp_amp_pattern_lstm import DIAGNOSIS
            add(f"{DIAGNOSIS[pat]} (from current pattern only)",
                [f"current pattern: {pat}"], ["KH_RULES", "ZHAO", "API"])
        elif high and r["RATE_RISE"]:
            add("Higher fluid rate (well test): load follows flow, not a pump fault",
                ["current above expected", f"well-test rate up {100 * r['RATE_CH']:.0f}%"],
                ["TAKACS", "BH"])
        elif high:
            add("Overload: drawing more than a healthy pump would (cause unconfirmed)",
                ["current above expected", "no confirming pressure / vibration signal"],
                ["BH", "API"])
        elif low:
            add("Underload: drawing less than a healthy pump would (cause unconfirmed)",
                ["current below expected", "no confirming pressure / temperature signal"],
                ["BH", "API"])
        elif erratic:
            add("Erratic loading (likely gas; unconfirmed)", ["current erratic"],
                ["KH_RULES", "API"])
    return out


def status(r):
    """Abnormal = the autoencoder alarms, or current / load index is outside its band today,
    or the pump is cycling. The 30-day pattern alone does not raise an abnormality (one
    event would otherwise keep a well abnormal for 30 days); it names it."""
    pat = r["PATTERN"] if isinstance(r["PATTERN"], str) else ""
    if r["OFF"] == 1:
        return ("Tripped" if r["DAYS_OFF"] <= TRIP_DAYS and pat and pat not in NORMAL_PATTERNS
                else "Pump off")
    if pd.isna(r["AE_SCORE"]):
        return "No baseline yet"
    cur, load = _lvl(r, "CURRENT"), _lvl(r, "LOAD_IDX")
    if (cur in ("HIGH", "LOW") and load == "NORMAL" and (r["FREQ_CHANGE"] or r["SG_CHANGE"])
            and not r["AE_ALARM"]):
        return "Operating change"      # physics explains the current: not a pump fault
    amp_abn = (cur in ("HIGH", "LOW", "ERRATIC") or load in ("HIGH", "LOW", "ERRATIC")
               or pat == "Sawtooth / cycling")
    if r["AE_ALARM"] or amp_abn:
        return "Abnormal"
    if r["AE_SCORE"] > r["THRESH"]:
        return "Watch"
    return "Normal"


def other_deviations(r):
    """Non-current signals outside their band (shown with every diagnosis)."""
    return ", ".join(f"{SIGNALS[c].lower()} {_lvl(r, c).lower()}" for c in SIGNALS
                     if c not in ("CURRENT", "LOAD_IDX") and _lvl(r, c) in
                     ("HIGH", "LOW", "ERRATIC"))


def diagnose_frame(raw, eng, rec, vals, sym, pattern):
    d = raw[["DATE", "WELL_ID", "FAILURE", "FAIL_EVENT"]].copy()
    d["OFF"] = eng["OFF"].to_numpy()
    d["T_TO_FAIL"], d["EXCLUDED"] = eng["T_TO_FAIL"], eng["EXCLUDED"]
    d["AE_SCORE"], d["THRESH"] = rec["AE_SCORE"], rec["THRESH"]
    d["AE_ALARM"] = ae.persist((d["AE_SCORE"] > d["THRESH"]).astype(float), d["WELL_ID"]) \
        & d["AE_SCORE"].notna()
    d["PATTERN"] = pattern
    off = d["OFF"].astype(int)
    run_id = (off != off.groupby(d["WELL_ID"]).shift()).cumsum()
    d["DAYS_OFF"] = off.groupby(run_id).cumsum()
    d = pd.concat([d, vals, sym], axis=1)
    rows = d.to_dict("records")
    st, dg, ev, rf, alt, oth = [], [], [], [], [], []
    for r in rows:
        s_ = status(r)
        st.append(s_)
        c = candidates(r) if s_ in ("Abnormal", "Watch", "Tripped", "Operating change") else []
        if (s_ == "Abnormal" and c and c[0][0].startswith("Higher fluid rate")
                and not r["AE_ALARM"]):
            s_ = st[-1] = "Operating change"   # the rate rise explains the current
        if s_ == "Tripped" and not c:
            c = [("Trip after abnormal running (pattern: " + str(r["PATTERN"]) + ")",
                  "pump stopped after the current pattern shown", "")]
        if s_ == "Abnormal" and not c:
            dev = other_deviations(r)
            c = [("Readings unlike this well's normal (no fault signature matched)",
                  "LSTM autoencoder alarm" + (f"; {dev}" if dev else
                                               "; combined small deviations across signals"),
                  "")]
        dg.append(c[0][0] if c else ""); ev.append(c[0][1] if c else "")
        rf.append(c[0][2] if c else ""); alt.append(" | ".join(x[0] for x in c[1:3]))
        oth.append(other_deviations(r) if s_ in ("Abnormal", "Watch") else "")
    d["STATUS"], d["DIAGNOSIS"], d["EVIDENCE"] = st, dg, ev
    d["REFERENCES"], d["ALTERNATIVES"], d["OTHER_DEVIATIONS"] = rf, alt, oth
    return d


def run(raw, oof=False, k_level=K_LEVEL):
    """Full pipeline. oof=True uses out-of-fold reconstructions (evaluation).
    k_level: symptom threshold in healthy-residual sigmas (higher = fewer flags)."""
    raw, eng, df, med, iqr = prepare(raw)
    rec = oof_reconstruction(df) if oof else reconstruct(df)
    vals = expected_values(eng, df, rec, med, iqr, k_level)
    sym = symptoms(raw, eng, vals, k_level)
    return diagnose_frame(raw, eng, rec, vals, sym, current_patterns(raw))


# ------------------------------------------------------------------- evaluation
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = run(ae.load(), oof=True)
    pre = (d["T_TO_FAIL"] >= 1) & (d["T_TO_FAIL"] <= ae.PRE_DAYS)
    lab = pre | ~d["EXCLUDED"]
    healthy = ~d["EXCLUDED"] & (d["OFF"] == 0) & d["AE_SCORE"].notna()
    base = pre[lab].mean()

    # How often each symptom fires on healthy running days (calibration check).
    rates = []
    for c in SIGNALS:
        s = d.loc[healthy, f"S_{c}"]
        s = s[s != ""]
        rates.append({"signal": SIGNALS[c], "days_scored": len(s),
                      **{k: round(float((s == k).mean() * 100), 2)
                         for k in ["HIGH", "LOW", "ERRATIC"]}})
    rates = pd.DataFrame(rates)
    print("symptom rate on healthy running days (%):\n", rates.to_string(index=False))

    print("\nstatus share (running days with a baseline):")
    run_days = d[(d["OFF"] == 0) & d["AE_SCORE"].notna()]
    print((run_days["STATUS"].value_counts(normalize=True) * 100).round(1).to_string())

    rows = []
    for name, sub in d[lab & (d["STATUS"] == "Abnormal")].groupby("DIAGNOSIS"):
        fr = pre.loc[sub.index].mean()
        rows.append({"diagnosis": name, "days": len(sub), "wells": sub["WELL_ID"].nunique(),
                     "failure_within_30d_pct": round(100 * fr, 1),
                     "failure_lift": round(fr / base, 2)})
    for nm, mask in [("Normal", d["STATUS"] == "Normal"), ("Watch", d["STATUS"] == "Watch")]:
        sub = d[lab & mask]
        fr = pre.loc[sub.index].mean()
        rows.append({"diagnosis": f"({nm} status)", "days": len(sub),
                     "wells": sub["WELL_ID"].nunique(),
                     "failure_within_30d_pct": round(100 * fr, 1),
                     "failure_lift": round(fr / base, 2)})
    tab = pd.DataFrame(rows).sort_values("failure_lift", ascending=False)
    print(f"\nbase rate (failure within 30 d): {100 * base:.1f}%")
    print(tab.to_string(index=False))

    # Each failure: was the well abnormal in the 30 days before, and with which diagnosis?
    ev = []
    for w, sub in d.groupby("WELL_ID"):
        for p in np.flatnonzero(sub["FAIL_EVENT"].to_numpy()):
            win = sub.iloc[max(0, p - ae.PRE_DAYS):p]
            ab = win[win["STATUS"] == "Abnormal"]
            ev.append({"WELL_ID": w, "DATE": sub["DATE"].iloc[p].date(),
                       "FAILURE": int(sub["FAILURE"].iloc[p]),
                       "abnormal_days_before": len(ab),
                       "first_abnormal_days_before": int(p - sub.index.get_loc(ab.index[0]))
                       if len(ab) else None,
                       "main_diagnosis": ab["DIAGNOSIS"].mode().iloc[0] if len(ab) else ""})
    ev = pd.DataFrame(ev)
    flagged = ev["abnormal_days_before"] > 0
    healthy_abn = d.loc[healthy, "STATUS"].eq("Abnormal")
    starts = healthy_abn & ~healthy_abn.groupby(d.loc[healthy, "WELL_ID"]).shift(fill_value=False)
    summary = {
        "failures": len(ev), "abnormal_within_30d_before": int(flagged.sum()),
        "share_flagged": round(float(flagged.mean()), 3),
        "median_first_flag_days_before": float(ev.loc[flagged,
                                                      "first_abnormal_days_before"].median()),
        "abnormal_day_rate_healthy": round(float(healthy_abn.mean()), 4),
        "abnormal_episodes_per_well_year_healthy": round(
            float(starts.sum() / healthy.sum() * 365), 2),
        "base_rate_failure_30d": round(float(base), 4)}
    print("\nfailures:", summary)
    print("main diagnosis before failures:\n",
          ev.loc[flagged, "main_diagnosis"].value_counts().to_string())

    keep = ["DATE", "WELL_ID", "FAILURE", "T_TO_FAIL", "OFF", "STATUS", "PATTERN",
            "DIAGNOSIS", "EVIDENCE", "ALTERNATIVES", "OTHER_DEVIATIONS", "REFERENCES",
            "AE_SCORE", "THRESH"] + [f"S_{c}" for c in SIGNALS] \
        + [f"{p}_{c}" for c in SIGNALS for p in ("ACT", "EXP", "LO", "HI")]
    d[keep].to_csv(OUT / "daily.csv", index=False)
    ev.to_csv(OUT / "events.csv", index=False)
    tab.to_csv(OUT / "diagnosis_vs_failure.csv", index=False)
    rates.to_csv(OUT / "symptom_rates.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(
        {"thresholds": {"K_LEVEL": K_LEVEL, "K_ERRATIC": K_LEVEL - 0.5, "BAND_K": K_LEVEL},
         "summary": summary, "diagnosis_vs_failure": tab.to_dict("records")},
        indent=2, default=str))
    print(f"outputs in {OUT}")


if __name__ == "__main__":
    main()
