"""Streamlit app: ESP ampere-led diagnosis (LSTM-autoencoder normal + literature rules).

    streamlit run esp_app.py

Needs model/esp_lstm_ae.pt (python src/esp_lstm_ae.py). Validation figures shown in
the app come from python src/esp_diagnosis.py. Input CSV uses the
wells_data_final.csv schema; the FAILURE column is optional.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import esp_diagnosis as dg  # noqa: E402

DEFAULT_DATA = ROOT / "data" / "wells_data_final.csv"
REQUIRED = ["DATE", "WELL_ID", "CURRENT", "FREQUENCY", "PRESS_INT", "PRESS_DESC",
            "TEMP_INT", "TEMP_MOT", "VIBRATION", "OUT_VOLT", "BSW", "API",
            "GLR(SCF/BFPD)"]

BLUE, MUTED, CRITICAL, WARN = "#2a78d6", "#898781", "#d03b3b", "#eb6834"
STATUS_ICON = {"Abnormal": "🔴 Abnormal", "Tripped": "🟥 Tripped", "Watch": "🟡 Watch",
               "Operating change": "🔵 Operating change", "Normal": "🟢 Normal",
               "Pump off": "⚫ Pump off", "No baseline yet": "⚪ No baseline yet"}
SEVERITY = ["Tripped", "Abnormal", "Watch", "Operating change", "Normal", "Pump off",
            "No baseline yet"]
COUPLED_DEFAULT = ["LOAD_IDX", "PRESS_INT", "PRESS_DESC", "TEMP_MOT", "VIBRATION"]
SYMBOL = {"HIGH": "▲ high", "LOW": "▼ low", "ERRATIC": "≈ erratic", "NORMAL": "normal",
          "": "–"}

GUIDE = """
**How a day is read**

1. **Normal** – an LSTM autoencoder trained only on healthy periods reconstructs each
   well's last 30 days of readings. Today's reconstruction is the *expected* value of every
   signal; the shaded band is expected ± K × the healthy error spread (K = sensitivity).
2. **Symptoms** – a signal is *high / low* when its 3-day average is outside the band,
   *erratic* when its day-to-day spread is. The **load index** is current divided by the
   current a healthy pump would draw at today's frequency and fluid density
   (current ∝ frequency^0.9 × fluid gravity, fitted on this data) – the expected-power idea
   of Baker Hughes PFA (SPE-214462-MS).
3. **Pattern** – the 30-day current shape, from the current-pattern table (gradual decline,
   step drop + flat low band, sawtooth cycling, hashy band, spike & trip, …).
4. **Diagnosis** – literature rules combine the current symptom with the other signals:

| Diagnosis | Signature | Sources |
|---|---|---|
| Broken shaft / sheared coupling | current ▼ (step), intake pressure ▲, motor temp not ▲ | SPE-214462 (ESP-1), Gong 2025, Takács |
| Pump wear or tubing leak | current ▼ gradual, intake ▲ *or* discharge ▼ | Khalili 2025 rule 115, Gong 2025 |
| Gas lock | current ▼, motor temp ▲ (no cooling flow), intake not ▲ | Takács, Khalili 2025 |
| Free gas interference | current erratic + pressure unstable or GLR high | Khalili rules 118/429, Zhao 2022 |
| Pump-off (inflow < capacity) | current ▼, intake pressure ▼ (+ motor temp ▲: or sand restriction) | Gong 2025, SPE-214462 (ESP-2) |
| Pump-off cycling | ≥ 3 trips in 30 days | Patri 2014, Zhao 2022 |
| Discharge restriction (scale / paraffin / valve) | current ▲, discharge pressure ▲ | Khalili rules 118/468 |
| Sand / solids or mechanical drag | current ▲ or spikes, vibration ▲ | SPE-214462, HF-ESPNet, Khalili |
| Heavier / viscous fluid (emulsion) | current ▲, water cut rising | Khalili rule 486, Takács |
| Seized pump or electrical short | current spike then trip | AUC thesis 2025, Khalili |
| Motor cooling / overheating | motor temp ▲ with normal current | Khalili rules 61–100 |
| Surface power fluctuation | voltage abnormal + current swings | Khalili rules 201–250, Patri 2014 |
| Operating change (not a fault) | current moved, load index normal, frequency / density changed | SPE-214462 |
| Pump losing lift (wear / tubing leak / shaft) | well-test rate ▼ > 15%, intake pressure ▲ > 10% in 30 d | Takács, Gong 2025, SPE-214462 |
| Production falling, pump degradation likely | well-test rate ▼ > 15%, intake pressure steady | Takács, SPE-214462 |
| Inflow decline (pump likely not at fault) | well-test rate ▼ > 15%, intake pressure ▼ > 10% | Takács, Gong 2025 |
| Higher fluid rate (operating change) | current ▲ only, well-test rate ▲ > 15% | Takács, SPE-214462 |

Exclusions follow Gong et al. (2025): e.g. rising motor temperature rules out a broken
shaft (that is a no-flow / gas-lock sign); rising intake pressure rules out gas lock.
Diagnoses are **likely causes** – the data has no teardown reports to confirm them.
When only current is abnormal, the current-pattern table gives the diagnosis and it is
marked *from current pattern only*.
"""


# ------------------------------------------------------------------------ data
@st.cache_data(show_spinner="Reading wells (LSTM autoencoder + diagnosis rules)…")
def analyse(csv_bytes, k_level):
    raw = pd.read_csv(io.BytesIO(csv_bytes))
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    return dg.run(raw, k_level=k_level)


def load_validation():
    p = dg.OUT / "metrics.json"
    return json.loads(p.read_text())["summary"] if p.exists() else None


def fleet_table(d):
    rows = []
    for w, s in d.groupby("WELL_ID"):
        last = s.iloc[-1]
        recent = s[s["DATE"] > last["DATE"] - pd.Timedelta(days=30)]
        pat = last["PATTERN"] if isinstance(last["PATTERN"], str) else "–"
        rows.append({"Well": w, "Status": STATUS_ICON[last["STATUS"]],
                     "Diagnosis": last["DIAGNOSIS"] or "–",
                     "Current pattern (30 d)": pat,
                     "Abnormal days (30 d)": int(recent["STATUS"].isin(
                         ["Abnormal", "Tripped"]).sum()),
                     "Last date": last["DATE"].date(), "_sev": SEVERITY.index(last["STATUS"])})
    t = pd.DataFrame(rows).sort_values(["_sev", "Abnormal days (30 d)"],
                                       ascending=[True, False])
    return t.drop(columns="_sev").reset_index(drop=True)


# ---------------------------------------------------------------------- charts
def spans(mask, dates):
    a = mask.to_numpy(bool)
    d = dates.to_numpy()
    e = np.flatnonzero(np.diff(np.r_[0, a.astype(int), 0]))
    return [(d[i], d[min(j, len(d) - 1)]) for i, j in zip(e[::2], e[1::2])]


def band_trace(fig, s, c, row):
    unit = dg.UNITS[c]
    lo, hi, exp = s[f"LO_{c}"].clip(lower=0), s[f"HI_{c}"], s[f"EXP_{c}"]
    # Baseline unstable (its window spans a level change): band wider than the value
    # itself says nothing; hide it there (symptoms use scaled residuals, unaffected).
    ok = (hi - lo) <= exp.abs()
    lo, hi, exp = lo.where(ok), hi.where(ok), exp.where(ok)
    # One closed polygon per continuous stretch (fills must not bridge gaps).
    px_, py_ = [], []
    valid = (lo.notna() & hi.notna()).to_numpy()
    edges = np.flatnonzero(np.diff(np.r_[0, valid.astype(int), 0]))
    dates = s["DATE"].to_numpy()
    for i, j in zip(edges[::2], edges[1::2]):
        px_ += list(dates[i:j]) + list(dates[i:j][::-1]) + [None]
        py_ += list(hi.iloc[i:j]) + list(lo.iloc[i:j][::-1]) + [None]
    fig.add_trace(go.Scatter(x=px_, y=py_, mode="lines", line=dict(width=0), fill="toself",
                             fillcolor="rgba(42,120,214,0.15)", hoverinfo="skip",
                             name="Normal band = flag threshold (LSTM)", showlegend=row == 1),
                  row=row, col=1)
    fig.add_trace(go.Scatter(x=s["DATE"], y=exp, mode="lines",
                             line=dict(color=BLUE, width=1, dash="dot"),
                             name="Expected (LSTM)", showlegend=row == 1,
                             hovertemplate="expected %{y:.1f} " + unit + "<extra></extra>"),
                  row=row, col=1)
    fig.add_trace(go.Scatter(x=s["DATE"], y=s[f"ACT_{c}"], mode="lines",
                             line=dict(color="#0b0b0b", width=1.3), name="Actual",
                             showlegend=row == 1, connectgaps=False,
                             hovertemplate=dg.SIGNALS[c] + " %{y:.1f} " + unit
                             + "<extra></extra>"), row=row, col=1)
    flag = s[s[f"S_{c}"].isin(["HIGH", "LOW", "ERRATIC"])]
    if len(flag):
        fig.add_trace(go.Scatter(x=flag["DATE"], y=flag[f"ACT_{c}"], mode="markers",
                                 marker=dict(color=CRITICAL, size=5), name="Symptom",
                                 showlegend=row == 1,
                                 customdata=flag[f"S_{c}"].map(SYMBOL),
                                 hovertemplate="%{customdata}<extra>" + dg.SIGNALS[c]
                                 + "</extra>"), row=row, col=1)
    act = s[f"ACT_{c}"].dropna()
    if len(act):
        a, b = act.quantile(0.005), act.quantile(0.995)
        pad = max(0.25 * (b - a), 0.1 * abs(b), 1e-3)
        fig.update_yaxes(range=[max(a - pad, 0) if a >= 0 else a - pad, b + pad],
                         row=row, col=1)


def well_figure(s, coupled, show_failures):
    sigs = ["CURRENT"] + [c for c in coupled if s[f"ACT_{c}"].notna().any()]
    titles = [f"{dg.SIGNALS[c]} ({dg.UNITS[c]})" if dg.UNITS[c] else dg.SIGNALS[c]
              for c in sigs]
    titles[0] = ("Motor current (A): actual vs LSTM-expected normal band · "
                 "red shading = abnormal / tripped")
    heights = [0.34] + [0.66 / max(len(sigs) - 1, 1)] * (len(sigs) - 1)
    fig = make_subplots(rows=len(sigs), cols=1, shared_xaxes=True, vertical_spacing=0.035,
                        row_heights=heights if len(sigs) > 1 else [1], subplot_titles=titles)
    for i, c in enumerate(sigs, start=1):
        band_trace(fig, s, c, i)
    for x0, x1 in spans(s["STATUS"].isin(["Abnormal", "Tripped"]), s["DATE"]):
        fig.add_vrect(x0=x0, x1=x1, fillcolor=CRITICAL, opacity=0.10, line_width=0,
                      row=1, col=1)
    for x0, x1 in spans(s["OFF"] == 1, s["DATE"]):
        fig.add_vrect(x0=x0, x1=x1, fillcolor=MUTED, opacity=0.12, line_width=0,
                      row=1, col=1)
    if show_failures:
        for d in s.loc[s["FAIL_EVENT"] == 1, "DATE"]:
            fig.add_vline(x=d, line=dict(color=CRITICAL, width=1.5))
            fig.add_annotation(x=d, y=1, yref="y domain", text="Failure", showarrow=False,
                               xanchor="left", yanchor="top", font=dict(size=11))
    fig.update_layout(height=360 + 170 * (len(sigs) - 1), hovermode="x unified",
                      margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=1.04, x=0))
    return fig


def symptom_table(r):
    rows = []
    for c, name in dg.SIGNALS.items():
        act = r[f"ACT_{c}"]
        if pd.isna(act) and pd.isna(r[f"EXP_{c}"]):
            continue
        rows.append({"Signal": name, "Actual": act, "Expected (LSTM)": r[f"EXP_{c}"],
                     "Normal band": (f"{max(r[f'LO_{c}'], 0):.1f} – {r[f'HI_{c}']:.1f}"
                                     if pd.notna(r[f"LO_{c}"]) else "–"),
                     "Unit": dg.UNITS[c], "Symptom": SYMBOL.get(r[f"S_{c}"], "–")})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------- app
def main():
    st.set_page_config(page_title="ESP Ampere Diagnosis", layout="wide")
    st.title("ESP Ampere Diagnosis")
    st.caption("An LSTM autoencoder learns each well's normal readings; when motor current "
               "leaves its normal band, literature rules read it together with pressure, "
               "temperature, vibration and voltage to give a likely diagnosis.")

    with st.sidebar:
        st.header("Data")
        up = st.file_uploader("Upload well CSV (wells_data_final.csv schema)", type="csv")
        if up is None and not DEFAULT_DATA.exists():
            st.info("Upload a CSV to begin.")
            st.stop()
        csv_bytes = up.getvalue() if up else DEFAULT_DATA.read_bytes()
        st.caption(f"Using: {up.name if up else DEFAULT_DATA.name}")
        st.header("Sensitivity")
        k = st.select_slider("Symptom threshold (× healthy error spread)",
                             options=[3.0, 3.5, 4.0, 4.5, 5.0], value=dg.K_LEVEL,
                             help="Lower = more flags and earlier warnings, more false "
                                  "alarms. Validated at 4: 26% of failures flagged ≤30 days "
                                  "before, ~2 abnormal episodes per healthy well-year.")
        show_failures = st.checkbox("Show recorded failures", value=True)
        st.header("Fleet")
        active_only = st.checkbox("Only wells reporting on the latest date", value=True)

    if not (ROOT / "model" / "esp_lstm_ae.pt").exists():
        st.error("Model not found. Run `python src/esp_lstm_ae.py` first.")
        st.stop()
    try:
        d = analyse(csv_bytes, k)
    except (ValueError, RuntimeError) as e:
        st.error(str(e))
        st.stop()

    table = fleet_table(d)
    latest = d["DATE"].max().date()
    if active_only:
        table = table[table["Last date"] == latest].reset_index(drop=True)

    val = load_validation()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Abnormal / tripped now",
              f"{table['Status'].isin([STATUS_ICON['Abnormal'], STATUS_ICON['Tripped']]).sum()}"
              f" / {len(table)}", help=f"Each well's last reported day (latest: {latest}).")
    c2.metric("Normal now", int((table["Status"] == STATUS_ICON["Normal"]).sum()))
    if val:
        c3.metric("Validation: failures flagged ≤30 d", f"{val['share_flagged']:.0%}",
                  help="Out-of-fold (wells unseen by the autoencoder), sensitivity 4. "
                       f"Median {val['median_first_flag_days_before']:.0f} days before.")
        c4.metric("Validation: abnormal episodes / healthy well-year",
                  f"{val['abnormal_episodes_per_well_year_healthy']:.1f}")

    st.subheader("Fleet")
    st.dataframe(table, hide_index=True, width="stretch", height=280)

    st.subheader("Well detail")
    well = st.selectbox("Well", table["Well"])
    s = d[d["WELL_ID"] == well].reset_index(drop=True)
    last = s.iloc[-1]
    k1, k2, k3 = st.columns([1, 3, 2])
    k1.metric("Status", STATUS_ICON[last["STATUS"]])
    k2.metric("Diagnosis (latest day)", last["DIAGNOSIS"] or "–")
    k3.metric("Current pattern (30 d)",
              last["PATTERN"] if isinstance(last["PATTERN"], str) else "–")

    coupled = st.multiselect(
        "Readings shown with current", [c for c in dg.SIGNALS if c != "CURRENT"],
        default=COUPLED_DEFAULT, format_func=lambda c: dg.SIGNALS[c])
    st.plotly_chart(well_figure(s, coupled, show_failures), width="stretch",
                    theme="streamlit")
    st.caption("A symptom needs the 3-day average outside the band, so single points "
               "outside it are not always flagged. Grey shading = pump off. The band is hidden "
               "where the well's baseline is unstable (just after a level change).")

    st.subheader("Selected day")
    dates = s["DATE"].dt.date.tolist()
    abn = s.loc[s["STATUS"].isin(["Abnormal", "Tripped"]), "DATE"].dt.date.tolist()
    day = st.select_slider("Date", options=dates, value=abn[-1] if abn else dates[-1],
                           help="Defaults to the latest abnormal day.")
    r = s.loc[s["DATE"].dt.date == day].iloc[0]
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"**{STATUS_ICON[r['STATUS']]}** · current pattern: "
                    f"{r['PATTERN'] if isinstance(r['PATTERN'], str) else '–'}")
        if r["DIAGNOSIS"]:
            st.markdown(f"### {r['DIAGNOSIS']}")
            if r["EVIDENCE"]:
                st.markdown("**Evidence:** " + r["EVIDENCE"])
            if r["ALTERNATIVES"]:
                st.markdown("**Also consistent with:** " + r["ALTERNATIVES"])
            if r["OTHER_DEVIATIONS"] and r["OTHER_DEVIATIONS"] not in r["EVIDENCE"]:
                st.markdown("**Other readings outside normal:** " + r["OTHER_DEVIATIONS"])
            if r["REFERENCES"]:
                st.caption("Sources: " + r["REFERENCES"])
        else:
            st.markdown("No diagnosis: readings are within this well's normal band."
                        if r["STATUS"] == "Normal" else "No diagnosis for this status.")
    with right:
        st.dataframe(symptom_table(r), hide_index=True, width="stretch",
                     column_config={"Actual": st.column_config.NumberColumn(format="%.2f"),
                                    "Expected (LSTM)": st.column_config.NumberColumn(
                                        format="%.2f")})

    with st.expander("How readings are turned into a diagnosis"):
        st.markdown(GUIDE)
    with st.expander("Data table for this well"):
        st.dataframe(s[["DATE", "STATUS", "PATTERN", "DIAGNOSIS", "EVIDENCE",
                        "OTHER_DEVIATIONS", "ACT_CURRENT", "EXP_CURRENT"]
                       + [f"S_{c}" for c in dg.SIGNALS]], hide_index=True, width="stretch")

    st.caption("Diagnoses are likely causes from published amp-chart and sensor rules, not "
               "confirmed failure causes. Daily data hides intra-day amp-chart detail; most "
               "failures are not preceded by an abnormal reading.")


if __name__ == "__main__":
    main()
