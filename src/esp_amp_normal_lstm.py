"""Normal-behaviour LSTM for ESP motor current (daily data).

The LSTM learns what *normal* current looks like for a well: from the last
30 days of current (relative to the well's own rolling baseline), pump-off days
and the VSD frequency, it predicts today's current as a band (5th, 50th and 95th
percentile, widened to 98% coverage). It is trained only on healthy periods (outside 30 days before /
60 days after a failure), so the band is "what a healthy pump would draw today".

    actual current outside the band on >= 3 of the last 5 running days -> alarm

The band is calibrated on held-out healthy wells (conformal adjustment) so that
about 98% of healthy days fall inside it. Days within a restart (pump ran on
fewer than 5 of the previous 7 days) are not scored. Evaluation is on wells the model never
saw (GroupKFold by well), against the +-20% amp-ratio rule.

The deviation is then described with the current-pattern table (diagnosis aid,
not the model):
  below band, drifting down         -> Gradual decline: pump-off / inflow decline
  below band, step then flat        -> Sharp drop + flat low band: gas lock / broken shaft
  above band, drifting up           -> Gradual rise: heavier fluid, scale / paraffin
  above band, then trip next day    -> Sudden high-amp spike & trip: seized pump / short
  isolated above-band days          -> Erratic high spikes: sand / solids slugging
  out on both sides, erratic        -> Hashy band: free gas interference
  >= 3 trips in 30 days             -> Sawtooth / cycling: pump-off with auto restart

    python src/esp_amp_normal_lstm.py
Outputs: output/amp_normal_lstm/{scores.csv, events.csv, metrics.json,
deviation_vs_failure.csv, well_<id>.png}, model/esp_amp_normal_lstm.pt
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

import esp_ampcard as ac
import esp_lstm_ae as ae

OUT = ae.ROOT / "output" / "amp_normal_lstm"
MODEL_PATH = ae.MODEL_DIR / "esp_amp_normal_lstm.pt"
SEQ = 30
QS = (0.05, 0.5, 0.95)
COVER = 0.98  # target share of healthy running days inside the band
MIN_RUN_7D = 5  # score a day only if the pump ran >= 5 of the previous 7 days


# ------------------------------------------------------------------------ data
def prepare(raw=None):
    """Raw well frame (wells_data_final.csv schema, default: the training data)."""
    if raw is None:
        raw = ae.load()
    else:
        raw = raw.copy()
        raw["DATE"] = pd.to_datetime(raw["DATE"])
        if "FAILURE" not in raw:
            raw["FAILURE"] = 0
        raw["FAIL_EVENT"] = (raw["FAILURE"] > 0).astype(int)
    df = ae.mark_exclusion(ac.build_cards(raw))
    df["Y"] = df["RATIO"]                                   # current / baseline, NaN when off
    df["X_LOAD"] = df["RATIO"].fillna(0.0)                  # 0 = pump off
    df["X_FR"] = df["FRATIO"].fillna(1.0)
    df["HAS_BASE"] = df["BASE_AMPS"].notna()
    return df


def windows(df, wells, healthy_only):
    """Past SEQ days [load, off, freq ratio] + today's freq ratio -> today's ratio."""
    Xs, ys, ends = [], [], []
    for w in wells:
        sub = df[df["WELL_ID"] == w]
        if len(sub) <= SEQ:
            continue
        x = sub[["X_LOAD", "OFF", "X_FR"]].to_numpy(np.float32)
        y = sub["Y"].to_numpy(np.float32)
        ok = sub["HAS_BASE"].to_numpy()
        excl = sub["EXCLUDED"].to_numpy()
        for t in range(SEQ, len(sub)):
            if not ok[t - SEQ] or not np.isfinite(y[t]):    # only running days are scored
                continue
            if (x[t - 7:t, 1] == 0).sum() < MIN_RUN_7D:     # restart transient: skip
                continue
            if healthy_only and excl[t - SEQ:t + 1].any():
                continue
            past = x[t - SEQ:t]
            today = np.repeat(x[t:t + 1, 2:3], SEQ, 0)      # today's set-point, known
            Xs.append(np.hstack([past, today])); ys.append(y[t]); ends.append(sub.index[t])
    return np.stack(Xs), np.array(ys, np.float32), np.array(ends)


# ----------------------------------------------------------------------- model
class NormalLSTM(nn.Module):
    def __init__(self, n_feat=4, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, len(QS))

    def forward(self, x):
        h, _ = self.lstm(x)
        q = self.head(h[:, -1])
        # monotone quantiles: median, then positive offsets down / up
        mid = q[:, 1:2]
        lo = mid - nn.functional.softplus(q[:, 0:1])
        hi = mid + nn.functional.softplus(q[:, 2:3])
        return torch.cat([lo, mid, hi], 1)


def pinball(pred, y):
    qs = torch.tensor(QS, device=pred.device)
    e = y[:, None] - pred
    return torch.maximum(qs * e, (qs - 1) * e).mean()


def train(Xtr, ytr, Xva, yva, epochs, device, seed):
    torch.manual_seed(seed)
    model = NormalLSTM(Xtr.shape[2]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
        batch_size=512, shuffle=True)
    xv, yv = torch.from_numpy(Xva).to(device), torch.from_numpy(yva).to(device)
    best, state, wait = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            loss = pinball(model(xb), yb)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = pinball(model(xv), yv).item()
        if vl < best - 1e-5:
            best, wait = vl, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 6:
                break
    model.load_state_dict(state)
    return model


@torch.no_grad()
def predict(model, X, device):
    model.eval()
    return np.concatenate([model(torch.from_numpy(X[i:i + 8192]).to(device)).cpu().numpy()
                           for i in range(0, len(X), 8192)])


def calibrate(q, y):
    """Widen/narrow the band so COVER of held-out healthy days fall inside (conformal)."""
    s = np.maximum(q[:, 0] - y, y - q[:, 2])   # >0 = outside
    return float(np.quantile(s, COVER))


def band(q, adj):
    return q[:, 0] - adj, q[:, 1], q[:, 2] + adj


# ------------------------------------------------------- describe the deviation
def describe(df):
    """Name each alarm's deviation with the current-pattern table (per well, causal)."""
    out = pd.Series("", index=df.index, dtype=object)
    for _, sub in df.groupby("WELL_ID"):
        z, off = sub["Z"].to_numpy(), sub["OFF"].to_numpy()
        y = sub["Y"].to_numpy()
        alarm = sub["ALARM"].to_numpy(bool)
        for i in np.flatnonzero(alarm):
            lo = max(0, i - 13)
            zz, yy = z[lo:i + 1], y[lo:i + 1]
            run = np.isfinite(zz)
            trips30 = int(((off[max(0, i - 29):i + 1][1:] == 1)
                           & (off[max(0, i - 29):i + 1][:-1] == 0)).sum())
            if trips30 >= 3:
                out[sub.index[i]] = "Sawtooth / cycling"; continue
            if run.sum() < 3:
                out[sub.index[i]] = "Other deviation"; continue
            zr, yr = zz[run], yy[run]
            nxt_off = i + 1 < len(off) and off[i + 1] == 1
            above, below = (zr > 1).mean(), (zr < -1).mean()
            steps = np.abs(np.diff(yr))
            big_step = steps.max() if len(steps) else 0
            drift = yr[-1] - yr[0]
            if zr[-1] > 1 and nxt_off:
                out[sub.index[i]] = "Sudden high-amp spike & trip"
            elif above > 0.2 and below > 0.2:
                out[sub.index[i]] = "Erratic spikes & drops (hashy band)"
            elif below >= 0.5:
                gradual = big_step < 0.5 * abs(drift)
                out[sub.index[i]] = ("Gradual decline to underload" if gradual and drift < 0
                               else "Sharp drop + flat low band")
            elif above >= 0.5:
                gradual = big_step < 0.5 * abs(drift)
                out[sub.index[i]] = ("Gradual rise to overload" if gradual and drift > 0
                               else "Step up above normal")
            elif above > 0:
                out[sub.index[i]] = "Erratic high spikes"
            else:
                out[sub.index[i]] = "Other deviation"
    return out


# --------------------------------------------------------- scoring / features
def score_band(df):
    """From Q_LO/Q_MID/Q_HI (ratio units) add Z, OUT, SCORE, ALARM, amps band, DEVIATION."""
    half = ((df["Q_HI"] - df["Q_LO"]) / 2).clip(lower=0.02)
    df["Z"] = (df["Y"] - df["Q_MID"]) / half       # signed, in half-band widths
    df["OUT"] = (df["Z"].abs() > 1).astype(float)
    # score: 5-day mean of how far outside the band (0 inside), for ranking / AUC
    df["SCORE"] = (df["Z"].abs() - 1).clip(lower=0).fillna(0).groupby(df["WELL_ID"]).transform(
        lambda s: s.rolling(5, min_periods=1).mean())
    df.loc[df["Q_MID"].isna(), "SCORE"] = np.nan
    scored = df["Q_MID"].notna()
    df["ALARM"] = ae.persist(df["OUT"].where(scored, 0.0), df["WELL_ID"]) & scored
    for q, c in [("Q_LO", "LO_A"), ("Q_MID", "MID_A"), ("Q_HI", "HI_A")]:
        df[c] = df[q] * df["BASE_AMPS"]
    df["DEVIATION"] = describe(df)
    return df


def score(raw, ckpt_path=MODEL_PATH, device=None):
    """Score a raw well frame with the saved normal-band model (inference)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = NormalLSTM().to(device)
    model.load_state_dict(ck["state_dict"])
    df = prepare(raw)
    for c in ["Q_LO", "Q_MID", "Q_HI"]:
        df[c] = np.nan
    X, _, ends = windows(df, df["WELL_ID"].unique(), False)
    if len(ends):
        df.loc[ends, ["Q_LO", "Q_MID", "Q_HI"]] = np.column_stack(
            band(predict(model, X, device), ck["band_adjust"]))
    return score_band(df)


DEV_SLUGS = {"Step up above normal": "step_up", "Erratic spikes & drops (hashy band)": "hashy",
             "Erratic high spikes": "high_spikes", "Gradual decline to underload": "decline",
             "Sharp drop + flat low band": "drop_flat", "Gradual rise to overload": "rise",
             "Sudden high-amp spike & trip": "spike_trip"}


def band_features(b):
    """Causal daily features from a scored band frame (WELL_ID, DATE + band_* columns).

    Days the band does not score (pump off, restart, no baseline) have NaN Z and
    count as 'inside' for the rolling counts.
    """
    f = b[["WELL_ID", "DATE"]].copy()
    g = lambda s: s.groupby(b["WELL_ID"])
    z = b["Z"].clip(-10, 10)
    f["band_z"] = z
    f["band_z_mean7"] = g(z).transform(lambda s: s.rolling(7, min_periods=3).mean())
    f["band_absz_mean7"] = g(z.abs()).transform(lambda s: s.rolling(7, min_periods=3).mean())
    f["band_score"] = b["SCORE"]
    out = (b["Z"].abs() > 1).astype(float)          # NaN Z -> False
    f["band_out_days7"] = g(out).transform(lambda s: s.rolling(7, min_periods=1).sum())
    f["band_out_days30"] = g(out).transform(lambda s: s.rolling(30, min_periods=1).sum())
    al = b["ALARM"].astype("boolean").fillna(False).astype(float)
    f["band_alarm_days30"] = g(al).transform(lambda s: s.rolling(30, min_periods=1).sum())
    for name, sl in DEV_SLUGS.items():
        d = ((b["DEVIATION"] == name) & (al > 0)).astype(float)
        f[f"band_dev_{sl}_days30"] = g(d).transform(lambda s: s.rolling(30, min_periods=1).sum())
    return f


# ------------------------------------------------------------------------ plot
def well_png(df, well, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = df[df["WELL_ID"] == well]
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.fill_between(s["DATE"], s["LO_A"], s["HI_A"], color="#2a78d6", alpha=0.2, lw=0,
                    label="LSTM normal band (98%)")
    ax.plot(s["DATE"], s["MID_A"], color="#2a78d6", lw=1, label="LSTM expected")
    ax.plot(s["DATE"], s["CURRENT"], color="#0b0b0b", lw=0.8, label="actual current")
    a = s[s["ALARM"]]
    ax.scatter(a["DATE"], a["CURRENT"], color="#d6452a", s=10, zorder=3, label="alarm")
    for d in s.loc[s["FAIL_EVENT"] == 1, "DATE"]:
        ax.axvline(d, color="#d6452a", ls="--", lw=1)
    ax.set_ylabel("motor current (A)"); ax.set_title(f"{well}: normal band vs actual "
                                                     "(red dashed = failure)")
    ax.legend(loc="upper right", fontsize=8); fig.tight_layout()
    fig.savefig(path, dpi=120); plt.close(fig)


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    df = prepare()
    wells = np.asarray(df["WELL_ID"].unique(), dtype=object)
    for c in ["Q_LO", "Q_MID", "Q_HI"]:
        df[c] = np.nan
    for k, (tr_i, te_i) in enumerate(GroupKFold(args.folds).split(wells, groups=wells)):
        tr_w = wells[tr_i].copy(); rng.shuffle(tr_w)
        n_val = max(1, int(0.15 * len(tr_w)))
        va_w, tr_w = tr_w[:n_val], tr_w[n_val:]
        Xtr, ytr, _ = windows(df, tr_w, True)
        Xva, yva, _ = windows(df, va_w, True)
        model = train(Xtr, ytr, Xva, yva, args.epochs, device, args.seed + k)
        adj = calibrate(predict(model, Xva, device), yva)
        Xte, _, te_end = windows(df, wells[te_i], False)
        df.loc[te_end, ["Q_LO", "Q_MID", "Q_HI"]] = np.column_stack(
            band(predict(model, Xte, device), adj))
        print(f"fold {k + 1}: train {len(Xtr)} healthy days, band adjustment {adj:+.3f}")

    score_band(df)
    by = df["WELL_ID"]

    healthy_run = ~df["EXCLUDED"] & df["Q_MID"].notna()
    coverage = float((df.loc[healthy_run, "OUT"] == 0).mean())
    mae_amps = float((df["MID_A"] - df["CURRENT"]).where(df["Y"].notna()).abs()[healthy_run].mean())

    # Rule baseline on the same running days.
    df["RULE_SCORE"] = (df["RATIO"] - 1).abs()
    df["RULE_ALARM"] = ae.persist((df["RULE_SCORE"] > 0.2).astype(float), by)
    metrics, evs = {}, []
    for name, a, s in [("normal_lstm_band", "ALARM", "SCORE"),
                       ("rule_amp_ratio_20pct", "RULE_ALARM", "RULE_SCORE")]:
        ev, m = ae.evaluate(df, a, s)
        metrics[name] = m; evs.append(ev.assign(method=name))
        print(f"{name:22s} {m}")
    print(f"healthy running days inside band: {coverage:.1%} (target {COVER:.0%}); "
          f"median-forecast MAE {mae_amps:.2f} A")

    # Which deviation types come before failures?
    pre = (df["T_TO_FAIL"] >= 1) & (df["T_TO_FAIL"] <= ae.PRE_DAYS)
    lab = pre | ~df["EXCLUDED"]
    base = pre[lab].mean()
    rows = []
    for name, sub in df[df["ALARM"] & lab].groupby("DEVIATION"):
        fr = pre.loc[sub.index].mean()
        rows.append({"deviation": name, "alarm_days": len(sub),
                     "failure_within_30d_pct": round(100 * fr, 1),
                     "failure_lift": round(fr / base, 2)})
    dev = pd.DataFrame(rows).sort_values("failure_lift", ascending=False)
    print(f"\nbase rate {100 * base:.1f}%; alarm days by deviation type:\n", dev.to_string(index=False))

    keep = ["DATE", "WELL_ID", "CURRENT", "FREQUENCY", "OFF", "FAILURE", "T_TO_FAIL",
            "EXCLUDED", "BASE_AMPS", "LO_A", "MID_A", "HI_A", "Z", "SCORE", "ALARM",
            "DEVIATION", "RULE_ALARM"]
    df[keep].to_csv(OUT / "scores.csv", index=False)
    pd.concat(evs).to_csv(OUT / "events.csv", index=False)
    dev.to_csv(OUT / "deviation_vs_failure.csv", index=False)
    ev = evs[0]
    for w in ev.loc[ev["detected"], "WELL_ID"].value_counts().index[:2]:
        well_png(df, w, OUT / f"well_{w}.png")

    # Final model: all wells, 15% held out for early stopping and band calibration.
    allw = wells.copy(); rng.shuffle(allw)
    n_val = max(1, int(0.15 * len(allw)))
    Xtr, ytr, _ = windows(df, allw[n_val:], True)
    Xva, yva, _ = windows(df, allw[:n_val], True)
    model = train(Xtr, ytr, Xva, yva, args.epochs, device, args.seed)
    adj = calibrate(predict(model, Xva, device), yva)
    torch.save({"state_dict": model.state_dict(), "seq": SEQ, "quantiles": QS,
                "band_adjust": adj, "coverage_target": COVER,
                "inputs": ["load_ratio(0=off)", "off", "freq_ratio", "freq_ratio_today"],
                "base_lag": ae.BASE_LAG, "base_ref": ae.BASE_REF,
                "current_floor": ae.CURRENT_FLOOR}, MODEL_PATH)
    (OUT / "metrics.json").write_text(json.dumps({
        "config": vars(args), "healthy_coverage": coverage, "median_mae_amps": mae_amps,
        "results": metrics, "deviation_vs_failure": dev.to_dict("records"),
        "final_band_adjust": adj}, indent=2, default=str))
    print(f"saved {MODEL_PATH}; outputs in {OUT}")


if __name__ == "__main__":
    main()
