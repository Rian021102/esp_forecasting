"""LSTM classifier for ESP ampere (motor current) patterns, daily data.

Patterns follow the "current pattern -> time-series behaviour -> likely fault"
table (Khalili et al. 2025 SPC rules; Zhao et al. 2022; Patri et al. 2014;
AUC thesis 2025; SPE-214462-MS). Each 30-day window of one well's current is
labelled by rules that encode the table's "linear time-series behaviour" column,
then a bidirectional LSTM learns to recognise the patterns from the raw
sequence. It is evaluated on wells it never saw (GroupKFold by well).

Daily-resolution translation (what one value per day can show):
  Normal operation          load/Hz within +-10% of baseline, low residual sigma, ~zero slope
  Gradual decline           negative linear slope (dI/dt < 0) over >= 10 running days,
    to underload trip       ending below baseline or in a trip; no single day > 50% of the fall
  Sawtooth / cycling        >= 3 trips (run -> 20 A floor) inside the window
  Erratic hashy band        >= 25% of days move > 3% and residual sigma >= 0.05,
                            around a mean at or below baseline
  Sharp drop + flat low     step to 40-80% of baseline within 2 days, then a flat plateau
  Gradual rise to overload  positive linear slope over >= 10 running days, ending above
                            baseline; no single day > 50% of the rise (steps are not drift)
  Sudden high-amp spike     day >= 1.25x baseline immediately followed by a trip
    & trip                  (locked-rotor inrush itself is sub-second: not visible daily)
  Erratic high spikes       1-4 isolated positive outliers above the rolling median, no trip
  Periodic swings           repeating slow oscillation (autocorrelation peak at lag 4-12 d,
                            >= 4 crossings of the trend line, no dominant step)
  Phase current imbalance   NOT observable: the data has one current channel, not I_A/I_B/I_C
  (+ Shutdown: off > 80% of the window; Other: matches no rule)

Shapes are read on the latest continuous run (the run that ended in the trip, or
the run since the last restart). Load is current divided by the frequency ratio, so a VSD set-point change is not
mistaken for under/overload (same convention as esp_ampcard.py).

    python src/esp_amp_pattern_lstm.py               # label, 5-fold CV, final model
    python src/esp_amp_pattern_lstm.py --labels_only # print class counts only

Outputs: output/amp_pattern_lstm/{windows.csv, metrics.json, confusion.csv,
class_vs_failure.csv, examples.png, confusion.png}, model/esp_amp_pattern_lstm.pt
"""
import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

import esp_ampcard as ac
import esp_lstm_ae as ae

OUT = ae.ROOT / "output" / "amp_pattern_lstm"
MODEL_PATH = ae.MODEL_DIR / "esp_amp_pattern_lstm.pt"
W = ac.W  # 30 days

CLASSES = [
    "Normal operation",
    "Gradual decline to underload trip",
    "Sawtooth / cycling",
    "Erratic spikes & drops (hashy band)",
    "Sharp drop + flat low band",
    "Gradual rise to overload trip",
    "Sudden high-amp spike & trip",
    "Erratic high spikes",
    "Periodic / rhythmic swings",
    "Shutdown (off)",
    "Other",
]
DIAGNOSIS = {
    "Normal operation": "Healthy pump at design rate",
    "Gradual decline to underload trip": "Pump-off: inflow below pump capacity",
    "Sawtooth / cycling": "Pump-off with automatic restart",
    "Erratic spikes & drops (hashy band)": "Free gas interference",
    "Sharp drop + flat low band": "Gas lock or broken shaft / sheared coupling",
    "Gradual rise to overload trip": "Heavier fluid (water cut, emulsion) or scale / paraffin",
    "Sudden high-amp spike & trip": "Seized pump / motor or downhole electrical short",
    "Erratic high spikes": "Sand / solids slugging or intermittent rubbing",
    "Periodic / rhythmic swings": "Surface power fluctuation or tubing / flowline slugging",
    "Shutdown (off)": "Pump off for most of the window",
    "Other": "No table pattern matched",
}
NOT_OBSERVABLE = {"Phase current imbalance": "data has one current channel, not I_A/I_B/I_C"}

TH = dict(off_share=0.8, cycle_trips=3, min_run=10,
          normal_band=0.10, normal_resid=0.04,
          trend=0.10, trend_r2=0.5, step_share=0.5,
          step_lo=0.40, step_hi=0.80, step_days=2, plateau_days=4, plateau_sd=0.05,
          spike_trip=1.25, spike_rel=1.15,
          hash_move=0.03, hash_share=0.25, hash_sd=0.05, hash_level=1.0,
          hi_spike=0.15, hi_spike_mad=4.0, hi_spike_max=4,
          period_acf=0.3, period_amp=0.03, period_cross=4)


# ------------------------------------------------------------------- labelling
def _linfit(t, v):
    c = np.polyfit(t, v, 1)
    fit = np.polyval(c, t)
    ss = ((v - v.mean()) ** 2).sum()
    r2 = 1 - ((v - fit) ** 2).sum() / ss if ss > 1e-9 else 0.0
    return c[0], r2, v - fit


def _acf_peak(v, lo=4, hi=12):
    v = v - v.mean()
    den = (v ** 2).sum()
    if den < 1e-9 or len(v) < 2 * hi:
        return 0.0, 0
    ac_ = [float((v[:-k] * v[k:]).sum() / den) for k in range(lo, hi + 1)]
    k = int(np.argmax(ac_))
    return ac_[k], lo + k


def _step_drop(v):
    """Abrupt drop to 40-80% of the earlier level, then a flat plateau."""
    n = len(v)
    for d in range(3, n - TH["plateau_days"] + 1):
        before = np.median(v[max(0, d - 7):d])
        after = v[d:]
        lvl = np.median(after)
        if before < 0.9 or not (TH["step_lo"] <= lvl <= TH["step_hi"]):
            continue
        # the fall happens within step_days, and what follows is flat
        if v[min(d + TH["step_days"] - 1, n - 1)] > TH["step_hi"]:
            continue
        if len(after) >= TH["plateau_days"] and np.std(after) < TH["plateau_sd"]:
            return True
    return False


def label_window(x):
    """x: (4, W) = [ratio, off, fratio, ratio_hz] -> (class, metrics dict)."""
    r, off, _, rhz = x
    on = off == 0
    load = np.where(np.isfinite(rhz), rhz, r)
    trips_at = np.flatnonzero((off[1:] == 1) & (off[:-1] == 0)) + 1   # first off day
    m = {"off_share": float(off.mean()), "trips": len(trips_at)}
    if m["off_share"] > TH["off_share"]:
        return "Shutdown (off)", m
    if len(trips_at) >= TH["cycle_trips"]:
        return "Sawtooth / cycling", m

    trip = len(trips_at) > 0 and off[-1] == 1         # ends in a trip still in progress
    if trip:
        # analyse the run segment that ended in the last trip
        t_end = trips_at[-1]
        t0 = t_end - 1
        while t0 > 0 and on[t0 - 1]:
            t0 -= 1
        seg = np.arange(t0, t_end)
    else:
        # latest continuous run (since the last restart): do not mix pre/post-restart levels
        t0 = W - 1
        while t0 > 0 and on[t0 - 1]:
            t0 -= 1
        seg = np.arange(t0, W)
    seg = seg[np.isfinite(load[seg])]
    m["run_days"] = len(seg)
    if len(seg) < TH["min_run"]:
        return "Other", m
    v = load[seg]
    t = seg.astype(float)
    slope, r2, resid = _linfit(t, v)
    span = slope * (t[-1] - t[0])
    jitter = float(np.median(np.abs(np.diff(v))))
    moves = float(np.mean(np.abs(np.diff(v)) > TH["hash_move"]))   # share of days that move
    sd = float(np.std(resid))
    acf, lag = _acf_peak(resid)
    med = np.median(v)
    max_step = float(np.abs(np.diff(v)).max())
    sm = np.convolve(resid, np.ones(3) / 3, mode="valid")
    cross = int((np.sign(sm[1:]) != np.sign(sm[:-1])).sum())
    # a change is gradual only if no single day carries most of it
    gradual = max_step < TH["step_share"] * abs(span)
    m.update(max_step=max_step, cross=cross, moves=moves, level=float(med), end=float(np.median(v[-5:])), change=float(span), r2=float(r2),
             jitter=jitter, resid_sd=sd, acf=acf, lag=lag)

    if trip and v[-2:].max() >= TH["spike_trip"] and \
            v[-2:].max() >= TH["spike_rel"] * np.median(v[:-2]):
        return "Sudden high-amp spike & trip", m
    if _step_drop(v):
        return "Sharp drop + flat low band", m
    if moves >= TH["hash_share"] and sd >= TH["hash_sd"] and med <= TH["hash_level"]:
        return "Erratic spikes & drops (hashy band)", m
    # isolated positive outliers vs a 7-day rolling median
    roll = pd.Series(v).rolling(7, center=True, min_periods=3).median().to_numpy()
    mad = np.median(np.abs(v - roll)) + 1e-3
    hi = (v - roll) > np.maximum(TH["hi_spike"], TH["hi_spike_mad"] * mad)
    if 1 <= hi.sum() <= TH["hi_spike_max"] and not (trip and hi[-2:].any()):
        return "Erratic high spikes", m
    if acf >= TH["period_acf"] and sd >= TH["period_amp"] and cross >= TH["period_cross"] \
            and max_step < TH["step_share"] * (v.max() - v.min()):
        return "Periodic / rhythmic swings", m
    if span <= -TH["trend"] and r2 >= TH["trend_r2"] and gradual and (trip or m["end"] < 0.95):
        return "Gradual decline to underload trip", m
    if span >= TH["trend"] and r2 >= TH["trend_r2"] and gradual and m["end"] > 1.05:
        return "Gradual rise to overload trip", m
    if abs(med - 1) < TH["normal_band"] and sd < TH["normal_resid"] and abs(span) < TH["trend"]:
        return "Normal operation", m
    return "Other", m


def make_windows():
    df = ae.mark_exclusion(ac.build_cards(ae.load()))
    X, ends = ac.card_arrays(df)
    labs, mets = zip(*(label_window(x) for x in X))
    win = df.loc[ends, ["DATE", "WELL_ID", "FAILURE", "T_TO_FAIL", "EXCLUDED"]].copy()
    win["LABEL"] = labs
    win = pd.concat([win, pd.DataFrame(list(mets), index=win.index)], axis=1)
    return df, X, ends, win


def lstm_input(X):
    """(n, 4, W) cards -> (n, W, 5): load, raw ratio, off flag, freq ratio, d(load)."""
    r, off, fr, rhz = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    load = np.where(np.isfinite(rhz), rhz, r)
    load = np.where(off == 1, 0.0, np.nan_to_num(load, nan=1.0))
    r = np.where(off == 1, 0.0, np.nan_to_num(r, nan=1.0))
    fr = np.nan_to_num(fr, nan=1.0)
    d = np.diff(load, axis=1, prepend=load[:, :1])
    return np.stack([load, r, off, fr, d], -1).astype(np.float32)


# ----------------------------------------------------------------------- model
class AmpLSTM(nn.Module):
    def __init__(self, n_feat, n_cls, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.2)
        self.att = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Linear(4 * hidden, hidden), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(hidden, n_cls))

    def forward(self, x):
        h, _ = self.lstm(x)                               # (b, W, 2h)
        a = torch.softmax(self.att(h), 1)                 # attention over days
        ctx = (a * h).sum(1)
        return self.head(torch.cat([ctx, h[:, -1]], 1))   # + state at "today"


def train(Xtr, ytr, Xva, yva, epochs, device, seed):
    torch.manual_seed(seed)
    model = AmpLSTM(Xtr.shape[2], len(CLASSES)).to(device)
    cnt = np.bincount(ytr, minlength=len(CLASSES)).astype(float)
    w = np.where(cnt > 0, (cnt.sum() / np.maximum(cnt, 1)) ** 0.5, 0.0)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(w / w[w > 0].mean(), dtype=torch.float32,
                                                    device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
        batch_size=512, shuffle=True)
    best, best_state, wait = -1, None, 0
    for ep in range(epochs):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            loss = lossf(model(xb), yb)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        f1 = f1_score(yva, predict(model, Xva, device).argmax(1), average="macro")
        if f1 > best + 1e-4:
            best, wait = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 8:
                break
    model.load_state_dict(best_state)
    return model, best, ep + 1


@torch.no_grad()
def predict(model, X, device):
    model.eval()
    out = [torch.softmax(model(torch.from_numpy(X[i:i + 8192]).to(device)), 1).cpu().numpy()
           for i in range(0, len(X), 8192)]
    return np.concatenate(out)


# ------------------------------------------------------------------- reporting
def failure_table(win, col):
    pre = (win["T_TO_FAIL"] >= 1) & (win["T_TO_FAIL"] <= ae.PRE_DAYS)
    lab = pre | ~win["EXCLUDED"]
    base = pre[lab].mean()
    rows = []
    for name, sub in win.groupby(col):
        sl = lab.loc[sub.index]
        fr = pre.loc[sub.index][sl].mean() if sl.any() else np.nan
        rows.append({"pattern": name, "diagnosis": DIAGNOSIS[name],
                     "share_pct": round(100 * len(sub) / len(win), 2), "windows": len(sub),
                     "failure_within_30d_pct": round(100 * fr, 1),
                     "failure_lift": round(fr / base, 2)})
    return pd.DataFrame(rows).sort_values("failure_lift", ascending=False), base


def examples_png(Xin, win, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 4, figsize=(15, 8.5), sharex=True, sharey=True)
    days = np.arange(-W + 1, 1)
    rng = np.random.default_rng(0)
    for ax, c in zip(axes.flat, CLASSES):
        idx = np.flatnonzero((win["LABEL"] == c).to_numpy() & (win["PRED"] == c).to_numpy())
        for i in rng.choice(idx, min(4, len(idx)), replace=False) if len(idx) else []:
            ax.plot(days, Xin[i, :, 0], lw=1.2, alpha=0.8)
        ax.axhline(1, color="#898781", lw=1, ls="--")
        ax.set_title(f"{c}\n{len(idx)} windows labelled & predicted", fontsize=9)
        ax.set_ylim(-0.05, 2.0)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0, 0.5, "Phase current imbalance:\nnot observable\n"
                       "(one current channel)", fontsize=10, va="center")
    fig.supxlabel("day of window (0 = today)")
    fig.supylabel("load = current / baseline per Hz (0 = pump off)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def confusion_png(cm, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    short = [c.split(" (")[0][:26] for c in CLASSES]
    ax.set_xticks(range(len(CLASSES)), short, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(CLASSES)), short, fontsize=8)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if cm[i, j]:
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.6 else "#0b0b0b")
    ax.set_xlabel("LSTM prediction (held-out wells)"); ax.set_ylabel("rule label")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--labels_only", action="store_true")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)

    df, X, ends, win = make_windows()
    print(f"{len(win)} windows of {W} days, {win['WELL_ID'].nunique()} wells")
    print(win["LABEL"].value_counts().reindex(CLASSES, fill_value=0).to_string())
    if args.labels_only:
        return

    Xin = lstm_input(X)
    y = win["LABEL"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    wells = win["WELL_ID"].to_numpy()
    rng = np.random.default_rng(args.seed)
    proba = np.zeros((len(win), len(CLASSES)), np.float32)
    fold_f1 = []
    for k, (tr, te) in enumerate(GroupKFold(args.folds).split(Xin, y, wells)):
        tr_w = np.unique(wells[tr]); rng.shuffle(tr_w)
        va_w = tr_w[:max(1, int(0.15 * len(tr_w)))]
        va = tr[np.isin(wells[tr], va_w)]; tr = tr[~np.isin(wells[tr], va_w)]
        model, vf1, ep = train(Xin[tr], y[tr], Xin[va], y[va], args.epochs, device,
                               args.seed + k)
        proba[te] = predict(model, Xin[te], device)
        f1 = f1_score(y[te], proba[te].argmax(1), average="macro")
        fold_f1.append(f1)
        print(f"fold {k + 1}: {len(np.unique(wells[te]))} test wells, {ep} epochs, "
              f"val macro-F1 {vf1:.3f}, test macro-F1 {f1:.3f}")

    pred = proba.argmax(1)
    win["PRED"] = np.array(CLASSES)[pred]
    win["PRED_PROB"] = proba.max(1)
    for i, c in enumerate(CLASSES):
        win[f"P_{c}"] = proba[:, i]
    present = sorted(set(y))
    rep = classification_report(y, pred, labels=present, target_names=[CLASSES[i] for i in present],
                                output_dict=True, zero_division=0)
    print(classification_report(y, pred, labels=present,
                                target_names=[CLASSES[i] for i in present], zero_division=0))
    cm = confusion_matrix(y, pred, labels=range(len(CLASSES)))
    pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(OUT / "confusion.csv")

    lab_tab, base = failure_table(win, "LABEL")
    pred_tab, _ = failure_table(win, "PRED")
    print(f"base rate failure within 30 d: {100 * base:.1f}%")
    print("\npredicted pattern (held-out LSTM) vs failure:\n", pred_tab.to_string(index=False))

    keep = ["DATE", "WELL_ID", "FAILURE", "T_TO_FAIL", "LABEL", "PRED", "PRED_PROB"] + \
        [f"P_{c}" for c in CLASSES]
    win[keep].to_csv(OUT / "windows.csv", index=False)
    pred_tab.to_csv(OUT / "class_vs_failure.csv", index=False)
    lab_tab.to_csv(OUT / "class_vs_failure_rules.csv", index=False)
    examples_png(Xin, win, OUT / "examples.png")
    confusion_png(cm, OUT / "confusion.png")

    # Final model on all wells (15% of wells held out for early stopping).
    allw = np.unique(wells); rng.shuffle(allw)
    va = np.isin(wells, allw[:max(1, int(0.15 * len(allw)))])
    model, vf1, _ = train(Xin[~va], y[~va], Xin[va], y[va], args.epochs, device, args.seed)
    torch.save({"state_dict": model.state_dict(), "classes": CLASSES, "diagnosis": DIAGNOSIS,
                "window": W, "thresholds": TH, "n_feat": Xin.shape[2]}, MODEL_PATH)
    (OUT / "metrics.json").write_text(json.dumps({
        "config": vars(args), "windows": len(win), "wells": int(win["WELL_ID"].nunique()),
        "label_counts": win["LABEL"].value_counts().to_dict(),
        "cv_macro_f1_per_fold": [round(f, 3) for f in fold_f1],
        "cv_macro_f1": round(float(f1_score(y, pred, average="macro")), 3),
        "cv_accuracy": round(float((y == pred).mean()), 3),
        "per_class": {k: {m: round(v, 3) for m, v in d.items()} for k, d in rep.items()
                      if isinstance(d, dict)},
        "final_model_val_macro_f1": round(vf1, 3),
        "not_observable": NOT_OBSERVABLE, "base_rate_failure_30d": base}, indent=2, default=str))
    print(f"saved {MODEL_PATH}; outputs in {OUT}")


if __name__ == "__main__":
    main()
