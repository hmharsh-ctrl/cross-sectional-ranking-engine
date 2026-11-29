"""
Day 7: IC analytics + IC-weighted signal blend.

Run from project root:   python day7.py      (needs day4.py, day5.py, day6.py in the same folder; ~5-10 min)
Reads :  data/processed/labelled.parquet, data/raw/prices.parquet
Writes:  outputs/day7_ic_table.csv, day7_ic_by_sector.csv, day7_ic_decay.csv, day7_charts.png
         data/processed/blend_scores.parquet     (signals + blend, used again on Days 8 and 13)

What it does
 1. Trains 4 signals on the FIT block only: Day-4 composite, pointwise regression, lambdarank, xendcg.
 2. Scores the CAL + TEST dates, computes each signal's daily rank IC.
 3. IC-WEIGHTED BLEND: weight each signal by its trailing IC-IR (negative -> 0).
    POINT-IN-TIME DETAIL: the IC of date s needs the return up to s+21, so it is only KNOWN 21 trading
    days later. The weights at date t therefore use IC values lagged by 21 days. Without this lag the
    blend would silently peek into the future.
 4. IC by sector, IC decay curve (horizons 1..63 days), signal rank-autocorrelation (turnover proxy).
 All evaluation numbers are on the TEST block only.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from day4 import ic_by_date, ic_summary, fama_macbeth, composite_score, FEATURES, H
from day5 import split_time, FIT_END, CAL_END, EMBARGO
from day6 import prep, fit_score

DECAY_H = (1, 5, 10, 21, 42, 63)
LOOKBACK, MIN_OBS = 252, 63
SIGNALS = ["composite", "pointwise_reg", "lambdarank", "xendcg"]


# ---------- signals ----------
def build_signals(fit, rest):
    S = rest[["date", "symbol", "sector", "fwd_ret", "rel_ret"]].copy()
    fm = fama_macbeth(fit, FEATURES)                                   # weights from FIT only
    S["composite"] = composite_score(rest, fm["t_stat_NW"])
    for model_name, col in [("pointwise_reg", "pointwise_reg"), ("listwise_lambdarank", "lambdarank"),
                            ("listwise_xendcg", "xendcg")]:
        r = fit_score(model_name, fit, rest)
        S[col] = r[0] if isinstance(r, tuple) else r
        print(f"  trained + scored: {col}")
    return S


# ---------- IC-weighted blend ----------
def ic_weights(ics: pd.DataFrame, lag=H, lookback=LOOKBACK, min_obs=MIN_OBS) -> pd.DataFrame:
    lagged = ics.shift(lag)                                            # IC only known `lag` days later
    mu = lagged.rolling(lookback, min_periods=min_obs).mean()
    sd = lagged.rolling(lookback, min_periods=min_obs).std()
    w = (mu / sd).clip(lower=0)                                        # trailing IC-IR, negatives -> 0
    tot = w.sum(axis=1)
    w = w.div(tot.where(tot > 0), axis=0).fillna(1.0 / ics.shape[1])   # no info yet -> equal weights
    return w.div(w.sum(axis=1), axis=0)


def make_blend(S, cols, weights: pd.DataFrame) -> pd.Series:
    R = S.groupby("date")[cols].rank(pct=True) - 0.5                   # scale-free: within-date ranks
    W = weights[cols].reindex(S["date"]).to_numpy()
    out = pd.Series((R.to_numpy() * W).sum(axis=1), index=S.index)
    g = out.groupby(S["date"])
    return (out - g.transform("mean")) / (g.transform("std") + 1e-9)


# ---------- analytics ----------
def ic_by_sector(T, col, min_names=10):
    tmp = T[["date", "sector", col, "fwd_ret"]].copy()
    tmp["a"] = tmp.groupby(["date", "sector"])[col].rank()
    tmp["b"] = tmp.groupby(["date", "sector"])["fwd_ret"].rank()
    tmp = tmp[tmp.groupby(["date", "sector"])["a"].transform("size") >= min_names]
    ic = tmp.groupby(["date", "sector"]).apply(lambda g: g["a"].corr(g["b"]), include_groups=False).dropna()
    return ic.groupby("sector").agg(mean_ic="mean", hit=lambda x: (x > 0).mean(), n_obs="size").round(4)


def rank_autocorr(T, col, lag):
    """Average cross-sectional correlation between the ranking today and `lag` days later (1 = never changes)."""
    A = T.pivot(index="date", columns="symbol", values=col).rank(axis=1)
    B = A.shift(-lag)
    m = A.notna() & B.notna()
    a, b = A.where(m), B.where(m)
    a, b = a.sub(a.mean(axis=1), axis=0), b.sub(b.mean(axis=1), axis=0)
    r = (a * b).sum(axis=1) / np.sqrt((a ** 2).sum(axis=1) * (b ** 2).sum(axis=1))
    return float(r.mean())


def decay_table(T, cols, prices):
    close = prices.pivot(index="date", columns="symbol", values="close").sort_index()
    rows = []
    for h in DECAY_H:
        f = close.shift(-h) / close - 1
        f.index.name, f.columns.name = "date", "symbol"
        X = T.merge(f.reset_index().melt(id_vars="date", var_name="symbol", value_name="fwd_h"),
                    on=["date", "symbol"], how="left")
        for c in cols:
            ic = ic_by_date(X, c, ret_col="fwd_h").dropna()
            rows.append(dict(signal=c, horizon_days=h, mean_ic=ic.mean(),
                             ic_ir=ic.mean() / (ic.std(ddof=1) + 1e-12), n_dates=len(ic)))
        print(f"  decay horizon {h} done")
    return pd.DataFrame(rows)


# ---------- main ----------
def main(df, prices, out_dir="outputs", proc_dir="data/processed", fit_end=FIT_END, cal_end=CAL_END):
    Path(out_dir).mkdir(exist_ok=True); Path(proc_dir).mkdir(parents=True, exist_ok=True)
    df = prep(df)
    fit, cal, test = split_time(df, fit_end, cal_end)
    rest = pd.concat([cal, test]).sort_values(["date", "symbol"]).reset_index(drop=True)
    test_start = pd.Timestamp(cal_end) + pd.tseries.offsets.BDay(EMBARGO)
    print(f"FIT {fit['date'].min().date()}->{fit['date'].max().date()} | scored dates "
          f"{rest['date'].min().date()}->{rest['date'].max().date()} | TEST starts after {test_start.date()}")

    S = build_signals(fit, rest)
    ics = pd.DataFrame({c: ic_by_date(S, c) for c in SIGNALS})          # daily IC of each signal (CAL+TEST)
    W = ic_weights(ics)
    S["blend_ic"] = make_blend(S, SIGNALS, W)
    S["blend_equal"] = make_blend(S, SIGNALS, pd.DataFrame(1.0 / len(SIGNALS), index=W.index, columns=SIGNALS))

    # ---- IC table on TEST ----
    all_cols = SIGNALS + ["blend_equal", "blend_ic"]
    ic_all = {c: (ics[c] if c in SIGNALS else ic_by_date(S, c)) for c in all_cols}
    rows = []
    for c in all_cols:
        x = ic_all[c][ic_all[c].index > test_start]
        rows.append(dict(signal=c, **ic_summary(x)))
    tab = pd.DataFrame(rows)
    tab.round(4).to_csv(Path(out_dir) / "day7_ic_table.csv", index=False)
    print("\nTEST-period IC table (t_nonoverlap is the trustworthy t-stat):")
    print(tab.round(4).to_string(index=False))
    print("\nAverage IC weights during TEST:", W[W.index > test_start].mean().round(3).to_dict())

    T = S[S["date"] > test_start].copy()

    # ---- IC by sector ----
    sec = pd.concat({c: ic_by_sector(T, c) for c in ["lambdarank", "blend_ic"]}, axis=1)
    sec.to_csv(Path(out_dir) / "day7_ic_by_sector.csv")
    print("\nIC by sector (TEST, within-sector ranking):"); print(sec.sort_values(("blend_ic", "mean_ic")).to_string())

    # ---- IC decay + turnover proxy ----
    print("\nIC decay:")
    dec = decay_table(T, ["lambdarank", "blend_ic"], prices)
    dec["rank_autocorr_at_h"] = [rank_autocorr(T, r["signal"], int(r["horizon_days"])) for _, r in dec.iterrows()]
    dec.round(4).to_csv(Path(out_dir) / "day7_ic_decay.csv", index=False)
    print(dec.round(4).to_string(index=False))
    for sig in ["blend_ic"]:
        d = dec[dec["signal"] == sig].set_index("horizon_days")["mean_ic"]
        peak_h = int(d.idxmax()); below = d[(d.index > peak_h) & (d < 0.5 * d.max())]
        print(f"\n{sig}: IC peaks at {peak_h} days ({d.max():.4f}); falls below half of peak "
              f"{'at ' + str(int(below.index[0])) + ' days' if len(below) else 'not within 63 days'}.")
    print("Reading guide: choose a rebalance interval near where IC is still healthy and rank_autocorr is high\n"
          "(low turnover). The final choice must be made net of costs in the Day 13 backtest.")

    # ---- charts ----
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for c in all_cols:
        x = ic_all[c][ic_all[c].index > test_start]
        ax[0].plot(x.fillna(0).cumsum(), lw=2.2 if c == "blend_ic" else 1.0, label=c)
    ax[0].set_title("Cumulative daily rank IC (TEST)"); ax[0].legend(fontsize=7)
    for sig in ["lambdarank", "blend_ic"]:
        d = dec[dec["signal"] == sig]; ax[1].plot(d["horizon_days"], d["mean_ic"], marker="o", label=sig)
    ax[1].axhline(0, color="k", lw=0.6); ax[1].set_xlabel("forward horizon (trading days)")
    ax[1].set_title("IC decay curve (TEST)"); ax[1].legend()
    ax[2].stackplot(W.index, W.T.to_numpy(), labels=SIGNALS); ax[2].legend(fontsize=7, loc="upper left")
    ax[2].set_title("IC-weights over time (lagged 21d)")
    plt.tight_layout(); plt.savefig(Path(out_dir) / "day7_charts.png", dpi=130); plt.close()

    S.to_parquet(Path(proc_dir) / "blend_scores.parquet", index=False)
    print(f"\nSaved tables/charts to {out_dir}/ and blend_scores.parquet to {proc_dir}/")


if __name__ == "__main__":
    df = pd.read_parquet("data/processed/labelled.parquet"); df["date"] = pd.to_datetime(df["date"])
    prices = pd.read_parquet("data/raw/prices.parquet"); prices["date"] = pd.to_datetime(prices["date"])
    main(df, prices)