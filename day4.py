"""
Day 4: labels, Fama-MacBeth, composite baseline ranker, first IC analysis.

Run from project root:   python day4.py
Reads :  data/raw/prices.parquet, data/processed/features.parquet
Writes:  data/processed/labelled.parquet
         outputs/fama_macbeth.csv, outputs/ic_summary.csv, outputs/day4_ic_chart.png

Design (write this in your report):
 * Label = 1 if the stock's 21-day forward return beats the median of the
   eligible stocks ON THE SAME DATE (market effect removed).
 * Composite weights are estimated ONLY on the train period (up to SPLIT_DATE)
   and judged on the test period -> honest out-of-sample IC.
 * Daily rows have overlapping 21-day windows, so IC t-stat is also reported on
   non-overlapping dates (every 21st day). That one is the trustworthy one.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

H = 21                       # forward horizon in trading days
SPLIT_DATE = "2021-12-31"    # train: <= split ; test: > split + embargo
EMBARGO = 21
FEATURES = ["mom_12_1", "mom_6_1", "mom_3m", "ret_1m", "vol_63", "downvol_63",
            "dist_52w_high", "beta_126", "volchg", "amihud", "log_adv"]


# ---------- labels ----------
def make_labels(prices: pd.DataFrame, feats: pd.DataFrame, h: int = H) -> pd.DataFrame:
    close = prices.pivot(index="date", columns="symbol", values="close").sort_index()
    fwd = close.shift(-h) / close - 1                         # uses ONLY future prices
    fwd.index.name, fwd.columns.name = "date", "symbol"
    fwd_long = fwd.reset_index().melt(id_vars="date", var_name="symbol", value_name="fwd_ret")
    df = feats.merge(fwd_long, on=["date", "symbol"], how="left").dropna(subset=["fwd_ret"])
    g = df.groupby("date")["fwd_ret"]
    df["ref"] = g.transform("median")                         # median of eligible stocks that day
    df["rel_ret"] = df["fwd_ret"] - df["ref"]
    df["label"] = (df["fwd_ret"] > df["ref"]).astype(int)
    pct = g.rank(pct=True)
    df["label_q"] = np.minimum((pct * 5).apply(np.ceil) - 1, 4).astype(int)   # 0..4 quintile
    return df.reset_index(drop=True)


# ---------- IC ----------
def ic_by_date(df, score_col, ret_col="fwd_ret", min_n=30):
    r1 = df.groupby("date")[score_col].rank()
    r2 = df.groupby("date")[ret_col].rank()
    tmp = pd.DataFrame({"date": df["date"], "a": r1, "b": r2})
    n = tmp.groupby("date")["a"].transform("size")
    tmp = tmp[n >= min_n]
    return tmp.groupby("date").apply(lambda g: g["a"].corr(g["b"]), include_groups=False)


def ic_summary(ic: pd.Series) -> dict:
    ic = ic.dropna()
    if len(ic) < 5:
        return dict(mean_ic=np.nan, ic_ir=np.nan, t_naive=np.nan, t_nonoverlap=np.nan, hit=np.nan, n=len(ic))
    sd = ic.std(ddof=1)
    no = ic.iloc[::H]                                         # non-overlapping windows
    t_no = no.mean() / (no.std(ddof=1) / np.sqrt(len(no))) if len(no) > 3 else np.nan
    return dict(mean_ic=ic.mean(), ic_ir=ic.mean() / sd, t_naive=ic.mean() / sd * np.sqrt(len(ic)),
                t_nonoverlap=t_no, hit=(ic > 0).mean(), n=len(ic))


# ---------- Fama-MacBeth ----------
def fama_macbeth(df, cols, ret_col="rel_ret", lags=H - 1):
    betas, idx = [], []
    for dt, g in df.groupby("date"):
        if len(g) < 30:
            continue
        X = np.column_stack([np.ones(len(g)), g[cols].to_numpy()])
        b = np.linalg.lstsq(X, g[ret_col].to_numpy(), rcond=None)[0]
        betas.append(b[1:]); idx.append(dt)
    B = pd.DataFrame(betas, index=idx, columns=cols)
    rows = []
    for c in cols:                                            # Newey-West t-stat (handles overlap)
        res = sm.OLS(B[c].to_numpy(), np.ones(len(B))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
        rows.append((c, B[c].mean(), float(res.tvalues[0])))
    return pd.DataFrame(rows, columns=["feature", "mean_beta", "t_stat_NW"]).set_index("feature")


# ---------- composite ----------
def composite_score(df, weights: pd.Series):
    w = weights / weights.abs().sum()
    return df[weights.index].to_numpy() @ w.to_numpy()


def main(prices, feats, out_dir="outputs", proc_dir="data/processed"):
    Path(out_dir).mkdir(exist_ok=True); Path(proc_dir).mkdir(parents=True, exist_ok=True)
    df = make_labels(prices, feats)
    df.to_parquet(Path(proc_dir) / "labelled.parquet", index=False)
    print(f"Labelled rows: {len(df):,} | dates {df['date'].min().date()} -> {df['date'].max().date()}")
    print(f"Label balance (should be ~0.5): {df['label'].mean():.3f}")

    split = pd.Timestamp(SPLIT_DATE)
    train = df[df["date"] <= split]
    test = df[df["date"] > split + pd.tseries.offsets.BDay(EMBARGO)]
    print(f"Train dates: {train['date'].nunique()} | Test dates: {test['date'].nunique()}")

    # 1) Fama-MacBeth on TRAIN only
    fm = fama_macbeth(train, FEATURES)
    fm.round(5).to_csv(Path(out_dir) / "fama_macbeth.csv")
    print("\nFama-MacBeth (train, Newey-West t):"); print(fm.round(4).to_string())

    # 2) composite = z-scores weighted by FM t-stats (only train info used)
    df["composite"] = composite_score(df, fm["t_stat_NW"])
    train = df[df["date"] <= split]
    test = df[df["date"] > split + pd.tseries.offsets.BDay(EMBARGO)]

    # 3) IC for each single feature + composite, train vs test
    rows, ic_comp = [], ic_by_date(df, "composite")
    for name in FEATURES + ["composite"]:
        ic = ic_comp if name == "composite" else ic_by_date(df, name)
        for part, mask in [("train", ic.index <= split),
                           ("test", ic.index > split + pd.tseries.offsets.BDay(EMBARGO))]:
            rows.append(dict(signal=name, period=part, **ic_summary(ic[mask])))
    summ = pd.DataFrame(rows)
    summ.round(4).to_csv(Path(out_dir) / "ic_summary.csv", index=False)
    print("\nIC summary (test = out-of-sample):")
    print(summ[summ["period"] == "test"].drop(columns="period").round(4).to_string(index=False))
    print("\nComposite, train vs test:")
    print(summ[summ["signal"] == "composite"].round(4).to_string(index=False))

    # 4) chart
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax[0].plot(ic_comp.rolling(63).mean(), lw=1.2)
    ax[0].axhline(0, color="k", lw=0.6); ax[0].axvline(split, color="r", ls="--", lw=1, label="train | test")
    ax[0].set_title("Composite rank IC (rolling 63-day mean)"); ax[0].legend()
    ax[1].plot(ic_comp.fillna(0).cumsum(), lw=1.2); ax[1].axvline(split, color="r", ls="--", lw=1)
    ax[1].set_title("Cumulative daily rank IC"); plt.tight_layout()
    plt.savefig(Path(out_dir) / "day4_ic_chart.png", dpi=130)
    print(f"\nChart saved: {out_dir}/day4_ic_chart.png")


if __name__ == "__main__":
    prices = pd.read_parquet("data/raw/prices.parquet"); prices["date"] = pd.to_datetime(prices["date"])
    feats = pd.read_parquet("data/processed/features.parquet"); feats["date"] = pd.to_datetime(feats["date"])
    main(prices, feats)