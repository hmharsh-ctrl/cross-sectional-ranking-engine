"""
Day 3: cross-sectional feature engineering (price + volume features only).

Run from project root:   python src/features.py
Reads :  data/raw/prices.parquet   (date, symbol, close, volume)
         data/raw/universe.csv     (symbol, company, sector)
Writes:  data/processed/features.parquet   (one row per date x symbol)

Steps:  raw features -> eligibility filter -> winsorise per date
        -> z-score per date -> sector-neutralise -> re-z-score

Point-in-time rule: every feature at date t uses only data up to and including t.
LIMITATION (report): no fundamentals (value/quality) yet; free data is not PIT.
"""
from pathlib import Path
import numpy as np
import pandas as pd

MIN_HISTORY = 252          # trading days of history before a stock is eligible
MIN_STOCKS_PER_DATE = 30  # min stocks needed to rank a date
MIN_ADV = 1e7              # min 20-day avg traded value (Rs 1 crore)
FEATURES = ["mom_12_1", "mom_6_1", "mom_3m", "ret_1m", "vol_63", "downvol_63",
            "dist_52w_high", "beta_126", "volchg", "amihud", "log_adv"]


def raw_features(prices: pd.DataFrame):
    close = prices.pivot(index="date", columns="symbol", values="close").sort_index()
    volume = prices.pivot(index="date", columns="symbol", values="volume").sort_index()
    ret = close.pct_change(fill_method=None)
    mkt = ret.mean(axis=1)                      # equal-weight universe return = market proxy
    dvol = close * volume
    adv20 = dvol.rolling(20).mean()

    f = {
        "mom_12_1": close.shift(21) / close.shift(252) - 1,     # skip latest month
        "mom_6_1": close.shift(21) / close.shift(126) - 1,
        "mom_3m": close / close.shift(63) - 1,
        "ret_1m": close / close.shift(21) - 1,                  # short-term reversal
        "vol_63": ret.rolling(63).std(),
        "downvol_63": ret.clip(upper=0).rolling(63).std(),
        "dist_52w_high": close / close.rolling(252).max() - 1,
        "beta_126": ret.rolling(126, min_periods=100).cov(mkt).div(mkt.rolling(126, min_periods=100).var(), axis=0),
        "volchg": volume.rolling(20).mean() / volume.rolling(120).mean() - 1,
        "amihud": np.log((ret.abs() / dvol.replace(0, np.nan)).rolling(21).mean().replace(0, np.nan)),
        "log_adv": np.log(adv20.replace(0, np.nan)),
    }
    history = close.notna().cumsum()
    eligible = (history >= MIN_HISTORY) & (adv20 >= MIN_ADV)
    return f, eligible


def to_long(wide: pd.DataFrame, name: str) -> pd.Series:
    w = wide.copy(); w.index.name = "date"; w.columns.name = "symbol"
    long = w.reset_index().melt(id_vars="date", var_name="symbol", value_name=name)
    return long.set_index(["date", "symbol"])[name]


def cross_sectional_scale(df: pd.DataFrame, cols, sector=None) -> pd.DataFrame:
    """Vectorised (fast) winsorise -> z-score -> sector-neutralise -> re-z, all per date."""
    def z(col):
        g = df.groupby("date")[col]
        return (df[col] - g.transform("mean")) / (g.transform("std") + 1e-9)
    for c in cols:                                          # winsorise 1%/99% per date
        g = df.groupby("date")[c]
        df[c] = df[c].clip(df["date"].map(g.quantile(0.01)), df["date"].map(g.quantile(0.99)))
    for c in cols:
        df[c] = z(c)
        df[c] = df[c] - df.groupby(["date", "sector"])[c].transform("mean")   # sector-neutral
        df[c] = z(c)
    return df


def build_features(prices: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    f, eligible = raw_features(prices)
    long = pd.concat([to_long(w, n) for n, w in f.items()] + [to_long(eligible.astype(float), "eligible")], axis=1)
    long = long[long["eligible"] == 1.0].drop(columns="eligible")
    long = long.replace([np.inf, -np.inf], np.nan).dropna()           # inf/NaN can never reach the models
    long = long.reset_index()
    n_per_date = long.groupby("date")["symbol"].transform("size")
    long = long[n_per_date >= MIN_STOCKS_PER_DATE]                    # need enough stocks to rank a date
    sector = universe.set_index("symbol")["sector"]
    long["sector"] = long["symbol"].map(sector).fillna("Unknown")
    long = cross_sectional_scale(long, FEATURES)
    return long.sort_values(["date", "symbol"]).reset_index(drop=True)


def check_no_lookahead(prices, universe, frac=0.8):
    """Rebuild features using only data up to date T; values at T must match the full run."""
    full = build_features(prices, universe)
    dates = sorted(full["date"].unique()); T = dates[int(len(dates) * frac)]
    cut = build_features(prices[prices["date"] <= T], universe)
    a = full[full["date"] == T].set_index("symbol")[FEATURES]
    b = cut[cut["date"] == T].set_index("symbol")[FEATURES].reindex(a.index)
    ok = np.allclose(a.values, b.values, atol=1e-9, equal_nan=True)
    print(f"Look-ahead check at {pd.Timestamp(T).date()}: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    prices = pd.read_parquet("data/raw/prices.parquet")
    prices["date"] = pd.to_datetime(prices["date"])
    universe = pd.read_csv("data/raw/universe.csv")
    feats = build_features(prices, universe)
    out = Path("data/processed"); out.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(out / "features.parquet", index=False)
    per_date = feats.groupby("date").size()
    print(f"Saved {len(feats):,} rows | {feats['symbol'].nunique()} stocks | "
          f"{feats['date'].min().date()} -> {feats['date'].max().date()}")
    print(f"Stocks per date: min {per_date.min()}, median {int(per_date.median())}, max {per_date.max()}")
    print(feats[FEATURES].describe().loc[["mean", "std"]].round(3))
    check_no_lookahead(prices, universe)