"""
Day 5: logistic regression + LightGBM, probability calibration, reliability, SHAP.

Run from project root:   python day5.py        (needs day4.py in the same folder)
Reads :  data/processed/labelled.parquet, data/processed/features.parquet
Writes:  outputs/day5_model_comparison.csv, day5_reliability.png,
         day5_shap_importance.png, day5_latest_top10.csv, models/*.joblib

Three time blocks (never shuffled, 21-day gaps between them):
    FIT  : fit the models                     (up to FIT_END)
    CAL  : fit the calibration map            (after FIT_END + gap, up to CAL_END)
    TEST : judge everything, untouched until now (after CAL_END + gap)
The TEST block is the same 2022+ period used for the Day 4 baseline, so numbers compare.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
import lightgbm as lgb

from day4 import ic_by_date, ic_summary, FEATURES

FIT_END, CAL_END, EMBARGO = "2019-12-31", "2021-12-31", 21
EPS = 1e-6


# ---------- helpers ----------
def split_time(df, fit_end=FIT_END, cal_end=CAL_END):
    gap = pd.tseries.offsets.BDay(EMBARGO)
    fe, ce = pd.Timestamp(fit_end), pd.Timestamp(cal_end)
    return (df[df["date"] <= fe],
            df[(df["date"] > fe + gap) & (df["date"] <= ce)],
            df[df["date"] > ce + gap])


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def reliability_table(p, y, bins=10):
    """Equal-COUNT bins: probabilities cluster near 0.5, so equal-width bins would be useless."""
    d = pd.DataFrame({"p": p, "y": y})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False)
    return d.groupby("bin").agg(conf=("p", "mean"), acc=("y", "mean"), n=("y", "size"))


def ece(p, y, bins=10):
    t = reliability_table(p, y, bins)
    return float((t["n"] / t["n"].sum() * (t["acc"] - t["conf"]).abs()).sum())


def fit_calibrators(p_cal, y_cal):
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_cal).reshape(-1, 1), y_cal)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_cal, y_cal)
    return (lambda p: platt.predict_proba(logit(p).reshape(-1, 1))[:, 1]), iso.predict, platt, iso


def evaluate(name, p, y, df_test, score):
    ic = ic_by_date(df_test.assign(_s=score), "_s")
    s = ic_summary(ic)
    return dict(model=name, auc=roc_auc_score(y, p), brier=brier_score_loss(y, p),
                logloss=log_loss(y, np.clip(p, EPS, 1 - EPS)), ece=ece(p, y),
                mean_ic=s["mean_ic"], ic_ir=s["ic_ir"], t_nonoverlap=s["t_nonoverlap"], hit=s["hit"])


def quintile_table(df_test, score):
    """Mean forward relative return per score quintile (1=worst ... 5=best). Should rise left to right."""
    d = df_test.assign(_s=score)
    d["q"] = d.groupby("date")["_s"].transform(lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)) + 1
    return d.groupby("q")["rel_ret"].mean()


# ---------- main ----------
def main(df, latest=None, out_dir="outputs", model_dir="models", fit_end=FIT_END, cal_end=CAL_END):
    Path(out_dir).mkdir(exist_ok=True); Path(model_dir).mkdir(exist_ok=True)
    # --- data hygiene: drop rows with NaN / inf features and say exactly what was removed ---
    df = df.replace([np.inf, -np.inf], np.nan)
    bad = df[FEATURES].isna().any(axis=1)
    if bad.any():
        print(f"WARNING: dropping {bad.sum():,} of {len(df):,} rows with NaN/inf features "
              f"({bad.sum() / len(df):.2%}) on {df.loc[bad, 'date'].nunique()} dates")
        print("  NaN count per feature:", df.loc[bad, FEATURES].isna().sum()[lambda x: x > 0].to_dict())
        print("  Worst dates:", df.loc[bad].groupby("date").size().sort_values(ascending=False).head(5).to_dict())
        df = df[~bad]
    if latest is not None:
        latest = latest.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
    fit, cal, test = split_time(df, fit_end, cal_end)
    for nm, part in [("FIT", fit), ("CAL", cal), ("TEST", test)]:
        print(f"{nm:5s}: {part['date'].min().date()} -> {part['date'].max().date()} | "
              f"{len(part):,} rows | base rate {part['label'].mean():.3f}")

    Xf, yf = fit[FEATURES].to_numpy(), fit["label"].to_numpy()
    Xc, yc = cal[FEATURES].to_numpy(), cal["label"].to_numpy()
    Xt, yt = test[FEATURES].to_numpy(), test["label"].to_numpy()

    # --- models (fixed, conservative settings; tuning comes on Day 12) ---
    models = {
        "logistic": LogisticRegression(C=0.1, max_iter=2000),
        "lightgbm": lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=15,
                                       min_child_samples=300, subsample=0.7, subsample_freq=1,
                                       colsample_bytree=0.7, reg_lambda=5.0, random_state=42, verbose=-1),
    }
    rows, calib_store, raw_test = [], {}, {}
    for name, m in models.items():
        m.fit(Xf, yf)
        p_cal, p_test = m.predict_proba(Xc)[:, 1], m.predict_proba(Xt)[:, 1]
        platt_f, iso_f, platt, iso = fit_calibrators(p_cal, yc)
        calib_store[name] = (platt_f, iso_f); raw_test[name] = p_test
        rows.append(evaluate(f"{name} (raw)", p_test, yt, test, p_test))
        rows.append(evaluate(f"{name} + Platt", platt_f(p_test), yt, test, p_test))
        rows.append(evaluate(f"{name} + isotonic", iso_f(p_test), yt, test, p_test))
        joblib.dump({"model": m, "platt": platt, "iso": iso}, Path(model_dir) / f"{name}.joblib")

    comp = pd.DataFrame(rows)
    comp.round(4).to_csv(Path(out_dir) / "day5_model_comparison.csv", index=False)
    print("\nTEST-period comparison (Day 4 baseline composite: IC 0.0172, t_nonoverlap 0.80):")
    print(comp.round(4).to_string(index=False))
    print("(IC uses the raw ranking score: calibration changes probabilities, not the order.)")

    for name in models:
        print(f"\nMean forward relative return by {name} score quintile (1=worst, 5=best):")
        print((quintile_table(test, raw_test[name]) * 100).round(3).astype(str).add("%").to_string())

    # --- reliability diagram ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, name in zip(axes, models):
        platt_f, iso_f = calib_store[name]
        for lbl, p in [("raw", raw_test[name]), ("Platt", platt_f(raw_test[name])), ("isotonic", iso_f(raw_test[name]))]:
            t = reliability_table(p, yt)
            ax.plot(t["conf"], t["acc"], marker="o", label=lbl)
        lo, hi = ax.get_xlim(); ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, label="perfect")
        ax.set_title(f"{name}: reliability on TEST (equal-count bins)")
        ax.set_xlabel("predicted P(out-perform)"); ax.set_ylabel("actual frequency"); ax.legend()
    plt.tight_layout(); plt.savefig(Path(out_dir) / "day5_reliability.png", dpi=130); plt.close()

    # --- SHAP-style attributions for LightGBM (LightGBM's built-in TreeSHAP: no extra install) ---
    gbm = models["lightgbm"]
    samp = test.sample(min(6000, len(test)), random_state=0)
    contrib = gbm.booster_.predict(samp[FEATURES].to_numpy(), pred_contrib=True)[:, :-1]  # last col = bias
    imp = pd.Series(np.abs(contrib).mean(axis=0), index=FEATURES).sort_values()
    plt.figure(figsize=(7, 5)); imp.plot.barh(); plt.title("LightGBM: mean |SHAP| (TEST sample)")
    plt.tight_layout(); plt.savefig(Path(out_dir) / "day5_shap_importance.png", dpi=130); plt.close()
    print("\nSHAP importance (top 5):"); print(imp.sort_values(ascending=False).head(5).round(4).to_string())

    if latest is not None and len(latest):
        lv = gbm.booster_.predict(latest[FEATURES].to_numpy(), pred_contrib=True)[:, :-1]
        p_raw = gbm.predict_proba(latest[FEATURES].to_numpy())[:, 1]
        out = latest[["symbol"]].copy(); out["score"] = p_raw
        out["P_outperform"] = calib_store["lightgbm"][0](p_raw)          # Platt-calibrated probability
        out["rank"] = out["score"].rank(ascending=False, method="first").astype(int)
        lv = pd.DataFrame(lv, columns=FEATURES, index=out.index)
        out["top_drivers"] = [", ".join(f"{c}({row[c]:+.3f})" for c in row.abs().sort_values(ascending=False).index[:3])
                              for _, row in lv.iterrows()]
        out = out.sort_values("rank").head(10)
        out.to_csv(Path(out_dir) / "day5_latest_top10.csv", index=False)
        print(f"\nTop 10 on {pd.Timestamp(latest['date'].iloc[0]).date()} (Platt-calibrated probability):")
        print(out[["rank", "symbol", "P_outperform", "top_drivers"]].round(3).to_string(index=False))
    print(f"\nSaved to {out_dir}/ and {model_dir}/")


if __name__ == "__main__":
    df = pd.read_parquet("data/processed/labelled.parquet"); df["date"] = pd.to_datetime(df["date"])
    feats = pd.read_parquet("data/processed/features.parquet"); feats["date"] = pd.to_datetime(feats["date"])
    main(df, latest=feats[feats["date"] == feats["date"].max()])