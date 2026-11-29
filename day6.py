"""
Day 6: learning-to-rank.  LightGBM lambdarank (the brief's main engine) vs other ranking approaches.

Run from project root:   python day6.py      (needs day4.py and day5.py in the same folder)
Reads :  data/processed/labelled.parquet, data/processed/features.parquet
Writes:  outputs/day6_model_comparison.csv, day6_cv_report.csv, day6_charts.png,
         day6_latest_top20.csv, models/lambdarank.joblib

Approaches compared (same features, same time split as Day 5, so numbers are comparable):
    pointwise_reg        LightGBM regression on the per-date percentile rank of the forward return
    pointwise_clf        LightGBM classifier on the "beats median" label   (= Day 5 model)
    pairwise_xgb         XGBoost rank:pairwise            (skipped if xgboost is not installed)
    listwise_lambdarank  LightGBM lambdarank (LambdaMART) -> MAIN ENGINE
    listwise_xendcg      LightGBM rank_xendcg (listwise cross-entropy)
Each date's cross-section is one "query" (group). Relevance = forward-return quintile (0..4).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ndcg_score, roc_auc_score

from day4 import ic_by_date, ic_summary, FEATURES
from day5 import split_time, ece, FIT_END, CAL_END, EMBARGO

try:
    import xgboost as xgb
except Exception:
    xgb = None

N_TREES = 200
COMMON = dict(n_estimators=N_TREES, learning_rate=0.03, num_leaves=15, min_child_samples=300,
              subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
              random_state=42, verbose=-1)


# ---------- data helpers ----------
def prep(df):
    df = df.replace([np.inf, -np.inf], np.nan)
    bad = df[FEATURES].isna().any(axis=1)
    if bad.any():
        print(f"Dropping {bad.sum():,} rows with NaN/inf features")
    return df[~bad].sort_values(["date", "symbol"]).reset_index(drop=True)


def group_sizes(d):
    return d.groupby("date", sort=True).size().to_numpy()


# ---------- models ----------
def fit_score(name, tr, te):
    """Fit one approach on `tr`, return a score for each row of `te` (higher = better)."""
    Xtr, Xte = tr[FEATURES].to_numpy(), te[FEATURES].to_numpy()
    if name == "pointwise_reg":
        y = tr.groupby("date")["fwd_ret"].rank(pct=True).to_numpy()
        return lgb.LGBMRegressor(**COMMON).fit(Xtr, y).predict(Xte)
    if name == "pointwise_clf":
        return lgb.LGBMClassifier(**COMMON).fit(Xtr, tr["label"].to_numpy()).predict_proba(Xte)[:, 1]
    if name == "listwise_lambdarank":
        m = lgb.LGBMRanker(objective="lambdarank", lambdarank_truncation_level=50, **COMMON)
        m.fit(Xtr, tr["label_q"].to_numpy(), group=group_sizes(tr))
        return m.predict(Xte), m
    if name == "listwise_xendcg":
        m = lgb.LGBMRanker(objective="rank_xendcg", **COMMON)
        return m.fit(Xtr, tr["label_q"].to_numpy(), group=group_sizes(tr)).predict(Xte)
    if name == "pairwise_xgb":
        qid = tr["date"].rank(method="dense").astype(int).to_numpy()
        m = xgb.XGBRanker(objective="rank:pairwise", n_estimators=N_TREES, learning_rate=0.05, max_depth=4,
                          subsample=0.7, colsample_bytree=0.7, reg_lambda=5.0, min_child_weight=50,
                          tree_method="hist", random_state=42)
        return m.fit(Xtr, tr["label_q"].to_numpy(), qid=qid).predict(Xte)
    raise ValueError(name)


# ---------- metrics ----------
def ndcg_at(te, score, ks=(10, 20, 50)):
    """Mean NDCG@k over dates. Gains = 2^relevance - 1 (same as lambdarank's default)."""
    gain = (2.0 ** te["label_q"].to_numpy() - 1).astype(float)
    sizes = group_sizes(te); edges = np.r_[0, np.cumsum(sizes)]
    out = {k: [] for k in ks}
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < 2 * max(ks) // 5:
            continue
        for k in ks:
            out[k].append(ndcg_score(gain[a:b][None, :], score[a:b][None, :], k=k))
    return {f"ndcg@{k}": float(np.mean(v)) for k, v in out.items()}


def top_bottom_spread(te, score, q=0.10):
    d = te[["date", "rel_ret"]].copy(); d["r"] = pd.Series(score, index=d.index).groupby(d["date"]).rank(pct=True)
    top = d[d["r"] > 1 - q].groupby("date")["rel_ret"].mean()
    bot = d[d["r"] <= q].groupby("date")["rel_ret"].mean()
    return float((top - bot).mean())


def evaluate(name, te, score):
    ic = ic_by_date(te.assign(_s=score), "_s")
    s = ic_summary(ic)
    return dict(model=name, mean_ic=s["mean_ic"], ic_ir=s["ic_ir"], t_nonoverlap=s["t_nonoverlap"], hit=s["hit"],
                **ndcg_at(te, score), decile_spread=top_bottom_spread(te, score)), ic


# ---------- purged, embargoed, expanding-window CV (development period only) ----------
def purged_splits(dates, n_splits=5, embargo=EMBARGO):
    u = np.array(sorted(pd.unique(dates)))
    fold = len(u) // (n_splits + 1)
    for k in range(1, n_splits + 1):
        tr_end = fold * k; va_s = tr_end + embargo; va_e = va_s + fold
        if len(u[va_s:va_e]) == 0:
            break
        yield u[:tr_end], u[va_s:va_e]


def cv_report(dev, names=("pointwise_reg", "listwise_lambdarank")):
    rows = []
    for k, (tr_d, va_d) in enumerate(purged_splits(dev["date"].to_numpy()), 1):
        tr, va = dev[dev["date"].isin(tr_d)], dev[dev["date"].isin(va_d)]
        for n in names:
            sc = fit_score(n, tr, va); sc = sc[0] if isinstance(sc, tuple) else sc
            ic = ic_by_date(va.assign(_s=sc), "_s").mean()
            rows.append(dict(fold=k, model=n, train_end=pd.Timestamp(tr_d[-1]).date(),
                             valid_start=pd.Timestamp(va_d[0]).date(), valid_end=pd.Timestamp(va_d[-1]).date(), mean_ic=ic))
        print(f"  CV fold {k} done")
    return pd.DataFrame(rows)


# ---------- main ----------
def main(df, latest=None, out_dir="outputs", model_dir="models", fit_end=FIT_END, cal_end=CAL_END, run_cv=True):
    Path(out_dir).mkdir(exist_ok=True); Path(model_dir).mkdir(exist_ok=True)
    df = prep(df)
    fit, cal, test = split_time(df, fit_end, cal_end)
    for nm, p in [("FIT", fit), ("CAL", cal), ("TEST", test)]:
        print(f"{nm:5s}: {p['date'].min().date()} -> {p['date'].max().date()} | {len(p):,} rows | "
              f"{p['date'].nunique()} dates | ~{int(p.groupby('date').size().median())} stocks/date")

    names = ["pointwise_reg", "pointwise_clf", "listwise_lambdarank", "listwise_xendcg"]
    if xgb is not None:
        names.insert(2, "pairwise_xgb")
    else:
        print("[xgboost not installed -> pairwise model skipped; pip install xgboost]")

    rows, ics, main_model = [], {}, None
    for n in names:
        r = fit_score(n, fit, test)
        if isinstance(r, tuple):
            score, main_model = r
        else:
            score = r
        res, ic = evaluate(n, test, score); rows.append(res); ics[n] = ic
        if n == "listwise_lambdarank":
            main_score = score
    rnd = np.random.default_rng(0).normal(size=len(test))                    # random-ranking reference
    res, ic = evaluate("random (reference)", test, rnd); rows.append(res); ics["random (reference)"] = ic
    comp = pd.DataFrame(rows)
    comp.round(4).to_csv(Path(out_dir) / "day6_model_comparison.csv", index=False)
    print("\nTEST-period comparison (higher is better; 'random' shows what NDCG/IC look like with no skill):")
    print(comp.round(4).to_string(index=False))
    s = Path(out_dir) / "ic_summary.csv"
    if s.exists():
        b = pd.read_csv(s); b = b[(b["signal"] == "composite") & (b["period"] == "test")]
        if len(b):
            print(f"\nDay 4 baseline composite (test): IC {b['mean_ic'].iloc[0]:.4f}, t_nonoverlap {b['t_nonoverlap'].iloc[0]:.2f}")

    # main engine: calibrate its score into P(out-perform) with Platt scaling on the CAL block
    cal_score = main_model.predict(cal[FEATURES].to_numpy())
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(cal_score.reshape(-1, 1), cal["label"].to_numpy())
    p_test = platt.predict_proba(main_score.reshape(-1, 1))[:, 1]
    print(f"\nLambdarank score -> P(out-perform) with Platt:  TEST AUC {roc_auc_score(test['label'], p_test):.4f} | "
          f"ECE {ece(p_test, test['label'].to_numpy()):.4f} | prob range {p_test.min():.3f}-{p_test.max():.3f}")
    joblib.dump({"model": main_model, "platt": platt, "features": FEATURES}, Path(model_dir) / "lambdarank.joblib")

    # time-aware CV report (development period only: TEST is never touched)
    if run_cv:
        print("\nPurged expanding-window CV on development period (embargo 21 days):")
        dev = df[df["date"] <= pd.Timestamp(cal_end)]
        cv = cv_report(dev)
        cv.round(4).to_csv(Path(out_dir) / "day6_cv_report.csv", index=False)
        piv = cv.pivot(index="fold", columns="model", values="mean_ic")
        print(piv.round(4).to_string()); print("mean:", piv.mean().round(4).to_dict(), "| std:", piv.std().round(4).to_dict())

    # charts
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for n, ic in ics.items():
        ax[0].plot(ic.fillna(0).cumsum(), lw=1.1, label=n, ls="--" if n.startswith("random") else "-")
    ax[0].set_title("Cumulative daily rank IC on TEST"); ax[0].legend(fontsize=7)
    imp = pd.Series(main_model.booster_.feature_importance("gain"), index=FEATURES).sort_values()
    (imp / imp.sum()).plot.barh(ax=ax[1]); ax[1].set_title("Lambdarank feature importance (share of gain)")
    plt.tight_layout(); plt.savefig(Path(out_dir) / "day6_charts.png", dpi=130); plt.close()

    # today's shortlist
    if latest is not None and len(latest):
        latest = latest.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)
        sc = main_model.predict(latest[FEATURES].to_numpy())
        out = latest[["date", "symbol", "sector"]].copy(); out["score"] = sc
        out["P_outperform"] = platt.predict_proba(sc.reshape(-1, 1))[:, 1]
        out["rank"] = out["score"].rank(ascending=False, method="first").astype(int)
        out = out.sort_values("rank").head(20)
        out.to_csv(Path(out_dir) / "day6_latest_top20.csv", index=False)
        print(f"\nTop 10 on {pd.Timestamp(out['date'].iloc[0]).date()}:")
        print(out[["rank", "symbol", "sector", "P_outperform"]].head(10).round(3).to_string(index=False))
    print(f"\nSaved to {out_dir}/ and {model_dir}/")


if __name__ == "__main__":
    df = pd.read_parquet("data/processed/labelled.parquet"); df["date"] = pd.to_datetime(df["date"])
    feats = pd.read_parquet("data/processed/features.parquet"); feats["date"] = pd.to_datetime(feats["date"])
    main(df, latest=feats[feats["date"] == feats["date"].max()])