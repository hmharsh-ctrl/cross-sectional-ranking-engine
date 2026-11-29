"""
Day 11: model ensembling and stacking with leak-free, time-aware out-of-fold (OOF) scores.

Run from project root:   python day11.py     (needs day4/5/6/8.py in the same folder; ~15-25 minutes)
Reads :  data/processed/labelled.parquet
Writes:  outputs/day11_ensemble_lift.csv, day11_oof_ic.csv, day11_stack_coefs.csv, day11_charts.png
         data/processed/ensemble_scores_test.parquet, models/ensemble_bundle.joblib

Design (write this in the report)
  DEV  = dates up to 2021-12-31          TEST = after 2022-01-31 (same untouched test period as Days 5-8)
  Base learners (all trained on the SAME data so the comparison is fair):
      logistic regression | LightGBM lambdarank | LightGBM rank_xendcg | LightGBM pointwise | random forest
      | XGBoost pairwise ranker (only if xgboost is installed)
  OOF: 5 expanding-window folds on DEV with a 21-day embargo -> every OOF score comes from a model that never saw
       that date or its forward-return window. The stack's meta-learner is trained ONLY on these OOF scores.
  Ensembles (all use within-date percentile RANKS, so model scales do not matter):
      equal rank-average | IC-weighted rank-average (weights = OOF IC-IR) | STACK (logistic meta-model, auditable coefficients)
  Champion single model is picked by OOF IC (never by TEST). Lift = ensemble IC minus champion IC, with a t-stat on
  non-overlapping dates.  Calibration is refitted on the stacked score with a rolling Platt map (the Day-8 lesson).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression

from day4 import ic_by_date, ic_summary, FEATURES, H
from day5 import CAL_END, EMBARGO, ece
from day6 import prep, group_sizes, COMMON, evaluate, purged_splits, xgb
from day8 import blocks_rolling, block_probs

N_FOLDS = 5
LEARNERS = ["logistic", "lgb_lambdarank", "lgb_xendcg", "lgb_pointwise", "random_forest"] + (["xgb_pairwise"] if xgb is not None else [])


# ---------- base learners ----------
def fit_one(name, tr):
    X = tr[FEATURES].to_numpy()
    rank_target = tr.groupby("date")["fwd_ret"].rank(pct=True).to_numpy()
    if name == "logistic":
        return LogisticRegression(C=0.1, max_iter=2000).fit(X, tr["label"].to_numpy())
    if name == "lgb_pointwise":
        return lgb.LGBMRegressor(**COMMON).fit(X, rank_target)
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=60, max_depth=10, min_samples_leaf=500, max_features=0.6,
                                     max_samples=0.25, n_jobs=-1, random_state=42).fit(X, rank_target)
    if name == "lgb_lambdarank":
        return lgb.LGBMRanker(objective="lambdarank", lambdarank_truncation_level=50, **COMMON).fit(
            X, tr["label_q"].to_numpy(), group=group_sizes(tr))
    if name == "lgb_xendcg":
        return lgb.LGBMRanker(objective="rank_xendcg", **COMMON).fit(X, tr["label_q"].to_numpy(), group=group_sizes(tr))
    if name == "xgb_pairwise":
        qid = tr["date"].rank(method="dense").astype(int).to_numpy()
        return xgb.XGBRanker(objective="rank:pairwise", n_estimators=200, learning_rate=0.05, max_depth=4, subsample=0.7,
                             colsample_bytree=0.7, reg_lambda=5.0, min_child_weight=50, tree_method="hist",
                             random_state=42).fit(X, tr["label_q"].to_numpy(), qid=qid)
    raise ValueError(name)


def predict_one(name, model, te):
    X = te[FEATURES].to_numpy()
    return model.predict_proba(X)[:, 1] if name == "logistic" else model.predict(X)


def rank_pct(df, arr):
    """Within-date percentile rank, centred at 0 (scale-free score)."""
    return pd.Series(arr, index=df.index).groupby(df["date"]).rank(pct=True).to_numpy() - 0.5


# ---------- OOF generation ----------
def make_oof(dev, names=LEARNERS, n_folds=N_FOLDS):
    oof = {n: np.full(len(dev), np.nan) for n in names}
    for k, (tr_d, va_d) in enumerate(purged_splits(dev["date"].to_numpy(), n_folds, EMBARGO), 1):
        tr = dev[dev["date"].isin(tr_d)]; vm = dev["date"].isin(va_d).to_numpy()
        for n in names:
            oof[n][vm] = predict_one(n, fit_one(n, tr), dev[vm])
        print(f"  OOF fold {k}/{n_folds} done  (train to {pd.Timestamp(tr_d[-1]).date()}, validate "
              f"{pd.Timestamp(va_d[0]).date()} -> {pd.Timestamp(va_d[-1]).date()})")
    return oof


def lift_vs(ic_a: pd.Series, ic_b: pd.Series, step=H):
    d = (ic_a - ic_b).dropna(); s = d.iloc[::step]
    t = s.mean() / (s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 3 else np.nan
    return float(d.mean()), float(t)


# ---------- main ----------
def main(df, out_dir="outputs", proc_dir="data/processed", model_dir="models", cal_end=CAL_END, n_folds=N_FOLDS, names=None):
    names = names or LEARNERS
    Path(out_dir).mkdir(exist_ok=True); Path(proc_dir).mkdir(parents=True, exist_ok=True); Path(model_dir).mkdir(exist_ok=True)
    df = prep(df)
    test_start = pd.Timestamp(cal_end) + pd.tseries.offsets.BDay(EMBARGO)
    dev, test = df[df["date"] <= pd.Timestamp(cal_end)].reset_index(drop=True), df[df["date"] > test_start].reset_index(drop=True)
    print(f"DEV  {dev['date'].min().date()} -> {dev['date'].max().date()} | {len(dev):,} rows\n"
          f"TEST {test['date'].min().date()} -> {test['date'].max().date()} | {len(test):,} rows\nLearners: {names}\n")

    # 1) OOF scores on DEV
    print("Generating out-of-fold scores (purged expanding window) ...")
    oof = make_oof(dev, names, n_folds)
    has = ~np.isnan(oof[names[0]])
    R_oof = np.column_stack([rank_pct(dev, oof[n]) for n in names]); R_oof[~has] = np.nan
    oof_ics = {n: ic_by_date(dev[has].assign(_s=oof[n][has]), "_s") for n in names}
    oof_tab = pd.DataFrame({n: ic_summary(ic) for n, ic in oof_ics.items()}).T[["mean_ic", "ic_ir", "hit", "n"]]
    print("\nOOF performance on DEV (this - NOT the test set - is used to choose the champion and the weights):")
    print(oof_tab.round(4).to_string())
    champion = oof_tab["mean_ic"].idxmax()
    w_ic = oof_tab["ic_ir"].clip(lower=0); w_ic = (w_ic / w_ic.sum()) if w_ic.sum() > 0 else pd.Series(1 / len(names), index=names)
    print(f"\nChampion single model by OOF IC: {champion}")
    print("IC-IR weights:", w_ic.round(3).to_dict())

    # 2) stacking meta-learner on OOF ranks only
    y_dev = dev["label"].to_numpy()
    meta = LogisticRegression(C=1.0, max_iter=1000).fit(R_oof[has], y_dev[has])
    coefs = pd.Series(meta.coef_[0], index=names)
    coefs.to_csv(Path(out_dir) / "day11_stack_coefs.csv", header=["coef"])
    print("\nStack meta-model coefficients (on within-date ranks; positive = learner helps):"); print(coefs.round(4).to_string())
    pd.concat([oof_tab, w_ic.rename("ic_weight"), coefs.rename("stack_coef")], axis=1).round(4).to_csv(Path(out_dir) / "day11_oof_ic.csv")

    # 3) refit every learner on ALL of DEV, score TEST
    print("\nFitting base learners on all DEV data and scoring TEST ...")
    models, test_scores = {}, {}
    for n in names:
        models[n] = fit_one(n, dev); test_scores[n] = predict_one(n, models[n], test); print(f"  fitted {n}")
    R_test = np.column_stack([rank_pct(test, test_scores[n]) for n in names])
    ens = {"ens_equal": R_test.mean(axis=1), "ens_icweighted": R_test @ w_ic.to_numpy(), "ens_stack": R_test @ meta.coef_[0]}

    # 4) evaluate on TEST
    rows, ics = [], {}
    for n in names:
        r, ic = evaluate(n, test, test_scores[n]); rows.append(r); ics[n] = ic
    for n, sc in ens.items():
        r, ic = evaluate(n, test, sc); rows.append(r); ics[n] = ic
    r, ic = evaluate("random (reference)", test, np.random.default_rng(0).normal(size=len(test))); rows.append(r); ics["random (reference)"] = ic
    tab = pd.DataFrame(rows)
    lifts = {n: lift_vs(ics[n], ics[champion]) for n in list(ens)}
    tab["lift_vs_champion_IC"] = [lifts.get(m, (np.nan, np.nan))[0] for m in tab["model"]]
    tab["lift_t_nonoverlap"] = [lifts.get(m, (np.nan, np.nan))[1] for m in tab["model"]]
    tab.round(4).to_csv(Path(out_dir) / "day11_ensemble_lift.csv", index=False)
    print(f"\nTEST results. Lift columns compare each ensemble with the champion single model ({champion}, chosen on OOF):")
    print(tab.round(4).to_string(index=False))
    best_single = tab[tab["model"].isin(names)].sort_values("mean_ic", ascending=False).iloc[0]
    print(f"\n(For information only) best single model on TEST: {best_single['model']} IC {best_single['mean_ic']:.4f}")

    # 5) rolling calibration of the stacked score
    s_dev = R_oof @ meta.coef_[0]; ok = has
    A = pd.concat([dev.loc[ok, ["date", "symbol", "label"]].assign(s=s_dev[ok]),
                   test[["date", "symbol", "label"]].assign(s=ens["ens_stack"])]).sort_values(["date", "symbol"]).reset_index(drop=True)
    dv, s, y = A["date"].to_numpy(), A["s"].to_numpy(float), A["label"].to_numpy()
    all_dates = np.sort(A["date"].unique()); test_dates = all_dates[all_dates > np.datetime64(test_start)]
    blocks = blocks_rolling(dv, all_dates, test_dates)
    _, slopes, p_used = block_probs(blocks, s, y, None, refit=True)
    m = (dv > np.datetime64(test_start)) & ~np.isnan(p_used)
    print(f"\nRolling Platt on the stacked score: mean slope {slopes.mean():+.3f} | negative-slope blocks {(slopes < 0).mean():.0%} | "
          f"TEST ECE {ece(p_used[m], y[m]):.4f} | corr(score, prob) {np.corrcoef(s[m], p_used[m])[0, 1]:+.3f} | "
          f"prob range {np.nanmin(p_used[m]):.3f}-{np.nanmax(p_used[m]):.3f}")

    # 6) charts + saved files
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for n, ic in ics.items():
        bold = n.startswith("ens_")
        ax[0].plot(ic.fillna(0).cumsum(), lw=2.3 if bold else 0.9, ls="--" if n.startswith("random") else "-", label=n)
    ax[0].set_title("Cumulative daily rank IC on TEST"); ax[0].legend(fontsize=7)
    t2 = tab.sort_values("mean_ic"); ax[1].barh(t2["model"], t2["mean_ic"], color=["tab:red" if x.startswith("ens_") else "tab:blue" for x in t2["model"]])
    ax[1].set_title("Mean rank IC on TEST (red = ensembles)")
    plt.tight_layout(); plt.savefig(Path(out_dir) / "day11_charts.png", dpi=130); plt.close()

    out = test[["date", "symbol", "sector", "fwd_ret", "rel_ret", "label", "label_q"]].copy()
    for n in names:
        out[n] = test_scores[n]
    for n, sc in ens.items():
        out[n] = sc
    out.to_parquet(Path(proc_dir) / "ensemble_scores_test.parquet", index=False)
    joblib.dump({"models": models, "meta": meta, "learners": names, "ic_weights": w_ic.to_dict(), "features": FEATURES},
                Path(model_dir) / "ensemble_bundle.joblib")
    print(f"\nSaved tables/charts to {out_dir}/, scores to {proc_dir}/ensemble_scores_test.parquet, models to {model_dir}/ensemble_bundle.joblib")


if __name__ == "__main__":
    d = pd.read_parquet("data/processed/labelled.parquet"); d["date"] = pd.to_datetime(d["date"])
    main(d)