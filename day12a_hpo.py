"""
Day 12a: hyper-parameter optimisation (Optuna) + feature-stability selection for the lambdarank engine.

Run from project root:   python day12a_hpo.py              (about 20-40 min)
                         python day12a_hpo.py --trials 30 --stride 2     (more thorough, slower)
Needs: pip install optuna   (mlflow is optional: if installed, every trial is also logged to ./mlruns)
Reads : data/processed/labelled.parquet           (needs day4.py, day5.py, day6.py in the same folder)
Writes: outputs/day12_hpo_trials.csv, day12_best_params.json, day12_feature_stability.csv,
        day12_selected_features.json, day12a_charts.png

Design (write this in the report)
  * Objective = MEAN OUT-OF-SAMPLE RANK IC over 5 purged, embargoed, expanding-window folds on DEV (<= 2021-12-31).
    TEST (2022+) is never touched here.
  * For speed, tuning trains/validates on every `stride`-th date (daily rows overlap heavily, so little is lost).
  * The DEFAULT parameters are enqueued as trial 0, so "tuned vs default" is measured under identical conditions.
  * MedianPruner stops clearly bad trials after a fold. TPE sampler, seed fixed -> reproducible.
  * Winner's-curse warning: the best trial's CV score is optimistically biased. Only the untouched TEST (Day 12b) tells the truth.
  * Feature stability: for each fold, gain-importance and mean |SHAP-style contribution| (LightGBM TreeSHAP) are computed;
    a feature is DROPPED only if it is BOTH weaker than the median feature AND less rank-stable than the median feature.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna

from day4 import ic_by_date, FEATURES
from day5 import CAL_END, EMBARGO
from day6 import prep, group_sizes, purged_splits

try:
    import mlflow
    HAVE_MLFLOW = True
except Exception:
    HAVE_MLFLOW = False

DEFAULT = dict(learning_rate=0.03, num_leaves=15, min_child_samples=300, colsample_bytree=0.7,
               subsample=0.7, reg_lambda=5.0, n_estimators=200)


def fit_ranker(tr, params, features, seed=42):
    return lgb.LGBMRanker(objective="lambdarank", lambdarank_truncation_level=50, subsample_freq=1,
                          random_state=seed, verbose=-1, **params).fit(
        tr[features].to_numpy(), tr["label_q"].to_numpy(), group=group_sizes(tr))


def make_folds(dev, n_folds=5, stride=1):
    return [(tr[::stride], va[::stride]) for tr, va in purged_splits(dev["date"].to_numpy(), n_folds, EMBARGO)]


def fold_ics(dev, folds, params, features, seed=42):
    out = []
    for tr_d, va_d in folds:
        tr, va = dev[dev["date"].isin(tr_d)], dev[dev["date"].isin(va_d)]
        m = fit_ranker(tr, params, features, seed)
        out.append(float(ic_by_date(va.assign(_s=m.predict(va[features].to_numpy())), "_s").mean()))
    return out


def objective(trial, dev, folds, features, seed):
    p = dict(learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
             num_leaves=trial.suggest_int("num_leaves", 7, 63),
             min_child_samples=trial.suggest_int("min_child_samples", 100, 1500, log=True),
             colsample_bytree=trial.suggest_float("colsample_bytree", 0.4, 1.0),
             subsample=trial.suggest_float("subsample", 0.4, 1.0),
             reg_lambda=trial.suggest_float("reg_lambda", 0.1, 50.0, log=True),
             n_estimators=trial.suggest_int("n_estimators", 80, 400, step=40))
    ics = []
    for k, (tr_d, va_d) in enumerate(folds):
        tr, va = dev[dev["date"].isin(tr_d)], dev[dev["date"].isin(va_d)]
        m = fit_ranker(tr, p, features, seed)
        ics.append(float(ic_by_date(va.assign(_s=m.predict(va[features].to_numpy())), "_s").mean()))
        trial.report(float(np.mean(ics)), k)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return float(np.mean(ics))


def feature_stability(dev, params, folds, features, seed=42):
    gain, shap_, ic1 = {}, {}, {}
    for k, (tr_d, va_d) in enumerate(folds, 1):
        tr, va = dev[dev["date"].isin(tr_d)], dev[dev["date"].isin(va_d)]
        m = fit_ranker(tr, params, features, seed)
        g = m.booster_.feature_importance("gain"); gain[k] = g / g.sum()
        samp = va.sample(min(15000, len(va)), random_state=0)
        c = np.abs(m.booster_.predict(samp[features].to_numpy(), pred_contrib=True)[:, :-1]).mean(axis=0); shap_[k] = c / c.sum()
        ic1[k] = [ic_by_date(va.assign(_s=va[f]), "_s").mean() for f in features]
        print(f"  stability fold {k}/{len(folds)} done")
    G, S, I = (pd.DataFrame(d, index=features) for d in (gain, shap_, ic1))
    ranks = S.rank(ascending=False)
    t = pd.DataFrame({"gain_share_mean": G.mean(axis=1), "shap_share_mean": S.mean(axis=1), "shap_share_std": S.std(axis=1),
                      "rank_mean": ranks.mean(axis=1), "rank_std": ranks.std(axis=1),
                      "single_feature_ic_mean": I.mean(axis=1), "ic_positive_folds": (I > 0).mean(axis=1)})
    t["ic_sign_consistent"] = (t["ic_positive_folds"] == 0) | (t["ic_positive_folds"] == 1)
    weak = t["shap_share_mean"] < t["shap_share_mean"].median()
    unstable = t["rank_std"] > t["rank_std"].median()
    t["drop"] = weak & unstable
    return t.sort_values("shap_share_mean", ascending=False)


def log_trials(study, out_dir):
    rows = [dict(trial=t.number, state=t.state.name, cv_mean_ic=t.value, folds_completed=len(t.intermediate_values), **t.params)
            for t in study.trials]
    df = pd.DataFrame(rows); df.to_csv(Path(out_dir) / "day12_hpo_trials.csv", index=False)
    if HAVE_MLFLOW:
        try:
            mlflow.set_tracking_uri("file:./mlruns"); mlflow.set_experiment("day12_lambdarank_hpo")
            for t in study.trials:
                with mlflow.start_run(run_name=f"trial_{t.number}"):
                    mlflow.log_params(t.params); mlflow.set_tag("state", t.state.name)
                    last = list(t.intermediate_values.values())[-1] if t.intermediate_values else np.nan
                    mlflow.log_metric("cv_mean_ic", t.value if t.value is not None else last)
            print(f"All {len(study.trials)} trials logged to MLflow (./mlruns). View with: mlflow ui")
        except Exception as e:
            print("MLflow logging skipped:", e)
    else:
        print("(mlflow not installed: trials saved to CSV only. pip install mlflow to also log them there)")
    return df


def run(df, n_trials=20, stride=3, n_folds=5, seed=42, out_dir="outputs", cal_end=CAL_END):
    Path(out_dir).mkdir(exist_ok=True)
    df = prep(df)
    dev = df[df["date"] <= pd.Timestamp(cal_end)].reset_index(drop=True)
    print(f"DEV {dev['date'].min().date()} -> {dev['date'].max().date()} | {len(dev):,} rows | tuning on every {stride}-th date, {n_folds} folds, {n_trials} trials\n")
    folds_tune, folds_full = make_folds(dev, n_folds, stride), make_folds(dev, n_folds, 1)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=4, n_warmup_steps=1))
    study.enqueue_trial(DEFAULT)                                       # trial 0 = the default settings
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    t0 = time.time()

    def cb(st, tr):
        best = st.best_value if any(x.value is not None for x in st.trials) else float("nan")
        print(f"  trial {tr.number:2d} {tr.state.name:9s} cv_ic={tr.value if tr.value is not None else float('nan'):+.4f} | best so far {best:+.4f} | {time.time() - t0:.0f}s")
    study.optimize(lambda t: objective(t, dev, folds_tune, FEATURES, seed), n_trials=n_trials, callbacks=[cb])
    trials = log_trials(study, out_dir)
    best = {k: (int(v) if k in ("num_leaves", "min_child_samples", "n_estimators") else float(v)) for k, v in study.best_params.items()}
    done = trials[trials["state"] == "COMPLETE"]["cv_mean_ic"]
    print(f"\nBest trial #{study.best_trial.number}: cv_ic {study.best_value:+.4f} | default (trial 0): {trials.loc[0, 'cv_mean_ic']:+.4f} | "
          f"median of completed trials {done.median():+.4f}")
    print("Best params:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in best.items()})
    try:
        imp = optuna.importance.get_param_importances(study)
        print("Which settings mattered (Optuna importance):", {k: round(v, 2) for k, v in imp.items()})
    except Exception:
        imp = {}

    print("\nFull-date purged CV (all dates, same 5 folds) - tuned vs default; optimistic because these folds guided the search:")
    d_ic, b_ic = fold_ics(dev, folds_full, DEFAULT, FEATURES, seed), fold_ics(dev, folds_full, best, FEATURES, seed)
    diff = np.array(b_ic) - np.array(d_ic)
    print(pd.DataFrame({"default": d_ic, "tuned": b_ic, "diff": diff}, index=[f"fold {i}" for i in range(1, len(d_ic) + 1)]).round(4).to_string())
    se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan
    print(f"mean IC default {np.mean(d_ic):+.4f} | tuned {np.mean(b_ic):+.4f} | lift {diff.mean():+.4f} (standard error {se:.4f}, lift/SE = {diff.mean() / se:.2f}; below ~2 means the gain is within noise)")

    print("\nFeature stability across folds (tuned params):")
    stab = feature_stability(dev, best, folds_full, FEATURES, seed)
    stab.round(4).to_csv(Path(out_dir) / "day12_feature_stability.csv")
    print(stab[["shap_share_mean", "rank_mean", "rank_std", "single_feature_ic_mean", "ic_positive_folds", "drop"]].round(3).to_string())
    selected = [f for f in FEATURES if not stab.loc[f, "drop"]]
    dropped = [f for f in FEATURES if stab.loc[f, "drop"]]
    p_ic = fold_ics(dev, folds_full, best, selected, seed)
    print(f"\nDropped as weak AND unstable: {dropped or 'none'} | kept {len(selected)}")
    print(f"CV mean IC with all features {np.mean(b_ic):+.4f} vs selected features {np.mean(p_ic):+.4f}")

    json.dump({"best_params": best, "default_params": DEFAULT, "cv_ic_tuned": float(np.mean(b_ic)), "cv_ic_default": float(np.mean(d_ic)),
               "lift_over_se": float(diff.mean() / se) if se == se else None, "stride": stride, "n_trials": n_trials, "seed": seed},
              open(Path(out_dir) / "day12_best_params.json", "w"), indent=2)
    json.dump({"features": selected, "dropped": dropped, "cv_ic_all": float(np.mean(b_ic)), "cv_ic_selected": float(np.mean(p_ic))},
              open(Path(out_dir) / "day12_selected_features.json", "w"), indent=2)

    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    c = trials[trials["state"] == "COMPLETE"]
    ax[0].scatter(c["trial"], c["cv_mean_ic"], label="completed"); ax[0].plot(c["trial"], c["cv_mean_ic"].cummax(), color="r", label="best so far")
    ax[0].set_title("Optuna: CV mean IC per trial"); ax[0].legend()
    if imp:
        ax[1].barh(list(imp.keys())[::-1], list(imp.values())[::-1]); ax[1].set_title("Parameter importance")
    s2 = stab.sort_values("shap_share_mean")
    ax[2].barh(s2.index, s2["shap_share_mean"], xerr=s2["shap_share_std"], color=["tab:red" if d else "tab:blue" for d in s2["drop"]])
    ax[2].set_title("Feature importance across folds (red = dropped)")
    plt.tight_layout(); plt.savefig(Path(out_dir) / "day12a_charts.png", dpi=130); plt.close()
    print(f"\nSaved to {out_dir}/: day12_hpo_trials.csv, day12_best_params.json, day12_feature_stability.csv, day12_selected_features.json, day12a_charts.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=20); ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=42); a = ap.parse_args()
    d = pd.read_parquet("data/processed/labelled.parquet"); d["date"] = pd.to_datetime(d["date"])
    run(d, a.trials, a.stride, a.folds, a.seed)