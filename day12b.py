"""
Day 12b: ablation + robustness + cost sensitivity + CHAMPION-CHALLENGER decision.

Run from project root:   python day12b_robustness.py                  (about 30-50 min)
                         python day12b_robustness.py --skip-rolling --seeds 3     (faster check)
Needs: day4/5/6.py, day12a_hpo.py in the same folder, and the files day12a wrote in outputs/.
Optional inputs (skipped automatically if missing):
   data/processed/ensemble_scores_test.parquet (day11)      -> ensemble candidate
   data/raw/universe_nifty100.csv (stocks300.py backup)      -> universe-robustness test
   data/raw/prices.parquet + data/processed/features.parquet -> 63-day horizon test
Writes: outputs/day12_candidates.csv, day12_cost_sensitivity.csv, day12_robustness.csv, day12_champion_challenger.csv,
        day12_champion_decision.json, day12b_charts.png, models/lambdarank_v2.joblib

Design
  Everything is trained on DEV (<= 2021-12-31) and judged on the untouched TEST (2022-02 onward), except the rolling refit,
  which is walk-forward (every ~6 months it refits on all labels already KNOWN, 22-day gap).
  Candidates: default (INCUMBENT) | tuned | default_pruned | tuned_pruned | default_rolling | default_seedavg | ensemble_equal (day 11).
  Cost model: top-10% equal-weight portfolio rebalanced every 21 days; turnover = share of names replaced;
  net = gross active return - 2 x turnover x one-way cost (sell + buy).
  GATE (brief A11.8): a challenger replaces the incumbent only if it is better on rank IC, IC-IR, NDCG@10 AND net return
  (25 bps) AND the paired t-stat of the IC difference on non-overlapping dates is >= 2. Otherwise: KEEP INCUMBENT.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from day4 import ic_by_date, FEATURES, H, make_labels
from day5 import CAL_END, EMBARGO
from day6 import prep, evaluate
from day12a_hpo import fit_ranker, DEFAULT

COSTS = (0, 10, 25, 50, 100)
GATE_COST = 25
FAMILIES = {"momentum": ["mom_12_1", "mom_6_1", "mom_3m"], "reversal": ["ret_1m"],
            "risk": ["vol_63", "downvol_63", "dist_52w_high", "beta_126"], "liquidity": ["volchg", "amihud", "log_adv"]}


# ---------- helpers ----------
def ic_stats(ic, step=H):
    ic = ic.dropna(); s = ic.iloc[::step]
    return dict(mean_ic=float(ic.mean()), ic_ir=float(ic.mean() / (ic.std(ddof=1) + 1e-12)),
                t_nonoverlap=float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))) if len(s) > 3 else np.nan, hit=float((ic > 0).mean()))


def rank_pct(df, arr):
    return pd.Series(arr, index=df.index).groupby(df["date"]).rank(pct=True).to_numpy() - 0.5


def topn_backtest(te, score, rebal=H, top_frac=0.10, costs=COSTS):
    d = pd.DataFrame({"date": te["date"].to_numpy(), "symbol": te["symbol"].to_numpy(), "rel": te["rel_ret"].to_numpy(), "s": np.asarray(score, float)})
    dates = np.sort(d["date"].unique())[::rebal]; prev, rows = None, []
    for dt in dates:
        g = d[d["date"] == dt]; k = max(int(len(g) * top_frac), 5)
        names = set(g.nlargest(k, "s")["symbol"])
        rows.append((dt, g[g["symbol"].isin(names)]["rel"].mean(), np.nan if prev is None else 1 - len(names & prev) / k)); prev = names
    r = pd.DataFrame(rows, columns=["date", "gross", "turnover"]).iloc[1:]      # drop the initial build-up
    out = {"gross_per_rebal": r["gross"].mean(), "turnover": r["turnover"].mean(), "n_rebal": len(r)}
    for c in costs:
        net = r["gross"] - 2 * r["turnover"] * c / 1e4
        out[f"net_{c}"] = net.mean(); out[f"net_ann_{c}"] = net.mean() * 252 / rebal
        out[f"net_t_{c}"] = net.mean() / (net.std(ddof=1) / np.sqrt(len(net))) if len(net) > 3 else np.nan
    return out


def candidate(name, te, score):
    res, ic = evaluate(name, te, score)
    return {**res, **topn_backtest(te, score)}, ic


def rolling_scores(df, test, params, feats, chunk=126, seed=42):
    all_dates = np.sort(df["date"].unique()); i_first = int((pd.DatetimeIndex(all_dates) < test["date"].min()).sum())   # dtype-safe
    sc = np.full(len(test), np.nan)
    for i0 in range(i_first, len(all_dates), chunk):
        tr = df[df["date"] <= all_dates[max(i0 - 22, 0)]]                         # only labels already known
        m = fit_ranker(tr, params, feats, seed)
        idx = test["date"].isin(all_dates[i0:i0 + chunk]).to_numpy()
        if idx.any():
            sc[idx] = m.predict(test.loc[idx, feats].to_numpy())
        print(f"  rolling refit {i0 - i_first + 1}..: trained on {len(tr):,} rows up to {pd.Timestamp(tr['date'].max()).date()}")
    return sc


def rebase_labels(sub):
    sub = sub.copy(); g = sub.groupby("date")["fwd_ret"]
    sub["rel_ret"] = sub["fwd_ret"] - g.transform("median"); sub["label"] = (sub["rel_ret"] > 0).astype(int)
    sub["label_q"] = np.minimum(np.ceil(g.rank(pct=True) * 5) - 1, 4).astype(int)
    return sub


def gate_row(name, row, ic, inc_row, inc_ic):
    d = (ic - inc_ic).dropna(); s = d.iloc[::H]
    t = float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))) if len(s) > 3 else np.nan
    checks = {"IC": row["mean_ic"] > inc_row["mean_ic"], "IC_IR": row["ic_ir"] > inc_row["ic_ir"],
              "NDCG@10": row["ndcg@10"] > inc_row["ndcg@10"], f"net_{GATE_COST}bps": row[f"net_{GATE_COST}"] > inc_row[f"net_{GATE_COST}"]}
    ok = all(checks.values()) and (t == t) and t >= 2
    return {"challenger": name, "delta_IC": row["mean_ic"] - inc_row["mean_ic"], "paired_t_IC": t,
            **{f"better_{k}": bool(v) for k, v in checks.items()}, "decision": "PROMOTE" if ok else "KEEP INCUMBENT"}


# ---------- main ----------
def main(df, prices=None, feats_df=None, nifty100=None, ensemble=None, out_dir="outputs", model_dir="models", cal_end=CAL_END,
         n_seeds=5, rolling=True, chunk=126):
    out, mdir = Path(out_dir), Path(model_dir); out.mkdir(exist_ok=True); mdir.mkdir(exist_ok=True)
    best = json.load(open(out / "day12_best_params.json"))["best_params"] if (out / "day12_best_params.json").exists() else DEFAULT
    sel = json.load(open(out / "day12_selected_features.json"))["features"] if (out / "day12_selected_features.json").exists() else FEATURES
    df = prep(df); cal_ts = pd.Timestamp(cal_end); test_start = cal_ts + pd.tseries.offsets.BDay(EMBARGO)
    dev, test = df[df["date"] <= cal_ts].reset_index(drop=True), df[df["date"] > test_start].reset_index(drop=True)
    if ensemble is not None:
        test = test.merge(ensemble[["date", "symbol", "ens_equal"]], on=["date", "symbol"], how="left")
        bad = test["ens_equal"].isna().sum()
        if bad:
            print(f"(dropping {bad} test rows that the day-11 ensemble file does not contain)"); test = test.dropna(subset=["ens_equal"]).reset_index(drop=True)
    print(f"DEV {dev['date'].min().date()} -> {dev['date'].max().date()} ({len(dev):,} rows) | TEST {test['date'].min().date()} -> {test['date'].max().date()} ({len(test):,} rows)")
    print(f"tuned params: {best}\nselected features ({len(sel)}): {sel}\n")

    configs = {"default": (DEFAULT, FEATURES), "tuned": (best, FEATURES), "default_pruned": (DEFAULT, sel), "tuned_pruned": (best, sel)}
    models, scores = {}, {}
    for n, (p, f) in configs.items():
        models[n] = fit_ranker(dev, p, f, 42); scores[n] = models[n].predict(test[f].to_numpy()); print(f"  fitted {n}")
    if rolling:
        print("Walk-forward refit (default settings):"); scores["default_rolling"] = rolling_scores(df, test, DEFAULT, FEATURES, chunk)
    seed_ics, seed_scores = {}, []
    for s in range(1, n_seeds + 1):
        sc = fit_ranker(dev, DEFAULT, FEATURES, s).predict(test[FEATURES].to_numpy()); seed_scores.append(rank_pct(test, sc))
        seed_ics[s] = ic_by_date(test.assign(_s=sc), "_s"); print(f"  seed {s} fitted")
    scores["default_seedavg"] = np.mean(seed_scores, axis=0)
    if ensemble is not None:
        scores["ensemble_equal_day11"] = test["ens_equal"].to_numpy()

    # ---- candidates, costs ----
    rows, ics = [], {}
    for n, sc in scores.items():
        r, ic = candidate(n, test, sc); rows.append(r); ics[n] = ic
    r, ic = candidate("random (reference)", test, np.random.default_rng(0).normal(size=len(test))); rows.append(r); ics["random (reference)"] = ic
    cand = pd.DataFrame(rows); cand.round(4).to_csv(out / "day12_candidates.csv", index=False)
    show = ["model", "mean_ic", "ic_ir", "t_nonoverlap", "hit", "ndcg@10", "ndcg@20", "decile_spread", "turnover", "gross_per_rebal", f"net_{GATE_COST}"]
    print("\nTEST results for every candidate (incumbent = 'default'):"); print(cand[show].round(4).to_string(index=False))
    cost_cols = ["model", "turnover"] + [f"net_ann_{c}" for c in COSTS]
    cand[cost_cols].round(4).to_csv(out / "day12_cost_sensitivity.csv", index=False)
    print("\nCOST SENSITIVITY - top-decile active return vs median stock, annualised, after costs (one-way cost in bps):")
    print(cand[cost_cols].rename(columns={f"net_ann_{c}": f"{c}bps" for c in COSTS}).round(4).to_string(index=False))

    # ---- robustness ----
    rob = []
    si = pd.DataFrame({s: ic_stats(ic) for s, ic in seed_ics.items()}).T
    print(f"\nSEEDS (default settings, {n_seeds} seeds): IC mean {si['mean_ic'].mean():.4f}, std across seeds {si['mean_ic'].std():.4f}, range {si['mean_ic'].min():.4f} to {si['mean_ic'].max():.4f}")
    for s, r in si.iterrows():
        rob.append(dict(test="seed", setting=f"seed {s}", **r.to_dict()))
    base_ic = ic_stats(ics["default"])["mean_ic"]
    print("\nABLATION (drop one feature family, default settings, TEST) - diagnostic, not used for selection:")
    for fam, cols in FAMILIES.items():
        keep = [c for c in FEATURES if c not in cols]
        sc = fit_ranker(dev, DEFAULT, keep, 42).predict(test[keep].to_numpy()); st = ic_stats(ic_by_date(test.assign(_s=sc), "_s"))
        rob.append(dict(test="ablation", setting=f"drop {fam}", delta_ic_vs_full=st["mean_ic"] - base_ic, **st))
        print(f"  drop {fam:10s}: IC {st['mean_ic']:+.4f} (change {st['mean_ic'] - base_ic:+.4f}), t {st['t_nonoverlap']:.2f}")
    if nifty100:
        sc_full = pd.Series(scores["default"], index=test.index)
        inn = test["symbol"].isin(nifty100); a = ic_stats(ic_by_date(test[inn].assign(_s=sc_full[inn]), "_s")); b = ic_stats(ic_by_date(test[~inn].assign(_s=sc_full[~inn]), "_s"))
        sub = df[df["symbol"].isin(nifty100)]; sub = sub[sub.groupby("date")["symbol"].transform("size") >= 30]; sub = rebase_labels(sub)
        d_s, t_s = sub[sub["date"] <= cal_ts].reset_index(drop=True), sub[sub["date"] > test_start].reset_index(drop=True)
        sc = fit_ranker(d_s, DEFAULT, FEATURES, 42).predict(t_s[FEATURES].to_numpy()); c = ic_stats(ic_by_date(t_s.assign(_s=sc), "_s"))
        print(f"\nUNIVERSE: full-universe model scored on Nifty-100 names IC {a['mean_ic']:+.4f} | on the other names {b['mean_ic']:+.4f} | model retrained on Nifty-100 only {c['mean_ic']:+.4f}")
        rob += [dict(test="universe", setting="big model on Nifty100 names", **a), dict(test="universe", setting="big model on other names", **b),
                dict(test="universe", setting="retrained on Nifty100 only", **c)]
    else:
        print("\nUNIVERSE test skipped (no data/raw/universe_nifty100.csv).")
    if prices is not None and feats_df is not None:
        d63 = prep(make_labels(prices, feats_df, h=63)); dv, tv = d63[d63["date"] <= cal_ts], d63[d63["date"] > cal_ts + pd.tseries.offsets.BDay(63)].reset_index(drop=True)
        sc = fit_ranker(dv.reset_index(drop=True), DEFAULT, FEATURES, 42).predict(tv[FEATURES].to_numpy())
        h63 = ic_stats(ic_by_date(tv.assign(_s=sc), "_s"), step=63)
        print(f"\nHORIZON: model trained on 63-day labels, judged on 63-day forward returns: IC {h63['mean_ic']:+.4f}, IC-IR {h63['ic_ir']:.3f}, t (non-overlapping) {h63['t_nonoverlap']:.2f}")
        rob.append(dict(test="horizon", setting="63-day labels", **h63))
    pd.DataFrame(rob).round(4).to_csv(out / "day12_robustness.csv", index=False)

    # ---- champion-challenger gate ----
    inc_row = cand[cand["model"] == "default"].iloc[0]; inc_ic = ics["default"]
    gates = pd.DataFrame([gate_row(n, cand[cand["model"] == n].iloc[0], ics[n], inc_row, inc_ic) for n in scores if n != "default"])
    gates.round(4).to_csv(out / "day12_champion_challenger.csv", index=False)
    print(f"\nCHAMPION-CHALLENGER GATE vs incumbent 'default' (needs: better IC, IC-IR, NDCG@10, net@{GATE_COST}bps AND paired t >= 2):")
    print(gates.round(4).to_string(index=False))
    winners = gates[gates["decision"] == "PROMOTE"]
    champ = winners.sort_values("delta_IC", ascending=False)["challenger"].iloc[0] if len(winners) else "default"
    static = champ if champ in models else None
    use = static or ("tuned_pruned" if champ == "default_pruned" else "default")
    p_use, f_use = configs[use]
    print(f"\nDECISION: {'PROMOTE ' + champ if len(winners) else 'KEEP INCUMBENT (no challenger passed the gate)'}")
    if champ != "default" and static is None:
        print(f"  '{champ}' is a procedure (rolling refit / seed-average / ensemble), not a single model; the saved v2 model is the static '{use}' config and the procedure goes into the documented refit policy.")
    joblib.dump({"model": models[use], "features": f_use, "params": p_use, "trained_through": cal_end, "champion": champ}, mdir / "lambdarank_v2.joblib")
    json.dump({"decision": "PROMOTE" if len(winners) else "KEEP INCUMBENT", "champion": champ, "incumbent": "default",
               "gate_rule": "better IC, IC-IR, NDCG@10 and net return at 25bps AND paired t(IC difference, non-overlapping) >= 2",
               "saved_model": f"{mdir}/lambdarank_v2.joblib ({use})", "note": "TEST used once for the gate; no re-tuning on TEST results"},
              open(out / "day12_champion_decision.json", "w"), indent=2)

    # ---- charts ----
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    for n, ic in ics.items():
        ax[0, 0].plot(ic.fillna(0).cumsum(), lw=2.2 if n == "default" else 0.9, ls="--" if n.startswith("random") else "-", label=n)
    ax[0, 0].set_title("Cumulative daily rank IC on TEST"); ax[0, 0].legend(fontsize=7)
    for _, r in cand.iterrows():
        ax[0, 1].plot(COSTS, [r[f"net_ann_{c}"] for c in COSTS], marker="o", ms=3, label=r["model"])
    ax[0, 1].axhline(0, color="k", lw=0.6); ax[0, 1].set_xlabel("one-way cost (bps)"); ax[0, 1].set_title("Net annualised active return of top decile"); ax[0, 1].legend(fontsize=6)
    ab = pd.DataFrame([r for r in rob if r["test"] == "ablation"])
    if len(ab):
        ax[1, 0].barh(ab["setting"], ab["delta_ic_vs_full"]); ax[1, 0].set_title("Change in IC when a feature family is removed (<0 = it helped)")
    ax[1, 1].bar(si.index.astype(str), si["mean_ic"]); ax[1, 1].set_title("Rank IC by random seed (same settings)")
    plt.tight_layout(); plt.savefig(out / "day12b_charts.png", dpi=130); plt.close()
    print(f"\nSaved tables/charts to {out_dir}/ and the v2 model to {model_dir}/lambdarank_v2.joblib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--skip-rolling", action="store_true"); ap.add_argument("--seeds", type=int, default=5); a = ap.parse_args()
    df = pd.read_parquet("data/processed/labelled.parquet"); df["date"] = pd.to_datetime(df["date"])
    prices = feats = ens = n100 = None
    try:
        prices = pd.read_parquet("data/raw/prices.parquet"); prices["date"] = pd.to_datetime(prices["date"])
        feats = pd.read_parquet("data/processed/features.parquet"); feats["date"] = pd.to_datetime(feats["date"])
    except Exception as e:
        print("63-day horizon test skipped:", e)
    if Path("data/processed/ensemble_scores_test.parquet").exists():
        ens = pd.read_parquet("data/processed/ensemble_scores_test.parquet"); ens["date"] = pd.to_datetime(ens["date"])
    if Path("data/raw/universe_nifty100.csv").exists():
        n100 = set(pd.read_csv("data/raw/universe_nifty100.csv")["symbol"].astype(str))
    main(df, prices, feats, n100, ens, n_seeds=a.seeds, rolling=not a.skip_rolling)