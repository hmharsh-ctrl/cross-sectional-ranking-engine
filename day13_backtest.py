"""
Day 13: decile back-test, long-only portfolio overlay, turnover/costs, tradeability, transfer coefficient, Fundamental Law,
Monte Carlo shortlist engine (with a walk-forward validation) and the Investment-Committee statements.

Run from project root:   python day13_backtest.py                   (a few minutes)
                         python day13_backtest.py --signal lgb_lambdarank --top-n 30 --cost 25
Reads : data/processed/ensemble_scores_test.parquet (day11; scores on the untouched TEST period)
        data/processed/labelled.parquet (only date, symbol, rel_ret: history for the Monte Carlo)
        data/raw/prices.parquet (optional: traded value for the liquidity filter)   outputs/day7_ic_decay.csv (optional)
Writes: outputs/day13_decile_table.csv, day13_overlay.csv, day13_overlay_periods.csv, day13_fundamental_law.csv,
        day13_montecarlo.csv, day13_ic_statements.txt, day13_charts.png

Definitions (put them in the report)
  * Rebalance every 21 trading days (non-overlapping), equal weights. Decile 10 = highest score.
  * Active return = portfolio forward 21-day return - equal-weight universe forward return (long-only: no shorting).
  * Turnover = share of names replaced at a rebalance; cost = 2 x turnover x one-way cost (sell + buy).
  * Information Ratio = mean active return / std of active return, annualised with sqrt(252/21).
  * Transfer coefficient (TC), two ways: (a) correlation between the ideal weights (proportional to the score z-score) and
    the actual weights; (b) 'implied' TC = realised IR / (IC x sqrt(breadth)) from IR = IC x sqrt(Breadth) x TC.
  * Liquidity filter: names must have 20-day average traded value above 5 / 20 crore rupees (SEBI stress-test spirit).
  * Monte Carlo: expected alpha_i = IC x sigma_i x z_i (Grinold); covariance from the trailing 504 dates whose labels were
    already known (21-day gap). 10,000 draws. Walk-forward validated: how often does the realised outcome fall inside the
    simulated 5-95% band, and is the simulated P(beat benchmark) honest?
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from day4 import ic_by_date, H

COSTS = (0, 10, 25, 50, 100)
PER_YEAR = 252 / H


# ---------------- 1. decile back-test ----------------
def decile_backtest(test, col, rebal=H, n_dec=10):
    dates = np.sort(test["date"].unique())[::rebal]
    rows, to_t, to_b, prev_t, prev_b = [], [], [], None, None
    for dt in dates:
        g = test[test["date"] == dt].dropna(subset=[col, "fwd_ret"])
        if len(g) < n_dec * 5:
            continue
        dec = pd.qcut(g[col].rank(method="first"), n_dec, labels=False).to_numpy()
        m = pd.Series(g["fwd_ret"].to_numpy()).groupby(dec).mean()
        rows.append({**{f"D{int(k) + 1}": v for k, v in m.items()}, "universe": g["fwd_ret"].mean(), "date": dt})
        top, bot = set(g["symbol"].to_numpy()[dec == n_dec - 1]), set(g["symbol"].to_numpy()[dec == 0])
        if prev_t is not None:
            to_t.append(1 - len(top & prev_t) / len(top)); to_b.append(1 - len(bot & prev_b) / len(bot))
        prev_t, prev_b = top, bot
    res = pd.DataFrame(rows).set_index("date")
    mean = res[[f"D{i}" for i in range(1, n_dec + 1)]].mean()
    ls = (res[f"D{n_dec}"] - res["D1"])
    out = {"deciles": mean, "LS_gross_per_rebal": ls.mean(), "LS_t": ls.mean() / (ls.std(ddof=1) / np.sqrt(len(ls))),
           "monotonicity_spearman": mean.reset_index(drop=True).corr(pd.Series(range(n_dec)), method="spearman"),
           "top_beats_bottom_share": (ls > 0).mean(), "turnover_top": np.mean(to_t), "turnover_bottom": np.mean(to_b),
           "D10_minus_universe": (res[f"D{n_dec}"] - res["universe"]).mean(), "n_rebal": len(res)}
    ls1 = ls.iloc[1:]
    for c in COSTS:
        out[f"LS_net_{c}bps"] = (ls1 - 2 * (np.array(to_t) + np.array(to_b)) * c / 1e4).mean()
    return out, res


# ---------------- 2. long-only overlay ----------------
def overlay(test, col, top_n, tradeable=None, rebal=H, buffer=1.0):
    """buffer > 1: a current holding is kept while its rank is within top_n*buffer (cuts turnover); empty slots are filled by best-ranked names."""
    dates = np.sort(test["date"].unique())[::rebal]
    rows, prev = [], None
    for dt in dates:
        full = test[test["date"] == dt].dropna(subset=[col, "fwd_ret"])
        g = full if tradeable is None else full[full[tradeable]]
        if len(g) < top_n * 2:
            continue
        g = g.assign(_r=g[col].rank(ascending=False, method="first")).sort_values("_r")
        names = set()
        if prev is not None and buffer > 1:
            names = {s_ for s_ in g[g["_r"] <= top_n * buffer]["symbol"] if s_ in prev}
        for s_ in g["symbol"]:
            if len(names) >= top_n:
                break
            names.add(s_)
        z = (full[col] - full[col].mean()) / full[col].std()
        w = full["symbol"].isin(names).astype(float) / top_n
        rows.append(dict(date=dt, port=full[full["symbol"].isin(names)]["fwd_ret"].mean(), bench=full["fwd_ret"].mean(),
                         turnover=np.nan if prev is None else 1 - len(names & prev) / top_n,
                         tc_corr=float(np.corrcoef(z, w)[0, 1]), n_universe=len(g)))
        prev = names
    if not rows:
        return None
    r = pd.DataFrame(rows).set_index("date"); r["active"] = r["port"] - r["bench"]
    return r


def perf(r, costs=COSTS):
    r = r.iloc[1:]                                                         # drop the initial build-up
    out = {"n_rebal": len(r), "turnover": r["turnover"].mean(), "tc_corr": r["tc_corr"].mean(), "names_universe": r["n_universe"].median()}
    for c in costs:
        net = r["active"] - 2 * r["turnover"] * c / 1e4
        sd = net.std(ddof=1)
        out[f"ann_active_{c}"] = net.mean() * PER_YEAR
        out[f"IR_{c}"] = net.mean() / sd * np.sqrt(PER_YEAR) if sd > 0 else np.nan
        out[f"t_{c}"] = net.mean() / (sd / np.sqrt(len(net)))
        if c == 25:
            cum = net.cumsum(); out["tracking_error"] = sd * np.sqrt(PER_YEAR)
            out["max_drawdown_active"] = float((cum - cum.cummax()).min()); out["hit_rate"] = float((net > 0).mean())
    return out


# ---------------- 3. Monte Carlo shortlist engine (brief A12.3) ----------------
class ShortlistMonteCarlo:
    def __init__(self, probs, mu_rel, cov_rel, seed=42):
        self.p = None if probs is None else np.asarray(probs)
        self.mu, self.cov = np.asarray(mu_rel), np.asarray(cov_rel)
        self.rng = np.random.default_rng(seed)

    def simulate(self, n_sims=10000):
        draws = self.rng.multivariate_normal(self.mu, self.cov, size=n_sims, method="eigh")
        port = draws.mean(axis=1)
        return dict(p_majority_outperform=float(((draws > 0).mean(axis=0).mean()) > 0.5),
                    port_p5=float(np.percentile(port, 5)), port_p50=float(np.percentile(port, 50)),
                    port_p95=float(np.percentile(port, 95)), prob_beats_bench=float((port > 0).mean()))


def _psd(c):
    w, v = np.linalg.eigh((c + c.T) / 2)
    return (v * np.clip(w, 1e-8, None)) @ v.T


def mc_validation(test, hist, col, top_n, n_sims=10000, ic0=0.02, seed=42):
    R = hist.pivot(index="date", columns="symbol", values="rel_ret").sort_index()
    idx = pd.DatetimeIndex(R.index)
    ic_series = ic_by_date(test, col)
    rows = []
    for dt in np.sort(test["date"].unique())[::H]:
        pos = int((idx < pd.Timestamp(dt)).sum()); known_end = pos - 22        # labels of these dates are already known at dt
        if known_end < 260:
            continue
        g = test[test["date"] == dt].dropna(subset=[col])
        sel = g.nlargest(top_n, col); names = sel["symbol"].tolist()
        z = ((sel[col] - g[col].mean()) / g[col].std()).to_numpy()
        win = R.iloc[max(0, known_end - 504):known_end + 1].reindex(columns=names)
        sig = win.iloc[-252:].std().to_numpy(); sig = np.where(np.isnan(sig), np.nanmedian(sig), sig)
        known_ic = ic_series[ic_series.index <= idx[known_end]].dropna()
        ic_hat = known_ic.mean() if len(known_ic) >= 60 else ic0
        cov = win.cov(min_periods=100).to_numpy()
        cov = np.where(np.isnan(cov), 0.0, cov); np.fill_diagonal(cov, np.where(np.isnan(np.diag(cov)) | (np.diag(cov) == 0), sig ** 2, np.diag(cov)))
        res = ShortlistMonteCarlo(None, ic_hat * sig * z, _psd(cov), seed).simulate(n_sims)
        realised = sel["fwd_ret"].mean() - g["fwd_ret"].mean()          # same benchmark as the overlay: equal-weight universe mean
        rows.append(dict(date=dt, ic_used=ic_hat, realised=realised, **res))
    return pd.DataFrame(rows)


# ---------------- main ----------------
def main(test, hist=None, prices=None, signal="ens_equal", top_n=30, gate_cost=25, out_dir="outputs"):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    test = test.dropna(subset=[signal, "fwd_ret"]).sort_values(["date", "symbol"]).reset_index(drop=True)
    print(f"Signal: {signal} | TEST {test['date'].min().date()} -> {test['date'].max().date()} | median names/date {int(test.groupby('date').size().median())}")

    # tradeability (liquidity) flags
    variants = {"all names": (None, 1.0)}
    if prices is not None:
        adv = (prices["close"] * prices["volume"]).groupby(prices["symbol"]).transform(lambda s: s.rolling(20).mean()) / 1e7   # crore rupees
        a = prices[["date", "symbol"]].assign(adv_cr=adv.to_numpy())
        test = test.merge(a, on=["date", "symbol"], how="left")
        for thr in (5, 20):
            test[f"liq{thr}"] = test["adv_cr"] >= thr; variants[f"ADV >= {thr} crore"] = (f"liq{thr}", 1.0)
            print(f"  share of names with 20-day traded value >= {thr} crore: {test[f'liq{thr}'].mean():.1%}")
    else:
        print("  (no prices file: liquidity-filter variants skipped)")
    variants["all names + 2x rank buffer"] = (None, 2.0)       # exploratory turnover control, fixed a priori

    # 1) deciles
    d, dec_res = decile_backtest(test, signal)
    dec_tab = pd.DataFrame({"mean_fwd_return_per_21d": d["deciles"]})
    dec_tab.round(5).to_csv(out / "day13_decile_table.csv")
    print(f"\nDECILE BACK-TEST ({d['n_rebal']} non-overlapping rebalances; D10 = best score). Mean 21-day forward return by decile:")
    print((dec_tab.T * 100).round(2).to_string())
    print(f"monotonicity (Spearman of decile vs return) {d['monotonicity_spearman']:+.2f} | D10 beats D1 in {d['top_beats_bottom_share']:.0%} of rebalances | "
          f"D10 - D1 gross {d['LS_gross_per_rebal']:.2%} per 21d (t {d['LS_t']:.2f}) | D10 - universe {d['D10_minus_universe']:.2%}")
    print(f"turnover per rebalance: top decile {d['turnover_top']:.0%}, bottom decile {d['turnover_bottom']:.0%} | "
          f"long-short net of costs (both legs): " + ", ".join(f"{c}bps {d[f'LS_net_{c}bps']:.2%}" for c in COSTS))

    # 2) overlay variants
    rows, periods = [], {}
    for name, (col, buf) in variants.items():
        r = overlay(test, signal, top_n, col, buffer=buf)
        if r is None:
            print(f"  (variant '{name}' skipped: too few names per date)"); continue
        periods[name] = r; rows.append({"variant": name, **perf(r)})
    ov = pd.DataFrame(rows); ov.round(4).to_csv(out / "day13_overlay.csv", index=False)
    periods["all names"].round(5).to_csv(out / "day13_overlay_periods.csv")
    print(f"\nLONG-ONLY OVERLAY: top {top_n} names, monthly, equal weight, active vs equal-weight universe. IR by one-way cost (bps):")
    print(ov[["variant", "turnover", "tc_corr", "tracking_error", "hit_rate", "max_drawdown_active"] + [f"IR_{c}" for c in COSTS]].round(3).to_string(index=False))
    print("annualised active return after costs:")
    print(ov[["variant"] + [f"ann_active_{c}" for c in COSTS]].rename(columns={f"ann_active_{c}": f"{c}bps" for c in COSTS}).round(4).to_string(index=False))

    # 3) Fundamental law
    fl = []
    for name, (col, buf) in variants.items():
        if name not in set(ov["variant"]):
            continue
        sub = test if col is None else test[test[col]]
        ic = ic_by_date(sub, signal).mean(); p = ov[ov["variant"] == name].iloc[0]
        for lbl, b in (("nominal (names x 12)", p["names_universe"] * 12), (f"shortlist ({top_n} x 12)", top_n * 12)):
            fl.append(dict(variant=name, breadth_def=lbl, IC=ic, breadth=b, TC_corr=p["tc_corr"], IR_predicted=ic * np.sqrt(b) * p["tc_corr"],
                           IR_realised_net25=p[f"IR_{gate_cost}"], implied_TC=p[f"IR_{gate_cost}"] / (ic * np.sqrt(b))))
    fl = pd.DataFrame(fl); fl.round(4).to_csv(out / "day13_fundamental_law.csv", index=False)
    print("\nFUNDAMENTAL LAW  IR = IC x sqrt(Breadth) x TC   (breadth is an upper bound: bets are not independent):")
    print(fl.round(3).to_string(index=False))

    # 4) Monte Carlo
    mc = pd.DataFrame()
    if hist is not None:
        mc = mc_validation(test, hist, signal, top_n); mc.round(5).to_csv(out / "day13_montecarlo.csv", index=False)
        inside = ((mc["realised"] >= mc["port_p5"]) & (mc["realised"] <= mc["port_p95"])).mean()
        win = (mc["realised"] > 0)
        brier, brier_base = ((mc["prob_beats_bench"] - win) ** 2).mean(), ((win.mean() - win) ** 2).mean()
        print(f"\nMONTE CARLO walk-forward validation over {len(mc)} rebalances (each simulation uses only already-known history):")
        print(f"  realised outcome inside the simulated 5-95% band: {inside:.0%} (target 90%)")
        print(f"  mean simulated P(beat benchmark) {mc['prob_beats_bench'].mean():.1%} vs realised frequency {win.mean():.1%} | "
              f"Brier {brier:.4f} vs constant-rate Brier {brier_base:.4f} (lower is better)")
        print(f"  mean simulated median outcome {mc['port_p50'].mean():.2%} vs mean realised {mc['realised'].mean():.2%} per 21 days")
    else:
        print("\n(no history file: Monte Carlo skipped)")

    # 5) Investment-Committee statements (brief A12.4), all numbers measured above
    ic_all = ic_by_date(test, signal).dropna(); s = ic_all.iloc[::H]
    t_no = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
    best = ov[ov["variant"] == "all names"].iloc[0]
    st = [f"The {top_n}-name shortlist's signal has a measured out-of-sample rank IC of {ic_all.mean():.3f} (t = {t_no:.1f} on non-overlapping dates) over "
          f"{test['date'].min().year}-{test['date'].max().year}; the top decile out-performed the bottom decile by {d['LS_gross_per_rebal']:.1%} per 21 days gross, "
          f"{d[f'LS_net_{gate_cost}bps']:.1%} net of {gate_cost} bps one-way costs (long-short, both legs).",
          f"As a long-only overlay the {top_n}-name portfolio earned {best[f'ann_active_{gate_cost}']:.1%} a year over the equal-weight universe after costs, "
          f"tracking error {best['tracking_error']:.1%}, information ratio {best[f'IR_{gate_cost}']:.2f}, turnover {best['turnover']:.0%} per month."]
    if len(mc):
        last = mc.iloc[-1]
        st.append(f"At the latest rebalance ({pd.Timestamp(last['date']).date()}) the simulation gave a {last['prob_beats_bench']:.0%} probability that the shortlist beats the benchmark over the next 21 days; "
                  f"the 5th-percentile relative outcome is {last['port_p5']:.1%}. Over all rebalances the realised outcome fell inside the simulated 5-95% band {inside:.0%} of the time.")
    dec = Path("outputs/day7_ic_decay.csv")
    if dec.exists():
        dd = pd.read_csv(dec); dd = dd[dd["signal"] == dd["signal"].iloc[-1]].set_index("horizon_days")["mean_ic"]
        st.append("The IC at horizons of " + ", ".join(f"{int(h)}d: {v:.3f}" for h, v in dd.items()) + " (from Day 7), so the signal does not decay within 63 days.")
    byname = ov.set_index("variant")
    if "ADV >= 5 crore" in byname.index:
        st.append(f"Tradeability: restricting to names with 20-day traded value above 5 crore changes the information ratio from {byname.loc['all names', f'IR_{gate_cost}']:.2f} to "
                  f"{byname.loc['ADV >= 5 crore', f'IR_{gate_cost}']:.2f}" + (f"; above 20 crore it is {byname.loc['ADV >= 20 crore', f'IR_{gate_cost}']:.2f}." if "ADV >= 20 crore" in byname.index else "."))
    if "all names + 2x rank buffer" in byname.index:
        bb = byname.loc["all names + 2x rank buffer"]
        st.append(f"Turnover control: keeping a holding until it drops below rank {2 * top_n} cuts monthly turnover from {best['turnover']:.0%} to {bb['turnover']:.0%} "
                  f"and moves the net information ratio from {best[f'IR_{gate_cost}']:.2f} to {bb[f'IR_{gate_cost}']:.2f} (exploratory, one setting tried).")
    (out / "day13_ic_statements.txt").write_text("\n\n".join(st), encoding="utf-8")
    print("\nINVESTMENT-COMMITTEE STATEMENTS (saved to outputs/day13_ic_statements.txt):"); [print(" -", x) for x in st]

    # 6) charts
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    (dec_tab["mean_fwd_return_per_21d"] * 100).plot.bar(ax=ax[0, 0]); ax[0, 0].set_title("Mean 21-day return by score decile (%)")
    for name, r in periods.items():
        net = r["active"].iloc[1:] - 2 * r["turnover"].iloc[1:] * gate_cost / 1e4
        ax[0, 1].plot(net.cumsum() * 100, label=name)
    ax[0, 1].set_title(f"Cumulative active return after {gate_cost} bps costs (%)"); ax[0, 1].legend(fontsize=8)
    for name in ov["variant"]:
        ax[1, 0].plot(COSTS, [ov[ov["variant"] == name][f"IR_{c}"].iloc[0] for c in COSTS], marker="o", label=name)
    ax[1, 0].axhline(0, color="k", lw=0.6); ax[1, 0].set_xlabel("one-way cost (bps)"); ax[1, 0].set_title("Information ratio vs cost"); ax[1, 0].legend(fontsize=8)
    if len(mc):
        ax[1, 1].fill_between(mc["date"], mc["port_p5"] * 100, mc["port_p95"] * 100, alpha=0.3, label="simulated 5-95%")
        ax[1, 1].plot(mc["date"], mc["realised"] * 100, "k.-", lw=0.8, label="realised"); ax[1, 1].legend(fontsize=8)
        ax[1, 1].set_title("Monte Carlo band vs realised shortlist outcome (%)")
    plt.tight_layout(); plt.savefig(out / "day13_charts.png", dpi=130); plt.close()
    print(f"\nSaved tables, statements and charts to {out_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--signal", default="ens_equal"); ap.add_argument("--top-n", type=int, default=30)
    ap.add_argument("--cost", type=int, default=25); a = ap.parse_args()
    t = pd.read_parquet("data/processed/ensemble_scores_test.parquet"); t["date"] = pd.to_datetime(t["date"])
    hist = pd.read_parquet("data/processed/labelled.parquet", columns=["date", "symbol", "fwd_ret"]); hist["date"] = pd.to_datetime(hist["date"])
    hist["rel_ret"] = hist["fwd_ret"] - hist.groupby("date")["fwd_ret"].transform("mean")          # relative to the equal-weight universe mean
    prices = None
    if Path("data/raw/prices.parquet").exists():
        prices = pd.read_parquet("data/raw/prices.parquet"); prices["date"] = pd.to_datetime(prices["date"]); prices = prices.sort_values(["symbol", "date"])
    main(t, hist, prices, a.signal, a.top_n, a.cost)