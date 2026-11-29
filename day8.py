"""
Day 8: conformal selection of the out-performer set.

Run from project root:   python day8.py      (needs day5.py in the same folder; ~2-5 min)
Reads :  data/processed/blend_scores.parquet     (made by day7.py)
Writes:  outputs/day8_conformal_sets.csv, day8_conformal_selection.csv, day8_coverage_by_month.csv,
         day8_charts.png, data/processed/conformal_scores.parquet

Pipeline
  score (z-score of the equal-weight blend) --Platt, fitted on CAL_A--> p = P(out-perform)
  A. SPLIT CONFORMAL SET (brief, A6.2): non-conformity s = 1-p if y=1 else p ; q = finite-sample quantile.
        label 1 is in the set (name is "admitted") if 1-p <= q ; label 0 is in the set if p <= q.
        Guarantee: P(true label in set) >= 1-alpha (marginal coverage).
  B. MONDRIAN (brief, A6.3): separate q per sector -> coverage holds within each sector.
  C. CONFORMAL SELECTION WITH FDR CONTROL (extension): conformal p-values against the calibration
        NON-out-performers + Benjamini-Hochberg per date (Bates et al. 2023; Jin & Candes 2023).
        FDR = share of selected names that are NOT out-performers. Because ~half of all names are
        non-out-performers, BH guarantees FDR <= alpha * 0.5 (it is conservative by that factor).
  Two calibration schemes:  STATIC  (CAL_B block, fixed)   vs   ROLLING (trailing 504 dates, refreshed every
        21 dates, 21-day embargo so only labels that are already known are used).
Honest expectation: with a weak signal, 80% coverage needs almost the whole universe in the set.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

from day5 import CAL_END, EMBARGO, reliability_table, ece

SIGNAL = "blend_equal"
ALPHAS_SET = (0.1, 0.2, 0.3, 0.5)
ALPHAS_BH = (0.5, 0.7, 0.8, 0.9)
WINDOW, REFRESH, MIN_GROUP = 504, 21, 30
TOL = 1e-12


# ---------- conformal building blocks ----------
def qhat_from(s_cal, alpha):
    n = len(s_cal)
    lvl = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return np.quantile(s_cal, lvl, method="higher")


def qhat_by_group(p_cal, y_cal, g_cal, g_test, alpha, mondrian):
    s_cal = np.where(y_cal == 1, 1 - p_cal, p_cal)
    q_all = qhat_from(s_cal, alpha)
    if not mondrian:
        return np.full(len(g_test), q_all)
    qs = {}
    for g in np.unique(g_test):
        m = g_cal == g
        qs[g] = qhat_from(s_cal[m], alpha) if m.sum() >= MIN_GROUP else q_all
    return pd.Series(g_test).map(qs).to_numpy()


def bh_select(p, alpha):
    m = len(p); order = np.argsort(p)
    ok = np.nonzero(p[order] <= alpha * np.arange(1, m + 1) / m)[0]
    sel = np.zeros(m, bool)
    if len(ok):
        sel[order[:ok[-1] + 1]] = True
    return sel


# ---------- calibration blocks ----------
def row_slice(dv, d0, d1):
    return slice(np.searchsorted(dv, d0, "left"), np.searchsorted(dv, d1, "right"))


def blocks_static(dv, cal_b_dates, test_dates):
    return [(row_slice(dv, test_dates[0], test_dates[-1]), row_slice(dv, cal_b_dates[0], cal_b_dates[-1]))]


def blocks_rolling(dv, all_dates, test_dates):
    pos0 = np.searchsorted(all_dates, test_dates[0]); out = []
    for i0 in range(pos0, len(all_dates), REFRESH):
        a, b = max(0, i0 - EMBARGO - WINDOW), i0 - EMBARGO
        if b - a < 60:
            continue
        blk = all_dates[i0:i0 + REFRESH]
        out.append((row_slice(dv, blk[0], blk[-1]), row_slice(dv, all_dates[a], all_dates[b - 1])))
    return out


# ---------- running the schemes ----------
def block_probs(blocks, s, y, p_static, refit):
    """Probabilities for each block's calibration rows (pc) and test rows (pt).
    refit=True -> refit the Platt map on that block's own trailing calibration window (adapts to regime)."""
    out, slopes = [], []
    p_used = np.full(len(s), np.nan)
    for ts, cs in blocks:
        if refit:
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(s[cs].reshape(-1, 1), y[cs])
            pc = lr.predict_proba(s[cs].reshape(-1, 1))[:, 1]; pt = lr.predict_proba(s[ts].reshape(-1, 1))[:, 1]
            slopes.append(lr.coef_[0, 0])
        else:
            pc, pt = p_static[cs], p_static[ts]
        p_used[ts] = pt
        out.append((pc, pt))
    return out, np.array(slopes), p_used


def run_sets(blocks, probs, alpha, mondrian, y, sec):
    n = len(y); admit = np.zeros(n, bool); cover = np.zeros(n, bool); size = np.zeros(n); filled = np.zeros(n, bool)
    for (ts, cs), (pc, pt) in zip(blocks, probs):
        q = qhat_by_group(pc, y[cs], sec[cs], sec[ts], alpha, mondrian)
        a = (1 - pt) <= q + TOL; l0 = pt <= q + TOL
        admit[ts] = a; cover[ts] = np.where(y[ts] == 1, a, l0); size[ts] = a.astype(int) + l0.astype(int); filled[ts] = True
    return dict(admit=admit, cover=cover, size=size, filled=filled)


def run_bh(blocks, alpha, s, y, dv):
    n = len(s); sel = np.zeros(n, bool); filled = np.zeros(n, bool)
    for ts, cs in blocks:
        null = np.sort(s[cs][y[cs] == 0]); n0 = len(null)
        pv = (1 + (n0 - np.searchsorted(null, s[ts], side="left"))) / (n0 + 1)   # conformal p-values
        d = dv[ts]; _, idx = np.unique(d, return_index=True); bd = np.r_[idx, len(d)]
        out = np.zeros(len(pv), bool)
        for a, b in zip(bd[:-1], bd[1:]):
            out[a:b] = bh_select(pv[a:b], alpha)
        sel[ts] = out; filled[ts] = True
    return sel, filled


# ---------- metrics ----------
def set_metrics(scheme, alpha, res, mask, y, sec):
    m = mask & res["filled"]
    a, c, sz, yy = res["admit"][m], res["cover"][m], res["size"][m], y[m]
    sc = pd.Series(c).groupby(sec[m]).mean()
    return dict(scheme=scheme, alpha=alpha, target_cov=1 - alpha, coverage=c.mean(), admit_rate=a.mean(),
                precision=yy[a].mean() if a.any() else np.nan, recall=a[yy == 1].mean(), avg_set_size=sz.mean(),
                sector_cov_min=sc.min(), sector_cov_max=sc.max())


def bh_metrics(scheme, alpha, sel, filled, mask, dv, y, rel, base_rate):
    m = mask & filled
    d = pd.DataFrame({"date": dv[m], "sel": sel[m], "y": y[m], "rel": rel[m]})
    nsel = d.groupby("date")["sel"].sum()
    s = d[d["sel"]]
    fdp = s.groupby("date")["y"].apply(lambda v: 1 - v.mean())
    edge = (s.groupby("date")["rel"].mean() - d.groupby("date")["rel"].mean()).dropna()
    return dict(scheme=scheme, alpha=alpha, guarantee_FDR_le=alpha * (1 - base_rate),
                realised_FDR=fdp.reindex(nsel.index).fillna(0).mean(),
                mean_FDP_when_selecting=fdp.mean() if len(fdp) else np.nan,
                precision_pooled=s["y"].mean() if len(s) else np.nan,
                avg_names_per_date=nsel.mean(), pct_dates_with_selection=(nsel > 0).mean(),
                mean_edge_vs_universe=edge.mean() if len(edge) else np.nan)


# ---------- main ----------
def main(S, out_dir="outputs", proc_dir="data/processed", cal_end=CAL_END, signal=SIGNAL):
    Path(out_dir).mkdir(exist_ok=True); Path(proc_dir).mkdir(parents=True, exist_ok=True)
    S = S.dropna(subset=[signal, "rel_ret"]).sort_values(["date", "symbol"]).reset_index(drop=True)
    dv = S["date"].to_numpy(); s = S[signal].to_numpy(float); y = (S["rel_ret"].to_numpy() > 0).astype(int)
    sec = S["sector"].astype(str).to_numpy(); rel = S["rel_ret"].to_numpy(); n = len(S)
    all_dates = np.sort(S["date"].unique())
    test_start = pd.Timestamp(cal_end) + pd.tseries.offsets.BDay(EMBARGO)
    test_dates = all_dates[all_dates > test_start]
    cal_dates = all_dates[all_dates <= pd.Timestamp(cal_end)]
    a_end = int(0.6 * len(cal_dates))
    cal_a, cal_b = cal_dates[:a_end], cal_dates[a_end + EMBARGO:]
    test_mask = dv > np.datetime64(test_start)
    print(f"Signal: {signal} | CAL_A (Platt) {pd.Timestamp(cal_a[0]).date()}->{pd.Timestamp(cal_a[-1]).date()} | "
          f"CAL_B (conformal) {pd.Timestamp(cal_b[0]).date()}->{pd.Timestamp(cal_b[-1]).date()} | "
          f"TEST {pd.Timestamp(test_dates[0]).date()}->{pd.Timestamp(test_dates[-1]).date()}")

    ma = (dv >= cal_a[0]) & (dv <= cal_a[-1])
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(s[ma].reshape(-1, 1), y[ma])
    p = platt.predict_proba(s.reshape(-1, 1))[:, 1]
    base_rate = y[test_mask].mean()
    print(f"Static Platt map (fitted on CAL_A): slope {platt.coef_[0, 0]:+.4f} | P range {p.min():.3f}-{p.max():.3f} | "
          f"test base rate {base_rate:.3f} | test ECE {ece(p[test_mask], y[test_mask]):.4f}")
    print(f"  corr(score, probability) on TEST = {np.corrcoef(s[test_mask], p[test_mask])[0, 1]:+.3f}   "
          f"(must be POSITIVE; negative means the probability map is upside down)")

    sch = {"static": blocks_static(dv, cal_b, test_dates), "rolling": blocks_rolling(dv, all_dates, test_dates)}
    print(f"Calibration blocks: static 1 | rolling {len(sch['rolling'])} (window {WINDOW}, refresh {REFRESH}, embargo {EMBARGO})")
    pr, p_roll = {}, None
    for sname, blocks in sch.items():
        probs, slopes, p_used = block_probs(blocks, s, y, p, refit=(sname == "rolling"))
        pr[sname] = probs
        if sname == "rolling":
            p_roll = p_used
            ok = test_mask & ~np.isnan(p_used)
            print(f"Rolling Platt (refit per block): mean slope {slopes.mean():+.3f} | blocks with NEGATIVE slope "
                  f"{(slopes < 0).mean():.0%} | test ECE {ece(p_used[ok], y[ok]):.4f} | "
                  f"corr(score, prob) {np.corrcoef(s[ok], p_used[ok])[0, 1]:+.3f}")

    # ---- A/B: conformal sets ----
    rows, keep = [], {}
    for sname, blocks in sch.items():
        for mond in (False, True):
            label = f"{sname}_{'mondrian' if mond else 'marginal'}"
            for alpha in ALPHAS_SET:
                res = run_sets(blocks, pr[sname], alpha, mond, y, sec)
                rows.append(set_metrics(label, alpha, res, test_mask, y, sec))
                if alpha == 0.2:
                    keep[label] = res
    t1 = pd.DataFrame(rows); t1.round(4).to_csv(Path(out_dir) / "day8_conformal_sets.csv", index=False)
    print("\nCONFORMAL SETS on TEST  (coverage should be ~ target; admit_rate = share of universe 'admitted'; "
          "set size 2 = uninformative):")
    print(t1.round(3).to_string(index=False))

    # ---- C: conformal selection with FDR control ----
    rows2, keep_bh = [], {}
    for sname, blocks in sch.items():
        for alpha in ALPHAS_BH:
            sel, filled = run_bh(blocks, alpha, s, y, dv)
            rows2.append(bh_metrics(sname, alpha, sel, filled, test_mask, dv, y, rel, base_rate))
            if alpha == 0.9:
                keep_bh[sname] = sel
    t2 = pd.DataFrame(rows2); t2.round(4).to_csv(Path(out_dir) / "day8_conformal_selection.csv", index=False)
    print(f"\nCONFORMAL SELECTION (BH, FDR control) on TEST  (random picking would give FDR ~ {1 - base_rate:.3f}):")
    print(t2.round(4).to_string(index=False))

    # ---- rolling coverage over time (alpha = 0.2) ----
    cov = pd.DataFrame({"date": dv[test_mask]})
    for k, r in keep.items():
        cov[k] = r["cover"][test_mask]
    daily = cov.groupby("date").mean()
    monthly = daily.groupby(daily.index.to_period("M")).mean()
    monthly.round(4).to_csv(Path(out_dir) / "day8_coverage_by_month.csv")
    print("\nMonthly coverage at alpha=0.2 (target 0.80) - months outside +-5 points:")
    for k in daily.columns:
        bad = (monthly[k] - 0.8).abs() > 0.05
        print(f"  {k:20s} min {monthly[k].min():.3f} max {monthly[k].max():.3f} | {int(bad.sum())}/{len(monthly)} months off-target")

    # ---- charts ----
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    for k in ["static_marginal", "static_mondrian", "rolling_marginal"]:
        ax[0, 0].plot(daily[k].rolling(63).mean(), label=k)
    ax[0, 0].axhline(0.8, color="k", ls="--", lw=0.8); ax[0, 0].set_title("Rolling 63-day coverage, alpha=0.2 (target 0.8)")
    ax[0, 0].legend(fontsize=8)
    for sname in ["static", "rolling"]:
        d = t1[t1["scheme"] == f"{sname}_marginal"]
        ax[0, 1].plot(d["alpha"], d["admit_rate"], marker="o", label=f"{sname}: share admitted")
        ax[0, 1].plot(d["alpha"], d["precision"], marker="s", ls="--", label=f"{sname}: precision of admitted")
    ax[0, 1].axhline(base_rate, color="k", lw=0.6); ax[0, 1].set_xlabel("alpha"); ax[0, 1].legend(fontsize=7)
    ax[0, 1].set_title("Selectivity of the conformal set")
    okr = test_mask & ~np.isnan(p_roll)
    for lbl, pp, mk in [("CAL_B (static map)", p, (dv >= cal_b[0]) & (dv <= cal_b[-1])), ("TEST (static map)", p, test_mask),
                        ("TEST (rolling map)", p_roll, okr)]:
        t = reliability_table(pp[mk], y[mk]); ax[1, 0].plot(t["conf"], t["acc"], marker="o", label=lbl)
    lo, hi = ax[1, 0].get_xlim(); ax[1, 0].plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax[1, 0].set_title("Reliability of the Platt probability"); ax[1, 0].legend(fontsize=7)
    for sname in ["static", "rolling"]:
        d = t2[t2["scheme"] == sname]; ax[1, 1].plot(d["alpha"], d["realised_FDR"], marker="o", label=f"{sname}: realised FDR")
    ax[1, 1].plot(d["alpha"], d["guarantee_FDR_le"], "k--", label="guarantee bound"); ax[1, 1].legend(fontsize=8)
    ax[1, 1].set_xlabel("alpha"); ax[1, 1].set_title("BH conformal selection: realised FDR vs bound")
    plt.tight_layout(); plt.savefig(Path(out_dir) / "day8_charts.png", dpi=130); plt.close()

    out = S.loc[test_mask, ["date", "symbol", "sector", signal, "rel_ret"]].copy()
    out["p_outperform"] = p[test_mask]; out["p_outperform_rolling"] = p_roll[test_mask]; out["y"] = y[test_mask]
    for k, r in keep.items():
        out[f"admit_{k}_a20"] = r["admit"][test_mask]
    for k, v in keep_bh.items():
        out[f"bh_selected_{k}_a90"] = v[test_mask]
    out.to_parquet(Path(proc_dir) / "conformal_scores.parquet", index=False)
    print(f"\nSaved to {out_dir}/ and conformal_scores.parquet to {proc_dir}/")


if __name__ == "__main__":
    S = pd.read_parquet("data/processed/blend_scores.parquet"); S["date"] = pd.to_datetime(S["date"])
    main(S)