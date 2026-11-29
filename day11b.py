"""
Day 11b: calibrate + conformalise the ENSEMBLE scores (fast: re-uses data/processed/ensemble_scores_test.parquet).

Run from project root:   python day11b_calibrate.py      (needs day5.py and day8.py in the same folder; takes seconds)
Writes: outputs/day11b_calibration.csv, day11b_conformal_sets.csv, day11b_conformal_selection.csv

For each score (equal-weight blend, IC-weighted blend, best single ranker, and the failed stack for comparison):
  * rolling Platt map (refit on the trailing 504 dates, refreshed every 21 dates, 21-day embargo) -> P(out-perform)
  * split-conformal set (alpha 0.2) and Mondrian-by-sector set
  * BH conformal selection with FDR control (alpha 0.7 and 0.8)
The first ~80 dates of TEST are used only as calibration history, so they are not scored here.
"""
from pathlib import Path
import numpy as np
import pandas as pd

from day5 import ece
from day8 import blocks_rolling, block_probs, run_sets, set_metrics, run_bh, bh_metrics

SCORES = ["ens_equal", "ens_icweighted", "lgb_xendcg", "ens_stack"]


def main(df, out_dir="outputs"):
    Path(out_dir).mkdir(exist_ok=True)
    df = df.dropna(subset=SCORES + ["label", "rel_ret"]).sort_values(["date", "symbol"]).reset_index(drop=True)
    dv = df["date"].to_numpy(); y = df["label"].to_numpy().astype(int); rel = df["rel_ret"].to_numpy(); sec = df["sector"].astype(str).to_numpy()
    all_dates = np.sort(df["date"].unique())
    blocks = blocks_rolling(dv, all_dates, all_dates)            # every date is a "test" date once it has >= 60 dates of history
    covered = np.zeros(len(df), bool)
    for ts, _ in blocks:
        covered[ts] = True
    print(f"Rows scored: {covered.sum():,} of {len(df):,} | scored dates {pd.Timestamp(dv[covered][0]).date()} -> "
          f"{pd.Timestamp(dv[covered][-1]).date()} | calibration blocks {len(blocks)} | base rate {y[covered].mean():.3f}")

    cal_rows, set_rows, sel_rows = [], [], []
    for name in SCORES:
        s = df[name].to_numpy(float)
        probs, slopes, p_used = block_probs(blocks, s, y, None, refit=True)
        m = covered & ~np.isnan(p_used)
        cal_rows.append(dict(score=name, mean_slope=slopes.mean(), pct_blocks_negative_slope=(slopes < 0).mean(),
                             ece=ece(p_used[m], y[m]), corr_score_prob=np.corrcoef(s[m], p_used[m])[0, 1],
                             prob_min=np.nanmin(p_used[m]), prob_max=np.nanmax(p_used[m])))
        for mond in (False, True):
            for alpha in (0.2,):
                res = run_sets(blocks, probs, alpha, mond, y, sec)
                r = set_metrics(f"{name}|{'mondrian' if mond else 'marginal'}", alpha, res, covered, y, sec); set_rows.append(r)
        for alpha in (0.7, 0.8):
            sel, filled = run_bh(blocks, alpha, s, y, dv)
            sel_rows.append(dict(score=name, **bh_metrics("rolling", alpha, sel, filled, covered, dv, y, rel, y[covered].mean())))
    cal, sets, sel = pd.DataFrame(cal_rows), pd.DataFrame(set_rows), pd.DataFrame(sel_rows)
    cal.round(4).to_csv(Path(out_dir) / "day11b_calibration.csv", index=False)
    sets.round(4).to_csv(Path(out_dir) / "day11b_conformal_sets.csv", index=False)
    sel.round(4).to_csv(Path(out_dir) / "day11b_conformal_selection.csv", index=False)

    print("\nCALIBRATION (rolling Platt). Healthy = slope positive in ~all blocks, corr(score, prob) close to +1, small ECE:")
    print(cal.round(4).to_string(index=False))
    print("\nCONFORMAL SETS, alpha=0.2 (coverage should be ~0.80; 'precision' = hit rate of admitted names, base rate ~0.50):")
    print(sets[["scheme", "coverage", "admit_rate", "precision", "avg_set_size", "sector_cov_min", "sector_cov_max"]].round(3).to_string(index=False))
    print("\nBH CONFORMAL SELECTION (guarantee: realised FDR <= bound):")
    print(sel[["score", "alpha", "guarantee_FDR_le", "realised_FDR", "precision_pooled", "avg_names_per_date",
               "pct_dates_with_selection", "mean_edge_vs_universe"]].round(4).to_string(index=False))


if __name__ == "__main__":
    d = pd.read_parquet("data/processed/ensemble_scores_test.parquet"); d["date"] = pd.to_datetime(d["date"])
    main(d)