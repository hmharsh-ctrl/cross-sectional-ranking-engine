"""
Day 14a: export data for the INDEPENDENT R replication and compute the matching Python reference numbers.

Run from project root:   python export_for_r.py            (1-3 minutes)
Then:                    Rscript replicate.R               (R must be installed; see README)
Reads : data/processed/labelled.parquet, data/processed/ensemble_scores_test.parquet
Writes: r_validation/fm_input.csv.gz        every 5th development date: rel_ret + the 11 z-scored features (for Fama-MacBeth)
        r_validation/ic_input.csv.gz        TEST period: scores of every base learner + the ensemble, returns, labels, sector
        r_validation/python_reference.csv   what Python gets on EXACTLY the exported (rounded) numbers

The Python reference is computed from the files that were just written (read back), so Python and R see identical inputs.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from day4 import ic_by_date, ic_summary, fama_macbeth, FEATURES
from day5 import CAL_END
from day6 import prep
from day13_backtest import decile_backtest

LEARNERS = ["logistic", "lgb_lambdarank", "lgb_xendcg", "lgb_pointwise", "random_forest", "xgb_pairwise"]
ALPHA, MIN_GROUP = 0.2, 30
WRITE = dict(index=False, compression="gzip", float_format="%.10g")


def ece_equal_count(p, y, bins=10):
    r = pd.Series(p).rank(method="first")
    b = pd.qcut(r, bins, labels=False)
    t = pd.DataFrame({"p": p, "y": y, "b": b}).groupby("b").agg(conf=("p", "mean"), acc=("y", "mean"), n=("y", "size"))
    return float((t["n"] / t["n"].sum() * (t["acc"] - t["conf"]).abs()).sum())


def conf_index(n, alpha=ALPHA):
    return int(min(n, np.ceil((n + 1) * (1 - alpha) - 1e-12)))          # 1-based position of the conformal quantile


def calibration_reference(d, score="ens_equal"):
    dates = np.sort(d["date"].unique()); n = len(dates); a_end, b_end = (n * 2) // 5, (n * 3) // 5
    A, B, C = dates[:a_end], dates[a_end + 21:b_end], dates[b_end + 21:]
    dA, dB, dC = (d[d["date"].isin(x)] for x in (A, B, C))
    lr = LogisticRegression(C=1e6, tol=1e-10, max_iter=10000).fit(dA[[score]].to_numpy(), dA["label"].to_numpy())
    pB, pC = lr.predict_proba(dB[[score]].to_numpy())[:, 1], lr.predict_proba(dC[[score]].to_numpy())[:, 1]
    yB, yC = dB["label"].to_numpy(), dC["label"].to_numpy()
    sB = np.where(yB == 1, 1 - pB, pB)
    q_all = np.sort(sB)[conf_index(len(sB)) - 1]
    def sets(q_row):
        admit = (1 - pC) <= q_row + 1e-12; l0 = pC <= q_row + 1e-12
        return np.where(yC == 1, admit, l0), admit
    cov_m, adm_m = sets(np.full(len(pC), q_all))
    secB, secC = dB["sector"].to_numpy(), dC["sector"].to_numpy(); qs = {}
    for g in np.unique(secC):
        m = secB == g
        qs[g] = np.sort(sB[m])[conf_index(m.sum()) - 1] if m.sum() >= MIN_GROUP else q_all
    cov_g, adm_g = sets(pd.Series(secC).map(qs).to_numpy())
    return {"platt_slope": float(lr.coef_[0, 0]), "platt_intercept": float(lr.intercept_[0]), "ece_C": ece_equal_count(pC, yC),
            "marginal_coverage": float(cov_m.mean()), "marginal_admit": float(adm_m.mean()),
            "mondrian_coverage": float(cov_g.mean()), "mondrian_admit": float(adm_g.mean()),
            "mondrian_min_sector_cov": float(pd.Series(cov_g).groupby(secC).mean().min())}


def main(lab, ens, out_dir="r_validation", cal_end=CAL_END):
    out = Path(out_dir); out.mkdir(exist_ok=True)
    lab = prep(lab); dev = lab[lab["date"] <= pd.Timestamp(cal_end)]
    keep = np.sort(dev["date"].unique())[::5]
    fm = dev[dev["date"].isin(keep)][["date", "symbol", "rel_ret"] + FEATURES]
    fm.to_csv(out / "fm_input.csv.gz", **WRITE)
    cols = ["date", "symbol", "sector", "fwd_ret", "rel_ret", "label"] + [c for c in LEARNERS if c in ens.columns] + ["ens_equal"]
    ens[cols].sort_values(["date", "symbol"]).to_csv(out / "ic_input.csv.gz", **WRITE)
    print(f"wrote fm_input ({len(fm):,} rows, {fm['date'].nunique()} dates) and ic_input ({len(ens):,} rows) to {out}/")

    fmr = pd.read_csv(out / "fm_input.csv.gz", parse_dates=["date"]); icr = pd.read_csv(out / "ic_input.csv.gz", parse_dates=["date"])
    rows = []
    fmres = fama_macbeth(fmr, FEATURES, ret_col="rel_ret", lags=20)
    for f in FEATURES:
        rows += [("fama_macbeth", f"{f}_mean_beta", fmres.loc[f, "mean_beta"]), ("fama_macbeth", f"{f}_t_NW", fmres.loc[f, "t_stat_NW"])]
    for sc in ("ens_equal", "lgb_lambdarank"):
        s = ic_summary(ic_by_date(icr, sc))
        rows += [("rank_ic", f"{sc}_{k}", s[k]) for k in ("mean_ic", "ic_ir", "t_nonoverlap", "hit")]
    d, _ = decile_backtest(icr, "ens_equal")
    rows += [("deciles", f"D{i + 1}", v) for i, v in enumerate(d["deciles"].to_numpy())] + [("deciles", "LS_gross", d["LS_gross_per_rebal"])]
    rows += [("calibration_conformal", k, v) for k, v in calibration_reference(icr).items()]
    ref = pd.DataFrame(rows, columns=["test", "name", "python_value"]); ref.to_csv(out / "python_reference.csv", index=False, float_format="%.12g")
    print(f"python_reference.csv written ({len(ref)} numbers). Now run:  Rscript replicate.R")


if __name__ == "__main__":
    lab = pd.read_parquet("data/processed/labelled.parquet"); lab["date"] = pd.to_datetime(lab["date"])
    ens = pd.read_parquet("data/processed/ensemble_scores_test.parquet"); ens["date"] = pd.to_datetime(ens["date"])
    main(lab, ens)
    