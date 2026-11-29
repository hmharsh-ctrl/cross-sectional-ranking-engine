"""
Day 14c: build the Excel validation workbook (Deliverable 5) from YOUR data.

Run from project root:   python build_excel_workbook.py            (needs:  pip install openpyxl)
Options:                 --t1 2025-06-30   --names 40   --top-n 10
Reads : data/raw/prices.parquet, data/raw/universe.csv, data/processed/ensemble_scores_test.parquet
Writes: ZETHETA_Excel_Validation.xlsx, r_validation/excel_sample_scores.csv
Workflow: (1) run this  (2) Rscript replicate.R  (3) run this again so the R numbers appear in the CrossCheck sheet.

What the workbook proves (all cells are LIVE FORMULAS; blue cells are hard-coded inputs):
  * Features_T1 / Features_T2 : raw features (momentum 12-1, 6-1, 3m, 1m return, 63-day volatility, distance from the
    52-week high, log traded value) computed from the Prices / Volume sheets, then winsorised at the 1st/99th percentile,
    z-scored, sector-neutralised and re-z-scored for a SAMPLE of names on two dates.
  * Scores_IC : rank IC (Spearman), decile assignment and top-N shortlist flag for the same sample.
  * CrossCheck: Excel vs the Python reference (and vs R when available).
The VBA versions of RankIC / DecileOf / ShortlistFlag are in vba/ValidationFunctions.bas.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter as L

from feature import raw_features, cross_sectional_scale

WINDOW = 300                      # price rows written to the workbook
FEATS = ["mom_12_1", "mom_6_1", "mom_3m", "ret_1m", "vol_63", "dist_52w_high", "log_adv"]
ARIAL, BLUE = "Arial", "0000FF"
F_IN, F_CALC, F_HEAD, F_TITLE = (Font(name=ARIAL, size=10, color=BLUE), Font(name=ARIAL, size=10),
                                 Font(name=ARIAL, size=10, bold=True, color="FFFFFF"), Font(name=ARIAL, size=12, bold=True))
FILL_HEAD, FILL_KEY = PatternFill("solid", fgColor="1F4E78"), PatternFill("solid", fgColor="FFF2CC")


# ------------------------------------------------------------------ sample selection + Python reference
def select_sample(prices, universe, ens, t1, n_names, top_n):
    close = prices.pivot(index="date", columns="symbol", values="close").sort_index()
    vol = prices.pivot(index="date", columns="symbol", values="volume").sort_index()
    dates = close.index
    ens_dates = pd.DatetimeIndex(np.sort(ens["date"].unique()))
    cand_t1 = ens_dates[ens_dates <= pd.Timestamp(t1)][-1]
    i1 = dates.get_loc(cand_t1); i2 = i1 - 21; d2 = dates[i2]
    if d2 not in ens_dates:
        raise SystemExit(f"{d2.date()} is not a scored test date; choose a later --t1")
    win = close.iloc[i1 - WINDOW + 1:i1 + 1]; vwin = vol.iloc[i1 - WINDOW + 1:i1 + 1]
    ok = win.notna().all() & vwin.notna().all()
    tv = (win * vwin).rolling(20).mean()
    ok &= (tv.loc[cand_t1] >= 1e7) & (tv.loc[d2] >= 1e7)
    both = set(ens[ens["date"] == cand_t1]["symbol"]) & set(ens[ens["date"] == d2]["symbol"])
    cand = [s for s in win.columns[ok] if s in both and s in set(universe["symbol"])]
    sec = universe.set_index("symbol")["sector"]
    rank = (win * vwin).median().loc[cand].sort_values(ascending=False)
    by_sec = {}
    for s in rank.index:
        by_sec.setdefault(sec.get(s, "Unknown"), []).append(s)
    names = []
    while len(names) < min(n_names, len(cand)):                    # round-robin over sectors, most liquid first
        for k in list(by_sec):
            if by_sec[k] and len(names) < n_names:
                names.append(by_sec[k].pop(0))
    names = sorted(names)
    return dict(win_close=win[names], win_vol=vwin[names], t1=cand_t1, t2=d2, names=names, sectors=[sec.get(s, "Unknown") for s in names])


def python_reference(smp, ens, top_n):
    f, _ = raw_features(smp["win_close"].reset_index().melt(id_vars="date", var_name="symbol", value_name="close").merge(
        smp["win_vol"].reset_index().melt(id_vars="date", var_name="symbol", value_name="volume"), on=["date", "symbol"]))
    out = {}
    for tag, dt in (("T1", smp["t1"]), ("T2", smp["t2"])):
        df = pd.DataFrame({"date": dt, "symbol": smp["names"], "sector": smp["sectors"]})
        for k in FEATS:
            df[k] = f[k].loc[dt, smp["names"]].to_numpy()
        z = cross_sectional_scale(df.copy(), FEATS, sector=None)
        e = ens[ens["date"] == dt].set_index("symbol").loc[smp["names"]]
        sc, rt = e["ens_equal"].to_numpy(), e["fwd_ret"].to_numpy()
        rk = pd.Series(sc).rank(method="first")
        dec = pd.qcut(rk, 10, labels=False).to_numpy() + 1
        m = pd.Series(rt).groupby(dec).mean()
        flag = (pd.Series(sc).rank(ascending=False, method="first").to_numpy() <= top_n).astype(int)
        out[tag] = dict(z=z[FEATS].to_numpy(), score=sc, ret=rt, ic=float(spearmanr(sc, rt).correlation), ls=float(m.loc[10] - m.loc[1]), flag=flag)
    return out


# ------------------------------------------------------------------ workbook
def head(ws, row, labels, c0=1):
    for j, t in enumerate(labels):
        c = ws.cell(row=row, column=c0 + j, value=t); c.font, c.fill = F_HEAD, FILL_HEAD
        c.alignment = Alignment(horizontal="center", wrap_text=True)


def put(ws, r, c, v, inp=False, fmt=None, bold=False):
    cell = ws.cell(row=r, column=c, value=v)
    cell.font = Font(name=ARIAL, size=10, color=BLUE if inp else "000000", bold=bold)
    if fmt:
        cell.number_format = fmt
    return cell


def build(smp, ref, out_path, top_n, r_vals=None):
    names, N = smp["names"], len(smp["names"]); wb = Workbook()
    r1 = WINDOW + 1; r2 = r1 - 21                                        # Excel rows of T1 and T2 in Prices/Volume/Returns

    ws = wb.active; ws.title = "README"
    lines = ["Alpha Foundry - Excel validation workbook (Deliverable 5)", "",
             f"Sample: {N} names, two dates: T1 = {smp['t1'].date()} and T2 = {smp['t2'].date()} (21 trading days earlier).",
             "Blue cells = hard-coded inputs (prices, volumes, scores, forward returns, Python reference numbers).",
             "Black cells = formulas. Change an input and everything recalculates.", "",
             "Sheets:", "  Inputs        parameters (winsorisation limits, epsilon, number of deciles, shortlist size)",
             "  Prices/Volume closes and volumes (adjusted close, source: yfinance via data/raw/prices.parquet)",
             "  Returns       daily returns = close(t)/close(t-1) - 1",
             "  Features_T1/T2  raw features -> winsorise -> z-score -> sector-neutralise -> re-z-score (manual calculation)",
             "  PythonRef     the same final z-scores produced by feature.py (blue, static)",
             "  Scores_IC     rank IC (Spearman via average ranks), decile and shortlist flag; Python flags in blue",
             "  CrossCheck    Excel vs Python (and R). Every status should read PASS",
             "  VBA_Compare   how to test the VBA functions in vba/ValidationFunctions.bas (import it, save as .xlsm)", "",
             "Method notes: percentiles use PERCENTILE (linear interpolation, same as pandas quantile); standard deviations are",
             "sample (n-1); z = (x - mean) / (std + epsilon) with epsilon = 1e-9 as in feature.py; deciles follow pandas qcut on",
             "ranks: decile = max(1, ceiling((rank-1) x 10 / (N-1))). Sample z-scores are computed within the sample, not the full",
             "universe, so they equal the Python reference computed on the same sample (the full-universe pipeline is checked in R).",
             "Limitation: 4 of the 11 production features (downside vol, beta, volume change, Amihud) are not rebuilt here."]
    for i, t in enumerate(lines, 1):
        c = ws.cell(row=i, column=1, value=t); c.font = F_TITLE if i == 1 else Font(name=ARIAL, size=10)
    ws.column_dimensions["A"].width = 130

    wi = wb.create_sheet("Inputs"); put(wi, 1, 1, "Parameters", bold=True); head(wi, 2, ["Parameter", "Value", "Note"])
    for r, (a, b, c, fmt) in enumerate([("T1 date", str(smp["t1"].date()), "text; rows are fixed by the build script", None),
                                        ("Winsorise lower percentile", 0.01, "as in feature.py", "0.00"), ("Winsorise upper percentile", 0.99, "as in feature.py", "0.00"),
                                        ("Epsilon in z-score", 1e-9, "as in feature.py", "0.0E+00"), ("Number of deciles", 10, "", "0"),
                                        ("Shortlist size (top N)", top_n, "", "0")], start=3):
        put(wi, r, 1, a); put(wi, r, 2, b, inp=True, fmt=fmt).fill = FILL_KEY; put(wi, r, 3, c)
    # B3 date, B4 lo, B5 hi, B6 eps, B7 deciles, B8 topN
    wi.column_dimensions["A"].width, wi.column_dimensions["C"].width = 30, 45

    wp, wv, wr = (wb.create_sheet(n) for n in ("Prices", "Volume", "Returns"))
    for w, df in ((wp, smp["win_close"]), (wv, smp["win_vol"])):
        head(w, 1, ["date"] + names)
        for i, (d, row) in enumerate(df.iterrows(), start=2):
            put(w, i, 1, d.date(), inp=True, fmt="yyyy-mm-dd")
            for j, v in enumerate(row.to_numpy(), start=2):
                put(w, i, j, float(v), inp=True, fmt="#,##0.00" if w is wp else "#,##0")
        w.freeze_panes = "B2"
    head(wr, 1, ["date"] + names)
    for i in range(3, WINDOW + 2):
        put(wr, i, 1, f"=Prices!A{i}", fmt="yyyy-mm-dd")
        for j in range(2, N + 2):
            put(wr, i, j, f"=Prices!{L(j)}{i}/Prices!{L(j)}{i - 1}-1", fmt="0.00%")
    wr.freeze_panes = "B2"

    # ---------- feature sheets ----------
    last = 4 + N                                                              # last data row (names start in row 5)
    for tag, r, dt in (("T1", r1, smp["t1"]), ("T2", r2, smp["t2"])):
        w = wb.create_sheet(f"Features_{tag}")
        put(w, 1, 1, f"Cross-sectional features for {N} names on {dt.date()}", bold=True)
        put(w, 2, 2, "lower percentile", bold=True); put(w, 3, 2, "upper percentile", bold=True)
        blocks = [("raw", 3), ("winsorised", 10), ("z (1st pass)", 17), ("sector-neutral", 24), ("FINAL z", 31)]
        head(w, 4, ["symbol", "sector"] + [f"{b}: {k}" for b, _ in blocks for k in FEATS])
        for k in range(7):
            raw, win, z1, neu, fin = (L(c0 + k) for _, c0 in blocks)
            put(w, 2, 3 + k, f"=PERCENTILE({raw}$5:{raw}${last},Inputs!$B$4)", fmt="0.0000")
            put(w, 3, 3 + k, f"=PERCENTILE({raw}$5:{raw}${last},Inputs!$B$5)", fmt="0.0000")
            for i, s in enumerate(names):
                row, pc = 5 + i, L(2 + names.index(s) + 0)                    # price column for this symbol
                col = L(2 + i)
                f_raw = {0: f"=Prices!{col}{r - 21}/Prices!{col}{r - 252}-1", 1: f"=Prices!{col}{r - 21}/Prices!{col}{r - 126}-1",
                         2: f"=Prices!{col}{r}/Prices!{col}{r - 63}-1", 3: f"=Prices!{col}{r}/Prices!{col}{r - 21}-1",
                         4: f"=STDEV(Returns!{col}{r - 62}:{col}{r})", 5: f"=Prices!{col}{r}/MAX(Prices!{col}{r - 251}:{col}{r})-1",
                         6: f"=LN(SUMPRODUCT(Prices!{col}{r - 19}:{col}{r},Volume!{col}{r - 19}:{col}{r})/20)"}[k]
                put(w, row, 3 + k, f_raw, fmt="0.0000")
                put(w, row, 10 + k, f"=MIN(MAX({raw}{row},{raw}$2),{raw}$3)", fmt="0.0000")
                put(w, row, 17 + k, f"=({win}{row}-AVERAGE({win}$5:{win}${last}))/(STDEV({win}$5:{win}${last})+Inputs!$B$6)", fmt="0.0000")
                put(w, row, 24 + k, f"={z1}{row}-AVERAGEIF($B$5:$B${last},$B{row},{z1}$5:{z1}${last})", fmt="0.0000")
                put(w, row, 31 + k, f"=({neu}{row}-AVERAGE({neu}$5:{neu}${last}))/(STDEV({neu}$5:{neu}${last})+Inputs!$B$6)", fmt="0.0000")
        for i, (s, sec) in enumerate(zip(names, smp["sectors"])):
            put(w, 5 + i, 1, s); put(w, 5 + i, 2, sec)
        w.freeze_panes = "C5"; w.column_dimensions["A"].width = 14; w.column_dimensions["B"].width = 22

    wpy = wb.create_sheet("PythonRef"); put(wpy, 1, 1, "Final z-scores from feature.py on the same sample (static reference)", bold=True)
    head(wpy, 4, ["symbol"] + [f"T1 {k}" for k in FEATS] + [""] + [f"T2 {k}" for k in FEATS])
    for i, s in enumerate(names):
        put(wpy, 5 + i, 1, s)
        for k in range(7):
            put(wpy, 5 + i, 2 + k, float(ref["T1"]["z"][i, k]), inp=True, fmt="0.000000")
            put(wpy, 5 + i, 10 + k, float(ref["T2"]["z"][i, k]), inp=True, fmt="0.000000")

    # ---------- scores / IC / deciles / shortlist ----------
    wsx = wb.create_sheet("Scores_IC")
    pos = {}
    for tag, c0 in (("T1", 1), ("T2", 11)):
        a = lambda o: L(c0 + o)
        put(wsx, 1, c0, f"{tag}: {(smp['t1'] if tag == 'T1' else smp['t2']).date()}", bold=True)
        put(wsx, 2, c0, "Rank IC (Spearman)", bold=True); put(wsx, 3, c0, "Mean fwd return D10 - D1", bold=True)
        sc, rt, e = f"{a(1)}$5:{a(1)}${last}", f"{a(2)}$5:{a(2)}${last}", f"{a(5)}$5:{a(5)}${last}"
        put(wsx, 2, c0 + 2, f"=CORREL({a(3)}5:{a(3)}{last},{a(4)}5:{a(4)}{last})", fmt="0.000000").fill = FILL_KEY
        put(wsx, 3, c0 + 2, f"=AVERAGEIF({a(6)}5:{a(6)}{last},Inputs!$B$7,{a(2)}5:{a(2)}{last})-AVERAGEIF({a(6)}5:{a(6)}{last},1,{a(2)}5:{a(2)}{last})", fmt="0.0000%").fill = FILL_KEY
        head(wsx, 4, ["symbol", "score (ens_equal)", "fwd 21d return", "avg rank score", "avg rank return", "rank (ties by order)", "decile", "shortlist flag (Excel)", "shortlist flag (Python)"], c0)
        for i, s in enumerate(names):
            row = 5 + i; sref = f"{a(1)}{row}"
            put(wsx, row, c0, s)
            put(wsx, row, c0 + 1, float(ref[tag]["score"][i]), inp=True, fmt="0.000000"); put(wsx, row, c0 + 2, float(ref[tag]["ret"][i]), inp=True, fmt="0.0000%")
            for o, col in ((3, a(1)), (4, a(2))):
                rng = f"${col}$5:${col}${last}"; me = f"{col}{row}"
                put(wsx, row, c0 + o, f"=SUMPRODUCT(--({rng}<{me}))+(SUMPRODUCT(--({rng}={me}))+1)/2", fmt="0.0")
            put(wsx, row, c0 + 5, f"=SUMPRODUCT(--($" + a(1) + f"$5:${a(1)}${last}<{sref}))+SUMPRODUCT(--(${a(1)}$5:{sref}={sref}))", fmt="0")
            put(wsx, row, c0 + 6, f"=MAX(1,ROUNDUP(({a(5)}{row}-1)*Inputs!$B$7/(COUNT({e})-1),0))", fmt="0")
            put(wsx, row, c0 + 7, f"=IF(COUNT({e})-{a(5)}{row}+1<=Inputs!$B$8,1,0)", fmt="0")
            put(wsx, row, c0 + 8, int(ref[tag]["flag"][i]), inp=True, fmt="0")
        pos[tag] = dict(ic=f"Scores_IC!{L(c0 + 2)}2", ls=f"Scores_IC!{L(c0 + 2)}3",
                        mism=f"=SUMPRODUCT(--(Scores_IC!{L(c0 + 7)}5:{L(c0 + 7)}{last}<>Scores_IC!{L(c0 + 8)}5:{L(c0 + 8)}{last}))")
    for c in range(1, 20):
        wsx.column_dimensions[L(c)].width = 16
    wsx.freeze_panes = "A5"

    # ---------- cross-check ----------
    wc = wb.create_sheet("CrossCheck"); put(wc, 1, 1, "Excel vs Python vs R", bold=True)
    head(wc, 4, ["Test", "Item", "Excel (live)", "Python", "R", "|Excel-Python|", "|Excel-R|", "Tolerance", "Status"])
    row = 5
    for tag, c0, rc in (("T1", 31, "AE"), ("T2", 31, "AE")):
        for k, fname in enumerate(FEATS):
            col = L(31 + k); pcol = L(2 + k) if tag == "T1" else L(10 + k)
            put(wc, row, 1, "feature z-score"); put(wc, row, 2, f"{tag} {fname}: max |Excel z - Python z| over {N} names")
            put(wc, row, 3, f"=SUMPRODUCT(MAX(ABS(Features_{tag}!{col}5:{col}{last}-PythonRef!{pcol}5:{pcol}{last})))", fmt="0.0E+00")
            put(wc, row, 4, 0, inp=True, fmt="0.0E+00"); put(wc, row, 6, f"=ABS(C{row}-D{row})", fmt="0.0E+00"); put(wc, row, 8, 1e-6, inp=True, fmt="0.0E+00")
            put(wc, row, 9, f'=IF(F{row}<=H{row},"PASS","CHECK")'); row += 1
    for tag in ("T1", "T2"):
        for item, key, fmt in (("rank IC (Spearman)", "ic", "0.000000"), ("mean fwd return D10 - D1", "ls", "0.0000%")):
            dt = str((smp["t1"] if tag == "T1" else smp["t2"]).date())
            put(wc, row, 1, "sample metric"); put(wc, row, 2, f"{tag} {item}"); put(wc, row, 3, "=" + pos[tag][key], fmt=fmt)
            put(wc, row, 4, ref[tag][key], inp=True, fmt=fmt)
            rv = (r_vals or {}).get(("rank_ic_" if key == "ic" else "ls_") + dt)
            if rv is not None:
                put(wc, row, 5, float(rv), inp=True, fmt=fmt)
            put(wc, row, 6, f"=ABS(C{row}-D{row})", fmt="0.0E+00"); put(wc, row, 7, f'=IF(E{row}="","",ABS(C{row}-E{row}))', fmt="0.0E+00")
            put(wc, row, 8, 1e-9, inp=True, fmt="0.0E+00")
            put(wc, row, 9, f'=IF(AND(F{row}<=H{row},OR(E{row}="",G{row}<=H{row})),"PASS","CHECK")'); row += 1
        put(wc, row, 1, "shortlist"); put(wc, row, 2, f"{tag} flags where Excel and Python disagree (top {top_n})")
        put(wc, row, 3, pos[tag]["mism"]); put(wc, row, 4, 0, inp=True); put(wc, row, 6, f"=ABS(C{row}-D{row})"); put(wc, row, 8, 0, inp=True)
        put(wc, row, 9, f'=IF(F{row}<=H{row},"PASS","CHECK")'); row += 1
    put(wc, row + 1, 2, "Summary", bold=True); put(wc, row + 1, 3, f'=COUNTIF(I5:I{row - 1},"PASS")&" of "&COUNTA(I5:I{row - 1})&" checks PASS"', bold=True).fill = FILL_KEY
    put(wc, row + 3, 2, "R column is empty until you run:  Rscript replicate.R   and then  python build_excel_workbook.py  again.")
    for c, wdt in zip("ABCDEFGHI", (18, 62, 16, 16, 16, 16, 16, 12, 10)):
        wc.column_dimensions[c].width = wdt

    wvb = wb.create_sheet("VBA_Compare"); put(wvb, 1, 1, "Testing the VBA functions", bold=True)
    for i, t in enumerate(["1. Alt+F11 -> File -> Import File... -> vba/ValidationFunctions.bas ; save the workbook as .xlsm.",
                           "2. Run the macro SelfTest (Alt+F8). It must say ALL TESTS PASSED.",
                           "3. Type these formulas in the cells shown and compare with the native formulas in Scores_IC:", ""], 2):
        put(wvb, i, 1, t)
    head(wvb, 7, ["Check", "Type this formula (T1 block)", "Must equal"])
    for i, (a_, b_, c_) in enumerate([("Rank IC", f"=RankIC(Scores_IC!B5:B{last},Scores_IC!C5:C{last})", "=Scores_IC!C2"),
                                      ("Decile of the first name", f"=DecileOf(Scores_IC!B5,Scores_IC!B5:B{last})", "=Scores_IC!G5"),
                                      ("Shortlist flag of the first name", f"=ShortlistFlag(Scores_IC!B5,Scores_IC!B5:B{last},Inputs!B8)", "=Scores_IC!H5")], 8):
        put(wvb, i, 1, a_); put(wvb, i, 2, "'" + b_ if False else b_.replace("=", "= ", 1)); put(wvb, i, 3, c_)
    wvb.column_dimensions["A"].width, wvb.column_dimensions["B"].width, wvb.column_dimensions["C"].width = 34, 70, 22

    wb.save(out_path)


# ------------------------------------------------------------------ main
def main(prices, universe, ens, out_path="ZETHETA_Excel_Validation.xlsx", t1="2025-06-30", n_names=40, top_n=10, r_dir="r_validation"):
    smp = select_sample(prices, universe, ens, t1, n_names, top_n)
    print(f"Sample: {len(smp['names'])} names across {len(set(smp['sectors']))} sectors | T1 {smp['t1'].date()} | T2 {smp['t2'].date()}")
    ref = python_reference(smp, ens, top_n)
    Path(r_dir).mkdir(exist_ok=True)
    rows = [pd.DataFrame({"date": str(d.date()), "symbol": smp["names"], "score": ref[t]["score"], "fwd_ret": ref[t]["ret"]})
            for t, d in (("T1", smp["t1"]), ("T2", smp["t2"]))]
    pd.concat(rows).to_csv(Path(r_dir) / "excel_sample_scores.csv", index=False, float_format="%.12g")
    rv = None
    rf = Path(r_dir) / "r_excel_sample.csv"
    if rf.exists():
        rv = dict(pd.read_csv(rf).set_index("name")["r_value"]); print(f"R values found ({len(rv)}) - embedding them")
    else:
        print("R values not found yet (run `Rscript replicate.R`, then run this script again).")
    build(smp, ref, out_path, top_n, rv)
    print(f"Saved {out_path}. Open it in Excel (it recalculates on opening); CrossCheck sheet should show all PASS.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--t1", default="2025-06-30"); ap.add_argument("--names", type=int, default=40)
    ap.add_argument("--top-n", type=int, default=10); a = ap.parse_args()
    pr = pd.read_parquet("data/raw/prices.parquet"); pr["date"] = pd.to_datetime(pr["date"])
    un = pd.read_csv("data/raw/universe.csv")
    en = pd.read_parquet("data/processed/ensemble_scores_test.parquet"); en["date"] = pd.to_datetime(en["date"])
    main(pr, un, en, t1=a.t1, n_names=a.names, top_n=a.top_n)