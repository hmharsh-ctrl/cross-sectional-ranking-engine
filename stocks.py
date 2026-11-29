"""
Day 2 (expanded): build a 300+ stock universe = today's NIFTY 500, download prices, quality-check.

Run from project root:   python stocks300.py        (takes ~5-10 minutes)
Outputs (same layout as before, so feature.py / day4.py / day5.py work unchanged):
    data/raw/universe.csv        symbol, company, sector
    data/raw/prices.parquet      date, symbol, close (adjusted), volume
    data/raw/quality_report.csv  one row of checks per stock
Your old Nifty-100 files are copied to *_nifty100.* first (useful for the Day 12 universe-robustness test).

Universe source order: local data/raw/ind_nifty500list.csv -> NSE website -> built-in 300-name fallback.
If NSE blocks the download, open the link below in your browser, save it as data/raw/ind_nifty500list.csv, re-run:
    https://archives.nseindia.com/content/indices/ind_nifty500list.csv

LIMITATION (report): this is TODAY'S Nifty 500 -> survivorship bias. Liquidity/history filters are applied
per date inside feature.py (point-in-time), not by picking today's most liquid names.
"""
import io, shutil, time
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yfinance as yf

START = "2015-01-01"
RAW = Path("data/raw"); RAW.mkdir(parents=True, exist_ok=True)
NSE_URL = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
LOCAL_CSV = RAW / "ind_nifty500list.csv"
MIN_ROWS = 300          # drop stocks with less than ~1.2 years of data
BATCH = 25

FALLBACK = """
    RELIANCE HDFCBANK ICICIBANK INFY TCS ITC LT SBIN BHARTIARTL KOTAKBANK
    AXISBANK HINDUNILVR BAJFINANCE MARUTI ASIANPAINT SUNPHARMA TITAN ULTRACEMCO NESTLEIND WIPRO
    HCLTECH TECHM POWERGRID NTPC ONGC COALINDIA TATASTEEL JSWSTEEL ADANIENT ADANIPORTS
    BAJAJFINSV BAJAJ-AUTO M&M EICHERMOT HEROMOTOCO DRREDDY CIPLA DIVISLAB APOLLOHOSP GRASIM
    HINDALCO BPCL INDUSINDBK BRITANNIA TATACONSUM SBILIFE HDFCLIFE SHREECEM UPL PIDILITIND
    DABUR GODREJCP MARICO COLPAL BERGEPAINT HAVELLS SIEMENS ABB BOSCHLTD AMBUJACEM
    ACC DLF GAIL IOC VEDL SAIL NMDC PNB BANKBARODA CANBK
    UNIONBANK IDFCFIRSTB FEDERALBNK BANDHANBNK AUBANK RBLBANK YESBANK INDIANB BANKINDIA IDBI
    CHOLAFIN MUTHOOTFIN MANAPPURAM SHRIRAMFIN LICHSGFIN PFC RECLTD M&MFIN BAJAJHLDNG SBICARD
    ICICIPRULI ICICIGI HDFCAMC MFSL PIIND SRF AARTIIND DEEPAKNTR NAVINFLUOR TATACHEM
    COROMANDEL CHAMBLFERT GNFC UBL MCDOWELL-N VBL JUBLFOOD TRENT PAGEIND BATAINDIA
    RELAXO VGUARD VOLTAS BLUESTARCO WHIRLPOOL CROMPTON POLYCAB KEI FINCABLES DIXON
    CUMMINSIND THERMAX BHEL BEL HAL BEML NBCC IRB NCC KEC
    PNCINFRA ASHOKA KNRCON SOBHA GODREJPROP OBEROIRLTY PRESTIGE BRIGADE PHOENIXLTD MAHLIFE
    SUNTV ZEEL TV18BRDCST SAREGAMA INDIGO SPICEJET TATACOMM IDEA HFCL ITI
    LUPIN AUROPHARMA TORNTPHARM ALKEM BIOCON GLENMARK ZYDUSLIFE IPCALAB AJANTPHARM GRANULES
    LAURUSLABS NATCOPHARM ABBOTINDIA GLAXO PFIZER SANOFI FORTIS METROPOLIS LALPATHLAB SYNGENE
    PERSISTENT COFORGE MPHASIS LTTS OFSS KPITTECH CYIENT TATAELXSI ZENSARTECH BIRLASOFT
    SONATSOFTW MASTEK INTELLECT ECLERX TANLA NEWGEN MOTHERSON BHARATFORG ASHOKLEY TVSMOTOR
    BALKRISIND MRF APOLLOTYRE CEATLTD EXIDEIND ESCORTS SUNDRMFAST ENDURANCE MINDAIND SUPRAJIT
    CESC TORNTPOWER TATAPOWER NHPC SJVN JSWENERGY ADANIPOWER ADANIGREEN ADANIENSOL PETRONET
    IGL MGL GUJGASLTD GSPL OIL HINDPETRO MRPL CASTROLIND GULFOILLUB CHENNPETRO
    JINDALSTEL JSL APLAPOLLO RATNAMANI WELCORP HINDCOPPER NATIONALUM MOIL HINDZINC GMDCLTD
    JKCEMENT RAMCOCEM DALBHARAT JKLAKSHMI HEIDELBERG ORIENTCEM INDIACEM STARCEMENT KAJARIACER CERA
    ASTRAL SUPREMEIND FINOLEXIND FINPIPE PRINCEPIPE CENTURYPLY GREENPLY SOMANYCERA AKZOINDIA KANSAINER
    SYMPHONY ORIENTELEC BAJAJELEC TTKPRESTIG HAWKINCOOK VIPIND SAFARI EMAMILTD JYOTHYLAB GILLETTE
    RADICO TATAINVEST GODREJIND RALLIS BAYERCROP SUMICHEM DHANUKA BASF VINATIORGA ATUL
    BALRAMCHIN TRIVENI EIDPARRY DWARIKESH AVANTIFEED KRBL LTFOODS USHAMART WELSPUNIND TRIDENT
    RAYMOND ARVIND KPRMILL VMART SHOPERSTOP ABFRL TCNSBRANDS MCX CAMS IEX
    CRISIL CDSL CREDITACC ABCAPITAL JMFINANCIAL MOTILALOFS CHOLAHLDNG SUNDARMFIN POONAWALLA EQUITASBNK
""".split()


def load_universe() -> pd.DataFrame:
    if LOCAL_CSV.exists():
        print(f"Using local file {LOCAL_CSV}")
        raw = pd.read_csv(LOCAL_CSV, encoding="utf-8-sig")
    else:
        try:
            r = requests.get(NSE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
            r.raise_for_status()
            text = r.text.lstrip("\ufeff")
            LOCAL_CSV.write_text(text, encoding="utf-8")
            raw = pd.read_csv(io.StringIO(text))
            print("Downloaded Nifty 500 list from NSE")
        except Exception as e:
            print(f"!! NSE download failed ({e}).")
            print(f"   Using built-in fallback of {len(FALLBACK)} symbols; sectors will be 'Unknown'.")
            print(f"   Better: save {NSE_URL} as {LOCAL_CSV} and re-run.")
            return pd.DataFrame({"symbol": FALLBACK, "company": FALLBACK, "sector": "Unknown"})
    raw = raw.rename(columns={"Company Name": "company", "Industry": "sector", "Symbol": "symbol"})
    uni = raw[["symbol", "company", "sector"]].copy()
    uni["symbol"] = uni["symbol"].astype(str).str.strip()
    return uni.drop_duplicates("symbol").reset_index(drop=True)


def extract(df: pd.DataFrame, ticker: str):
    if isinstance(df.columns, pd.MultiIndex):
        if ticker not in df.columns.get_level_values(0):
            return None
        d = df[ticker]
    else:
        d = df
    if not {"Close", "Volume"}.issubset(d.columns):
        return None
    d = d[["Close", "Volume"]].dropna(subset=["Close"])
    if d.empty:
        return None
    idx = pd.to_datetime(d.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out = pd.DataFrame({"date": idx.normalize(), "symbol": ticker.replace(".NS", ""),
                        "close": d["Close"].to_numpy(dtype=float),
                        "volume": d["Volume"].fillna(0).to_numpy(dtype=float)})
    return out[out["close"] > 0]


def download_prices(symbols):
    tickers = [s + ".NS" for s in symbols]
    frames, failed = [], []
    for i in range(0, len(tickers), BATCH):
        batch = tickers[i:i + BATCH]
        print(f"Downloading {i + 1}-{i + len(batch)} of {len(tickers)} ...")
        df = None
        for attempt in range(2):
            try:
                df = yf.download(batch, start=START, auto_adjust=True, group_by="ticker",
                                 progress=False, threads=True)
                break
            except Exception as e:
                print(f"  batch error ({e}); retry in 10s"); time.sleep(10)
        if df is None:
            failed += batch; continue
        for t in batch:
            one = extract(df, t)
            if one is None:
                failed.append(t)
            else:
                frames.append(one)
        time.sleep(2)
    panel = pd.concat(frames, ignore_index=True)
    panel = panel.drop_duplicates(["date", "symbol"]).sort_values(["symbol", "date"]).reset_index(drop=True)
    return panel, failed


def quality_report(panel: pd.DataFrame) -> pd.DataFrame:
    calendar = pd.DatetimeIndex(sorted(panel["date"].unique()))
    rows = []
    for sym, g in panel.groupby("symbol"):
        g = g.sort_values("date")
        first = g["date"].iloc[0]
        expected = int((calendar >= first).sum())
        gaps = g["date"].diff().dt.days.dropna()
        ret = g["close"].pct_change().abs().dropna()
        r = dict(symbol=sym, first_date=first.date(), n_rows=len(g),
                 coverage=round(len(g) / max(expected, 1), 3),
                 max_gap_days=int(gaps.max()) if len(gaps) else 0,
                 zero_vol_days=int((g["volume"] == 0).sum()),
                 n_jumps_25pct=int((ret > 0.25).sum()),
                 max_abs_ret=round(float(ret.max()), 3) if len(ret) else 0.0)
        reasons = []
        if r["coverage"] < 0.90: reasons.append("missing_days")
        if r["max_gap_days"] > 10: reasons.append("long_gap")
        if r["n_jumps_25pct"] > 2: reasons.append("many_big_jumps")
        if r["zero_vol_days"] > 20: reasons.append("zero_volume")
        r["flag"] = bool(reasons); r["reason"] = "|".join(reasons)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    # keep the old Nifty-100 files for later robustness tests
    for old, new in [("prices.parquet", "prices_nifty100.parquet"), ("universe.csv", "universe_nifty100.csv")]:
        if (RAW / old).exists() and not (RAW / new).exists():
            shutil.copy(RAW / old, RAW / new); print(f"Backed up {old} -> {new}")

    uni = load_universe()
    print(f"Universe list: {len(uni)} symbols")
    panel, failed = download_prices(uni["symbol"].tolist())

    counts = panel.groupby("symbol").size()
    short = counts[counts < MIN_ROWS].index.tolist()
    panel = panel[~panel["symbol"].isin(short)]
    uni = uni[uni["symbol"].isin(panel["symbol"].unique())]

    qr = quality_report(panel)
    panel.to_parquet(RAW / "prices.parquet", index=False)
    uni.to_csv(RAW / "universe.csv", index=False)
    qr.to_csv(RAW / "quality_report.csv", index=False)
    pd.Series(failed, name="failed").to_csv(RAW / "failed_tickers.csv", index=False)

    print(f"\nSaved {panel['symbol'].nunique()} stocks, {len(panel):,} rows "
          f"({panel['date'].min().date()} -> {panel['date'].max().date()})")
    print(f"Download failed: {len(failed)} | dropped (<{MIN_ROWS} rows): {len(short)}")
    print(f"Flagged by quality checks: {int(qr['flag'].sum())} of {len(qr)}")
    print(qr[qr["flag"]].sort_values("max_abs_ret", ascending=False).head(15).to_string(index=False))
    print("\nSectors:", uni["sector"].nunique(), "| next: python feature.py")


if __name__ == "__main__":
    main()