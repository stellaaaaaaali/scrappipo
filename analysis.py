import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

CSV_PATH = "C:\\Users\\stellali\\Downloads\\ipo\\HKIPO_market cap track copy.csv"

df = pd.read_csv(CSV_PATH, encoding="utf-8-sig", dtype={"Item Code": str})

# Clean column names and deduplicate (two cols named "3month-3month change")
clean_cols = []
seen = {}
for col in df.columns:
    c = col.strip()
    if c in seen:
        seen[c] += 1
        clean_cols.append(f"{c}_{seen[c]}")
    else:
        seen[c] = 0
        clean_cols.append(c)
df.columns = clean_cols

# Column name constants
COL_CODE    = "Item Code"
COL_DATE    = "Date of List"
COL_MCAP    = "MarketCap (T0)"
COL_IPO     = "IPO Subscription Price"
COL_T60     = "Open Price (T+60)"
COL_CHG1    = "3month-3month change"     # T0 → T+60
COL_T120    = "Open Price (T+120)"
COL_T30     ="OpenPrice(T30)"
COL_DAYS    = "Trading Days Listed"
COL_BETA    = "Beta as the day data crapped"


def to_ticker(code) -> str:
    """Convert raw code (e.g. '06082' or '2627') to '6082.HK'."""
    return str(int(float(str(code).strip()))).zfill(4) + ".HK"


def parse_list_date(date_str) -> datetime:
    return datetime.strptime(str(date_str).strip(), "%d/%m/%y")


def fetch_history(ticker, sym, list_date, today):
    """Try multiple yfinance methods; return the one with the most rows."""
    end = (today + timedelta(days=1)).strftime("%Y-%m-%d")
    start = list_date.strftime("%Y-%m-%d")
    candidates = []

    # Method 1: period="max"
    try:
        h = ticker.history(period="max", auto_adjust=True)
        if not h.empty:
            h = h[h.index.date >= list_date.date()]
        candidates.append(("period=max", h))
    except Exception as e:
        print(f"  [{sym}] period=max failed: {e}")

    # Method 2: explicit start/end
    try:
        h = ticker.history(start=start, end=end, interval="1d", auto_adjust=True)
        candidates.append(("start/end", h))
    except Exception as e:
        print(f"  [{sym}] start/end failed: {e}")

    # Method 3: yf.download() — different code path inside yfinance
    try:
        h = yf.download(sym, start=start, end=end, auto_adjust=True,
                        progress=False, threads=False)
        if isinstance(h.columns, pd.MultiIndex):
            h.columns = h.columns.get_level_values(0)
        candidates.append(("download", h))
    except Exception as e:
        print(f"  [{sym}] download failed: {e}")

    # Pick the candidate with the most rows
    candidates = [(name, h) for name, h in candidates if h is not None and not h.empty]
    if not candidates:
        return pd.DataFrame()
    name, best = max(candidates, key=lambda x: len(x[1]))
    print(f"  [{sym}] using {name} ({len(best)} rows)")
    return best


def calc_beta(stock_hist, hsi_hist, min_days=30):
    """Beta = Cov(stock_returns, hsi_returns) / Var(hsi_returns), aligned by date."""
    if stock_hist.empty or hsi_hist.empty or len(stock_hist) < min_days:
        return None
    s = stock_hist["Close"].copy()
    s.index = s.index.tz_localize(None) if s.index.tz else s.index
    h = hsi_hist["Close"].copy()
    h.index = h.index.tz_localize(None) if h.index.tz else h.index

    df_ret = pd.concat([s.pct_change(), h.pct_change()], axis=1, join="inner").dropna()
    df_ret.columns = ["stock", "hsi"]
    if len(df_ret) < min_days:
        return None
    cov = df_ret["stock"].cov(df_ret["hsi"])
    var = df_ret["hsi"].var()
    if var == 0:
        return None
    return cov / var


today = datetime.today()

# Fetch HSI once for beta calculation fallback
print("Fetching ^HSI for beta calculation...")
hsi_hist = yf.Ticker("^HSI").history(period="2y", auto_adjust=True)
print(f"  HSI rows: {len(hsi_hist)}")

for idx, row in df.iterrows():
    sym = to_ticker(row[COL_CODE])
    try:
        list_date = parse_list_date(row[COL_DATE])
    except Exception:
        print(f"[SKIP] Bad date for {sym}: {row[COL_DATE]}")
        continue

    # Need at least listing day data
    if list_date > today:
        print(f"[FUTURE] {sym} lists {list_date.date()} — skipping")
        continue

    ticker = yf.Ticker(sym)
    hist = fetch_history(ticker, sym, list_date, today)

    if hist.empty:
        print(f"[NO DATA] {sym}")
        continue

    n = len(hist)
    df.at[idx, COL_DAYS] = n

    # --- T+0: listing day open ---
    t0_open = float(hist.iloc[0]["Open"])
    df.at[idx, COL_IPO] = round(t0_open, 4)

    # --- MarketCap (T0): shares at listing × T0 open ---
    info = ticker.info
    shares = None
    try:
        shares_hist = ticker.get_shares_full(start=list_date.strftime("%Y-%m-%d"))
        if shares_hist is not None and not shares_hist.empty:
            # Pick the first available entry on or after listing date
            shares = int(shares_hist.iloc[0])
    except Exception:
        pass
    if shares is None:
        shares = info.get("sharesOutstanding") 
        print("use current out standing") # fallback: current snapshot
    if shares:
        df.at[idx, COL_MCAP] = round(shares * t0_open, 0)


    # ---T+30 ---
    t30_open=None
    if n>30:
        t30_open=float(hist.iloc[30]["Open"])
        df.at[idx, COL_T30] = round(t30_open, 4)
    # --- T+60 ---
    t60_open = None
    if n > 60:
        t60_open = float(hist.iloc[60]["Open"])
        df.at[idx, COL_T60] = round(t60_open, 4)
        df.at[idx, COL_CHG1] = round((t60_open - t0_open) / t0_open, 6)

    # --- T+120 ---
    if n > 120 and t60_open is not None:
        t120_open = float(hist.iloc[120]["Open"])
        df.at[idx, COL_T120] = round(t120_open, 4)


    # --- Beta: try info first, fall back to calculated beta vs HSI ---
    beta = info.get("beta")
    if beta is None:
        beta = calc_beta(hist, hsi_hist)
        if beta is not None:
            print(f"  [{sym}] beta calculated from HSI: {beta:.4f}")
    if beta is not None:
        df.at[idx, COL_BETA] = round(float(beta), 4)
    else:
        print(f"[NO BETA] {sym}")

    print(
        f"[OK] {sym:10s} | T0={t0_open:.3f} "
        f"| T60={f'{t60_open:.3f}' if t60_open is not None else 'N/A'} "
        f"| rows={n}"
    )

    



df.to_csv(CSV_PATH, index=False)
print("\nSaved →", CSV_PATH)
