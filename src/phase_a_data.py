"""
Phase A: data acquisition, cleaning and exploration.

Outputs: Output of this py script are stored in the following files of the project directory.
    data/<TICKER>.csv        clean per-stock data with returns
    data/panel.csv           combined panel (Date index, Ticker column)
    data/quality_report.csv  one row per stock with data-quality checks
    data/return_summary.csv  return distribution summary per stock
    plots/<TICKER>.png       price, returns, rolling volatility, volume

Modelling price series: Adj Close (used for returns).
Raw Close is kept for reference and for price-based indicators.

For this project, I have chosen to follow and monitor 5 tickers i.e. RELIANCE.NS, TCS.NS, HDFCBANK.NS, ITC.NS and LT.NS.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- config
TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "ITC.NS",
    "LT.NS",
]
START = "2020-12-01"
END = "2026-12-05"  # end date is exclusive
PRICE_COLS = ["Open", "High", "Low", "Close", "Adj Close"]
ALL_COLS = PRICE_COLS + ["Volume"]
ROLL_WINDOW = 21  # trading days for rolling volatility

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
PLOT_DIR = ROOT / "outputs" / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- download
def download_one(ticker: str) -> pd.DataFrame | None:
    """Download one ticker and return a flat-column DataFrame, or None."""
    df = yf.download(
        ticker, start=START, end=END, auto_adjust=False, progress=False
    )
    if df is None or df.empty:
        print(f"[warn] no data returned for {ticker}")
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[ALL_COLS].copy()
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"
    df["Ticker"] = ticker
    return df


# ---------------------------------------------------------------- checks
def quality_report(df: pd.DataFrame, ticker: str) -> dict:
    """Run the Phase A checks on the RAW download, before cleaning."""
    vol = df["Volume"]
    vol_median = vol.rolling(60, min_periods=20).median()
    gaps = df.index.to_series().diff().dt.days.dropna()
    return {
        "ticker": ticker,
        "first_date": df.index.min().date(),
        "last_date": df.index.max().date(),
        "rows": len(df),
        "duplicate_dates": int(df.index.duplicated().sum()),
        "missing_values": int(df[ALL_COLS].isna().sum().sum()),
        "nonpositive_prices": int((df[PRICE_COLS] <= 0).sum().sum()),
        "zero_volume_days": int((vol == 0).sum()),
        "volume_spikes_gt5x_median": int((vol > 5 * vol_median).sum()),
        "longest_gap_calendar_days": int(gaps.max()) if len(gaps) else 0,
        "close_vs_adj_close_first_day_pct": round(
            100 * (df["Close"].iloc[0] / df["Adj Close"].iloc[0] - 1), 2
        ),
    }


# ---------------------------------------------------------------- cleaning
def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Sort, drop duplicates and invalid rows, add returns. No filling."""
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    df = df.dropna(subset=PRICE_COLS)
    df = df[(df[PRICE_COLS] > 0).all(axis=1)]
    # Zero-volume days are kept (and counted in the report), not dropped.
    df["ret_simple"] = df["Adj Close"].pct_change()
    df["ret_log"] = np.log(df["Adj Close"]).diff()
    df["roll_vol_21d_ann"] = (
        df["ret_log"].rolling(ROLL_WINDOW).std() * np.sqrt(252)
    )
    return df


# ---------------------------------------------------------------- plots
def plot_stock(df: pd.DataFrame, ticker: str) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    axes[0].plot(df.index, df["Adj Close"], lw=1)
    axes[0].set_title(f"{ticker}: Adj Close")
    axes[1].plot(df.index, df["ret_simple"], lw=0.6)
    axes[1].set_title("Daily simple return")
    axes[2].plot(df.index, df["roll_vol_21d_ann"], lw=1)
    axes[2].set_title(f"Rolling {ROLL_WINDOW}-day volatility (annualised)")
    axes[3].bar(df.index, df["Volume"], width=1.0)
    axes[3].set_title("Volume")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / f"{ticker}.png", dpi=110)
    plt.close(fig)

# --------------------------------------------------------------- weekend check
def plot_distributions(panel: pd.DataFrame) -> None:
    for ticker, g in panel.groupby("Ticker"):
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
        axes[0].hist(g["Adj Close"], bins=40)
        axes[0].set_title(f"{ticker}: Adj Close")
        axes[1].hist(g["ret_simple"].dropna(), bins=60)
        axes[1].set_title("Daily simple return")
        axes[2].hist(np.log1p(g["Volume"]), bins=40)
        axes[2].set_title("log(1 + Volume)")
        fig.tight_layout()
        fig.savefig(PLOT_DIR / f"{ticker}_distributions.png", dpi=110)
        plt.close(fig)




# ---------------------------------------------------------------- main
def main() -> None:
    reports, clean_frames, summaries = [], [], []

    for ticker in TICKERS:
        print(f"Downloading {ticker} ...")
        raw = download_one(ticker)
        if raw is None:
            continue

        reports.append(quality_report(raw, ticker))
        df = clean(raw)
        df.to_csv(DATA_DIR / f"{ticker}.csv")
        clean_frames.append(df)
        plot_stock(df, ticker)

        r = df["ret_simple"].dropna()
        summaries.append(
            {
                "ticker": ticker,
                "mean_daily": r.mean(),
                "std_daily": r.std(),
                "skew": r.skew(),
                "excess_kurtosis": r.kurt(),
                "min": r.min(),
                "max": r.max(),
                "share_up_days": (r > 0).mean(),
            }
        )

    if not clean_frames:
        raise SystemExit("No data downloaded. Check tickers and network.")

    panel = pd.concat(clean_frames).sort_index()
    panel.to_csv(DATA_DIR / "panel.csv")
    plot_distributions(panel)
    n_weekend = int((panel.index.dayofweek >= 5).sum())
    print(f"Rows dated on a weekend: {n_weekend}")

    report = pd.DataFrame(reports)
    report.to_csv(DATA_DIR / "quality_report.csv", index=False)
    pd.DataFrame(summaries).to_csv(DATA_DIR / "return_summary.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    print("\nData-quality report:")
    print(report.to_string(index=False))

    # Check every stock covers the same window.
    starts = report["first_date"].nunique()
    ends = report["last_date"].nunique()
    if starts > 1 or ends > 1:
        print("\n[warn] Stocks do not share the same first/last date. ")
    else:
        print("\nAll stocks share the same first and last date.")

    print(f"\nPanel shape: {panel.shape}")
    print(f"Files saved in {DATA_DIR}/ and {PLOT_DIR}/")


if __name__ == "__main__":
    main()
