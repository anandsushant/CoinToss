"""
Phase B: technical indicator engineering and target definition.

Input : data/processed/panel.csv           (output from Phase A)
Output: data/features/features.csv         (features and target for per stock-day)
        outputs/tables/indicator_documentation.csv

Decision timing: the prediction is made AFTER the close on day t, using only
information up to and including day t. The target is the move on day t+1:
    y_target = 1 if AdjClose(t+1) > AdjClose(t) else 0

Column naming:
    y_target, y_next_ret  -> labels.
    everything else except Ticker -> candidate features, all known at close of t.

Price basis: Open/High/Low are scaled by (Adj Close / Close) so that OHLC are all
on the same dividend- and split-adjusted basis as Adj Close.

Features are scale-free (ratios, percentages, bounded oscillators) so they are
comparable across stocks in a pooled model and are not trending price levels.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import ta

ROOT = Path(__file__).resolve().parent.parent
IN_FILE = ROOT / "data" / "processed" / "panel.csv"
FEAT_DIR = ROOT / "data" / "features"
TABLE_DIR = ROOT / "outputs" / "tables"
FEAT_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build features and target for ONE stock. df must be that stock only."""
    df = df.sort_index().copy()

    # Put O/H/L on the same adjusted basis as Adj Close.
    factor = df["Adj Close"] / df["Close"]
    o = df["Open"] * factor
    h = df["High"] * factor
    l = df["Low"] * factor
    c = df["Adj Close"]
    v = df["Volume"].astype(float)

    out = pd.DataFrame(index=df.index)
    out["Ticker"] = df["Ticker"]

    # ---------------- Trend
    for n in (10, 20, 50, 100, 200):
        sma = c.rolling(n).mean()
        out[f"close_sma{n}_ratio"] = c / sma - 1
    for n in (12, 26):
        ema = ta.trend.EMAIndicator(c, window=n).ema_indicator()
        out[f"close_ema{n}_ratio"] = c / ema - 1
    macd = ta.trend.MACD(c, window_slow=26, window_fast=12, window_sign=9)
    out["macd_pct"] = macd.macd() / c
    out["macd_signal_pct"] = macd.macd_signal() / c
    out["macd_hist_pct"] = macd.macd_diff() / c
    out["adx_14"] = ta.trend.ADXIndicator(h, l, c, window=14).adx()

    # ---------------- Momentum
    out["rsi_14"] = ta.momentum.RSIIndicator(c, window=14).rsi()
    out["roc_10"] = ta.momentum.ROCIndicator(c, window=10).roc()
    stoch = ta.momentum.StochasticOscillator(h, l, c, window=14, smooth_window=3)
    out["stoch_k_14"] = stoch.stoch()
    out["stoch_d_3"] = stoch.stoch_signal()
    out["williams_r_14"] = ta.momentum.WilliamsRIndicator(
        h, l, c, lbp=14
    ).williams_r()

    # ---------------- Volatility
    bb = ta.volatility.BollingerBands(c, window=20, window_dev=2)
    out["bb_pctb_20"] = bb.bollinger_pband()
    out["bb_width_20"] = bb.bollinger_wband()
    out["bb_upper_dist"] = bb.bollinger_hband() / c - 1
    out["bb_lower_dist"] = bb.bollinger_lband() / c - 1
    atr = ta.volatility.AverageTrueRange(h, l, c, window=14).average_true_range()
    out["atr_14_pct"] = atr / c
    ret1 = c.pct_change()
    out["ret_std_20"] = ret1.rolling(20).std()

    # ---------------- Volume / price-volume
    obv = ta.volume.OnBalanceVolumeIndicator(c, v).on_balance_volume()
    vol_ma20 = v.rolling(20).mean()
    out["obv_chg_10_norm"] = (obv - obv.shift(10)) / vol_ma20
    out["vol_ratio_20"] = v / vol_ma20
    out["vol_chg_1"] = np.log1p(v).diff()  # log1p avoids inf on zero-volume days
    out["mfi_14"] = ta.volume.MFIIndicator(h, l, c, v, window=14).money_flow_index()

    # ---------------- Return and risk
    out["ret_lag1"] = ret1
    out["ret_lag5"] = c.pct_change(5)
    out["ret_lag20"] = c.pct_change(20)
    drawdown = c / c.rolling(20).max() - 1
    out["mdd_20"] = drawdown.rolling(20).min()
    out["gap_ret"] = o / c.shift(1) - 1  # open(t) vs close(t-1), already known at t
    out["open_close_ret"] = c / o - 1 # intraday move, known at the close of t
    # ---------------- Labels (look forward by one day, by design)
    next_close = c.shift(-1)
    out["y_target"] = np.where(next_close.isna(), np.nan, (next_close > c).astype(float))
    out["y_next_ret"] = next_close / c - 1

    return out


def indicator_documentation() -> pd.DataFrame:
    rows = [
        ("close_sma{10,20,50,100,200}_ratio", "Trend", "AdjClose / SMA(n) - 1", "10,20,50,100,200",
         "How far price sits above or below its average. Positive means an uptrend over that horizon."),
        ("close_ema{12,26}_ratio", "Trend", "AdjClose / EMA(n) - 1", "12,26",
         "Same idea as SMA ratio but weights recent prices more."),
        ("macd_pct, macd_signal_pct, macd_hist_pct", "Trend", "(EMA12 - EMA26) / price; signal = EMA9 of MACD; hist = MACD - signal", "12,26,9",
         "Trend direction and acceleration. A positive histogram means upward momentum is strengthening."),
        ("adx_14", "Trend", "Average Directional Index (ta library)", "14",
         "Trend strength regardless of direction. Above about 25 suggests a strong trend."),
        ("rsi_14", "Momentum", "RSI = 100 - 100/(1+RS), RS = avg gain / avg loss", "14",
         "Overbought above about 70, oversold below about 30."),
        ("roc_10", "Momentum", "(Close / Close(t-10) - 1) * 100", "10",
         "Speed of recent price change."),
        ("stoch_k_14, stoch_d_3", "Momentum", "%K = (C - Low14) / (High14 - Low14) * 100; %D = 3-day SMA of %K", "14,3",
         "Where the close sits in its recent range. Near 100 means closing at the highs."),
        ("williams_r_14", "Momentum", "(High14 - C) / (High14 - Low14) * -100", "14",
         "Inverse of stochastic %K. Near 0 is overbought, near -100 is oversold."),
        ("bb_pctb_20, bb_width_20, bb_upper_dist, bb_lower_dist", "Volatility", "Bands = SMA20 +/- 2 std; %B = position within bands; width = (upper - lower) / middle", "20",
         "Price position within its normal range, and how wide that range is."),
        ("atr_14_pct", "Volatility", "ATR(14) / price; ATR = smoothed average of true range", "14",
         "Typical daily price range as a share of price."),
        ("ret_std_20", "Volatility", "Rolling std of daily simple returns", "20",
         "Recent realised volatility. Volatility tends to cluster."),
        ("obv_chg_10_norm", "Volume", "(OBV(t) - OBV(t-10)) / 20-day average volume", "10,20",
         "Whether volume has been flowing into up days or down days. Normalised because raw OBV is a trending level."),
        ("vol_ratio_20", "Volume", "Volume / 20-day average volume", "20",
         "Unusual activity. High values often accompany news."),
        ("vol_chg_1", "Volume", "log(1 + Volume) day-over-day difference", "1",
         "One-day change in trading activity. log1p handles zero-volume days."),
        ("mfi_14", "Volume", "Money Flow Index: RSI-style ratio using typical price * volume", "14",
         "Volume-weighted overbought/oversold. Above 80 is overbought, below 20 oversold."),
        ("ret_lag1, ret_lag5, ret_lag20", "Return/risk", "Simple return over the past 1, 5, 20 days, ending at t", "1,5,20",
         "Short, medium and monthly momentum or reversal."),
        ("mdd_20", "Return/risk", "Rolling min over 20 days of (Close / rolling 20-day max - 1)", "20",
         "Worst peak-to-trough fall in the last month."),
        ("gap_ret", "Return/risk", "Open(t) / Close(t-1) - 1, on adjusted prices", "1",
         "Overnight gap. Reflects news since the previous close."),
        ("open_close_ret", "Return/risk", "AdjClose(t) / AdjOpen(t) - 1", "1", "Intraday move. Shows whether buyers or sellers won the session."),
        ("y_target", "Label", "1 if AdjClose(t+1) > AdjClose(t), else 0", "forward 1 day",
         "Next-session direction. NOT a feature."),
        ("y_next_ret", "Label", "AdjClose(t+1) / AdjClose(t) - 1", "forward 1 day",
         "Used only to evaluate strategies and transaction costs."),
    ]
    return pd.DataFrame(
        rows, columns=["indicator", "family", "formula", "lookback_days", "intuition"]
    )


def main() -> None:
    if not IN_FILE.exists():
        raise SystemExit(f"{IN_FILE} not found. phase_a_data.py should be ran first.")

    panel = pd.read_csv(IN_FILE, index_col="Date", parse_dates=True)

    frames, drop_log = [], []
    for ticker, g in panel.groupby("Ticker"):
        feats = build_features(g)
        n_before = len(feats)
        feats = feats.replace([np.inf, -np.inf], np.nan)
        # Rolling windows (up to 200 days) and the last row (no t+1) are dropped.
        # No back-filling or forward-filling.
        feats = feats.dropna()
        drop_log.append((ticker, n_before, len(feats), n_before - len(feats)))
        frames.append(feats)

    features = pd.concat(frames).sort_index()
    features["y_target"] = features["y_target"].astype(int)
    features.to_csv(FEAT_DIR / "features.csv")
    indicator_documentation().to_csv(
        TABLE_DIR / "indicator_documentation.csv", index=False
    )

    print("Rows per stock (before, after, dropped):")
    for t, b, a, d in drop_log:
        print(f"  {t:14s} {b:5d} {a:5d} {d:4d}")
    print(f"\nFeature table shape: {features.shape}")
    print(f"First date: {features.index.min().date()}  "
          f"Last date: {features.index.max().date()}")
    n_feat = len([c for c in features.columns if c != "Ticker" and not c.startswith("y_")])
    print(f"Number of candidate features: {n_feat}")
    print("\nClass balance (share of UP days) per stock:")
    print(features.groupby("Ticker")["y_target"].mean().round(3).to_string())
    print(f"\nSaved: {FEAT_DIR / 'features.csv'}")
    print(f"Saved: {TABLE_DIR / 'indicator_documentation.csv'}")


if __name__ == "__main__":
    main()

