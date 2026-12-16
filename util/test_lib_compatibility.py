import yfinance as yf
import ta
import pandas as pd

df = yf.download("TCS.NS", start="2020-12-01", end="2026-12-05",
                 auto_adjust=False, progress=False)
df.columns = df.columns.get_level_values(0)  # flatten the MultiIndex columns

df["rsi"] = ta.momentum.RSIIndicator(df["Close"], window=14).rsi()
df["macd"] = ta.trend.MACD(df["Close"]).macd()
df["atr"] = ta.volatility.AverageTrueRange(
    df["High"], df["Low"], df["Close"], window=14
).average_true_range()
df["obv"] = ta.volume.OnBalanceVolumeIndicator(
    df["Close"], df["Volume"]
).on_balance_volume()

print(df.shape)
print(df[["Close", "Adj Close", "rsi", "macd", "atr", "obv"]].tail())
