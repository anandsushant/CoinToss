"""
Shared settings for Phases C onward. Import with:  import config as cfg

Chronological split (same for every phase so comparisons are fair):
    train      : start of feature table .. TRAIN_END
    validation : after TRAIN_END .. VAL_END
    test       : after VAL_END .. end   (touch only for final evaluation)
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_PROCESSED = ROOT / "data" / "processed"
DATA_FEATURES = ROOT / "data" / "features"
OUT_TABLES = ROOT / "outputs" / "tables"
OUT_FIGURES = ROOT / "outputs" / "figures"
OUT_MODELS = ROOT / "outputs" / "models"

for _p in (DATA_PROCESSED, DATA_FEATURES, OUT_TABLES, OUT_FIGURES, OUT_MODELS):
    _p.mkdir(parents=True, exist_ok=True)

TICKERS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ITC.NS", "LT.NS"]

TRAIN_END = "2024-06-30"
VAL_END = "2025-06-30"

RANDOM_STATE = 42
N_WF_FOLDS = 4  # walk-forward folds inside the validation period

# Trading-cost assumption for the economic check (per side, per stock).
# 0.10% covers brokerage, STT and other charges plus slippage. Taxes and
# market impact are simplified into this single number.
COST_PER_SIDE = 0.001
TRADING_DAYS = 252
RISK_FREE_RATE = 0.0  # kept at zero for the Sharpe in Phase C; state this in the report

