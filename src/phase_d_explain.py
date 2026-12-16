"""
Phase D: Technical indicators.

Input : data/features/features.csv
Output: outputs/tables/indicator_ranking.csv
        outputs/tables/correlated_pairs.csv
        outputs/tables/feature_selection_check.csv
        outputs/tables/frozen_features.json     (Phase E reads this)
        outputs/figures/shap_bar.png, shap_beeswarm.png,
        outputs/figures/shap_waterfall_{up,down,uncertain}.png,
        outputs/figures/correlation_heatmap.png
"""

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

import config as cfg
from phase_c_models import embargo_mask, load_features, score

CORR_THRESHOLD = 0.85   # drop an indicator if |corr| with a better-ranked one exceeds this
N_FINAL = 10            # size of the frozen set
MIN_NONZERO_L1 = 8      # smallest L1 penalty that keeps at least this many indicators
N_RFE = 12              # indicators RFE keeps
C_GRID = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]

# (name prefix, family, short business explanation). First match wins.
EXPLAIN = [
    ("close_sma", "Trend", "How far price sits above or below its n-day average. Positive means price is above trend."),
    ("close_ema", "Trend", "Like the SMA ratio but weights recent days more, so it reacts faster."),
    ("macd_hist", "Trend", "Gap between MACD and its signal line. Shows whether trend momentum is speeding up or fading."),
    ("macd_signal", "Trend", "Smoothed MACD. A slower read on the medium-term trend."),
    ("macd", "Trend", "Difference between fast and slow averages. Positive means short-term trend is above long-term."),
    ("adx", "Trend", "Strength of the trend regardless of direction. High means a strong trend is in place."),
    ("rsi", "Momentum", "Balance of recent gains and losses. Very high looks overbought, very low looks oversold."),
    ("roc", "Momentum", "Percentage price change over the last 10 days. Raw recent momentum."),
    ("stoch", "Momentum", "Where the close sits in its recent high-low range. Near 100 means closing at the highs."),
    ("williams", "Momentum", "Inverse of the stochastic reading. Near 0 is overbought, near -100 oversold."),
    ("bb_pctb", "Volatility", "Position of price inside its Bollinger Bands. Above 1 means above the upper band."),
    ("bb_width", "Volatility", "Width of the bands relative to price. Wide means the market has been volatile."),
    ("bb_upper", "Volatility", "Distance from price to the upper band. Small means price is stretched upward."),
    ("bb_lower", "Volatility", "Distance from price to the lower band. Small means price is stretched downward."),
    ("atr", "Volatility", "Typical daily price range as a share of price. A measure of how much the stock moves."),
    ("ret_std", "Volatility", "Standard deviation of recent daily returns. Volatility tends to cluster."),
    ("obv", "Volume", "Net volume flow over 10 days. Positive means volume has favoured up days."),
    ("vol_ratio", "Volume", "Today's volume versus its 20-day average. High values often come with news."),
    ("vol_chg", "Volume", "One-day change in trading activity."),
    ("mfi", "Volume", "Volume-weighted overbought/oversold reading. Like RSI but includes volume."),
    ("ret_lag", "Return/risk", "Past return over 1, 5 or 20 days. Captures short-term momentum or reversal."),
    ("mdd", "Return/risk", "Worst peak-to-trough fall in the last 20 days."),
    ("gap_ret", "Return/risk", "Overnight gap from yesterday's close to today's open. Reflects news since the close."),
    ("open_close", "Return/risk", "Intraday move from open to close. Shows who won the session."),
]


def describe(name):
    for prefix, family, text in EXPLAIN:
        if name.startswith(prefix):
            return family, text
    return "Other", ""


def make_xgb():
    # Same settings as Phase C so results are comparable.
    return XGBClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=10, eval_metric="logloss",
        n_jobs=-1, random_state=cfg.RANDOM_STATE,
    )


def save_current_fig(path):
    plt.gcf().savefig(path, dpi=110, bbox_inches="tight")
    plt.close("all")


def main():
    df, num_cols = load_features()
    df = df[df.index <= cfg.VAL_END]  # test period is never used in this phase

    dates = df.index.unique().sort_values()
    val_dates = dates[dates > cfg.TRAIN_END]
    val_start = val_dates[0]
    train_mask = embargo_mask(df, val_start)
    # Last validation day dropped: its label uses a test-period close.
    val_mask = (df.index >= val_start) & (df.index < val_dates[-1])

    Xtr, ytr = df.loc[train_mask, num_cols], df.loc[train_mask, "y_target"]
    Xva, yva = df.loc[val_mask, num_cols], df.loc[val_mask, "y_target"]
    val_tickers = df.loc[val_mask, "Ticker"]
    print(f"Train rows {len(Xtr)}  Validation rows {len(Xva)}  Features {len(num_cols)}")
    print(f"Train ends {Xtr.index.max().date()}, validation "
          f"{Xva.index.min().date()} .. {Xva.index.max().date()}")

    # ---------------------------------------------- 1. SHAP on XGBoost
    xgb = make_xgb().fit(Xtr, ytr)
    explainer = shap.TreeExplainer(xgb)
    sv = explainer(Xva)
    shap_mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=num_cols)

    direction = {}
    for j, f in enumerate(num_cols):
        r = pd.Series(Xva[f].values).corr(pd.Series(sv.values[:, j]), method="spearman")
        if pd.isna(r) or abs(r) < 0.1:
            direction[f] = "no clear direction"
        elif r > 0:
            direction[f] = "higher value pushes toward UP"
        else:
            direction[f] = "higher value pushes toward DOWN"

    shap.plots.bar(sv, max_display=15, show=False)
    save_current_fig(cfg.OUT_FIGURES / "shap_bar.png")
    shap.plots.beeswarm(sv, max_display=15, show=False)
    save_current_fig(cfg.OUT_FIGURES / "shap_beeswarm.png")

    proba_val = xgb.predict_proba(Xva)[:, 1]
    picks = {
        "up": int(np.argmax(proba_val)),
        "down": int(np.argmin(proba_val)),
        "uncertain": int(np.argmin(np.abs(proba_val - 0.5))),
    }
    print("\nIndividual predictions explained with SHAP waterfall plots:")
    for label, i in picks.items():
        shap.plots.waterfall(sv[i], max_display=12, show=False)
        save_current_fig(cfg.OUT_FIGURES / f"shap_waterfall_{label}.png")
        print(f"  {label:9s} {Xva.index[i].date()} {val_tickers.iloc[i]:12s} "
              f"P(UP) = {proba_val[i]:.3f}  actual = {'UP' if yva.iloc[i] == 1 else 'DOWN'}")

    # ---------------------------------------------- 2. L1 logistic regression
    scaler = StandardScaler().fit(Xtr)  # fitted on training rows only
    Ztr = pd.DataFrame(scaler.transform(Xtr), columns=num_cols, index=Xtr.index)

    l1_model, chosen_C = None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for C in C_GRID:
            m = LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=2000)
            m.fit(Ztr, ytr)
            l1_model, chosen_C = m, C
            if int((m.coef_[0] != 0).sum()) >= MIN_NONZERO_L1:
                break
    l1_coef = pd.Series(l1_model.coef_[0], index=num_cols)
    print(f"\nL1 logistic: C = {chosen_C}, non-zero coefficients = "
          f"{int((l1_coef != 0).sum())} of {len(num_cols)}")

    # ---------------------------------------------- 3. RFE
    rfe = RFE(LogisticRegression(C=0.1, max_iter=2000),
              n_features_to_select=N_RFE, step=2).fit(Ztr, ytr)
    rfe_rank = pd.Series(rfe.ranking_, index=num_cols)

    # ---------------------------------------------- consensus rank
    ranks = pd.DataFrame({
        "shap": shap_mean_abs.rank(ascending=False),
        "l1": l1_coef.abs().rank(ascending=False),
        "rfe": rfe_rank.rank(ascending=True),
    })
    avg_rank = ranks.mean(axis=1)
    order = avg_rank.sort_values(kind="stable").index.tolist()

    # ---------------------------------------------- correlation filter
    corr = Xtr.corr().abs()
    kept, dropped = [], {}
    for f in order:
        clash = [k for k in kept if corr.loc[f, k] > CORR_THRESHOLD]
        if clash:
            partner = max(clash, key=lambda k: corr.loc[f, k])
            dropped[f] = (partner, float(corr.loc[f, partner]))
        else:
            kept.append(f)
    frozen = kept[:N_FINAL]

    pairs = [
        {"feature_a": a, "feature_b": b, "abs_corr": float(corr.loc[a, b])}
        for i, a in enumerate(num_cols) for b in num_cols[i + 1:]
        if corr.loc[a, b] > CORR_THRESHOLD
    ]
    pd.DataFrame(pairs).sort_values("abs_corr", ascending=False).to_csv(
        cfg.OUT_TABLES / "correlated_pairs.csv", index=False
    )

    plt.figure(figsize=(13, 11))
    sns.heatmap(Xtr.corr(), cmap="coolwarm", center=0, vmin=-1, vmax=1,
                square=True, cbar_kws={"shrink": 0.7})
    plt.title("Feature correlation (training period)")
    save_current_fig(cfg.OUT_FIGURES / "correlation_heatmap.png")

    # ---------------------------------------------- ranked indicator table
    rows = []
    for pos, f in enumerate(order, start=1):
        family, text = describe(f)
        if f in frozen:
            status = "SELECTED"
        elif f in dropped:
            status = f"dropped: correlated with {dropped[f][0]} ({dropped[f][1]:.2f})"
        else:
            status = f"not selected (outside top {N_FINAL})"
        rows.append({
            "consensus_rank": pos, "feature": f, "family": family,
            "shap_mean_abs": round(float(shap_mean_abs[f]), 5),
            "l1_coef": round(float(l1_coef[f]), 4),
            "rfe_rank": int(rfe_rank[f]),
            "avg_method_rank": round(float(avg_rank[f]), 2),
            "direction": direction[f], "status": status,
            "business_explanation": text,
        })
    table = pd.DataFrame(rows)
    table.to_csv(cfg.OUT_TABLES / "indicator_ranking.csv", index=False)

    # ---------------------------------------------- validation check
    check = []
    for set_name, cols in (("all_features", num_cols), ("frozen_features", frozen)):
        m = make_xgb().fit(Xtr[cols], ytr)
        s = score(yva.values, m.predict_proba(Xva[cols])[:, 1])
        s.update(model="xgboost", feature_set=set_name, n_features=len(cols))
        check.append(s)
        sc = StandardScaler().fit(Xtr[cols])
        lr = LogisticRegression(C=0.1, max_iter=2000).fit(sc.transform(Xtr[cols]), ytr)
        s = score(yva.values, lr.predict_proba(sc.transform(Xva[cols]))[:, 1])
        s.update(model="logistic_regression", feature_set=set_name, n_features=len(cols))
        check.append(s)
    check = pd.DataFrame(check)[
        ["model", "feature_set", "n_features", "accuracy", "balanced_accuracy",
         "precision", "recall", "f1", "roc_auc"]
    ]
    check.to_csv(cfg.OUT_TABLES / "feature_selection_check.csv", index=False)

    # ---------------------------------------------- freeze
    payload = {
        "features": frozen,
        "n_features": len(frozen),
        "selected_using": "train-period fits; SHAP on validation period; test period not used",
        "train_end": cfg.TRAIN_END,
        "val_end": cfg.VAL_END,
        "corr_threshold": CORR_THRESHOLD,
    }
    (cfg.OUT_TABLES / "frozen_features.json").write_text(json.dumps(payload, indent=2))

    # ---------------------------------------------- print
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.max_colwidth", 60)
    print("\nTop 15 indicators by consensus rank:")
    print(table[["consensus_rank", "feature", "family", "shap_mean_abs", "l1_coef",
                 "rfe_rank", "direction", "status"]].head(15).to_string(index=False))
    print(f"\nHighly correlated pairs (|corr| > {CORR_THRESHOLD}): {len(pairs)}")
    print(f"\nFROZEN FEATURE SET ({len(frozen)}):")
    for f in frozen:
        print(f"  {f}")
    print("\nValidation check (selection used validation data, so these scores are "
          "slightly optimistic):")
    print(check.round(3).to_string(index=False))
    print("\nNote: if validation ROC-AUC is near 0.5, the ranking describes how the "
          "model behaves, not what drives prices. Do not claim causality.")
    print(f"\nSaved tables to {cfg.OUT_TABLES}\nSaved figures to {cfg.OUT_FIGURES}")


if __name__ == "__main__":
    main()

