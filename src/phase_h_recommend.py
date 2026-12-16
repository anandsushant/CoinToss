"""
Phase H: transparent stock recommendation engine (research prototype).

Input : data/processed/panel.csv, data/features/features.csv
        outputs/tables/test_predictions.csv, best_model.txt (Phase C)
        outputs/tables/indicator_ranking.csv (Phase D)
Output: outputs/tables/recommendation_<profile>.csv
        outputs/tables/recommendation_summary.json
        outputs/tables/recommendation_report.md

Usage:
    python3 src/phase_h_recommend.py                          # all three profiles
    python3 src/phase_h_recommend.py --profile balanced --horizon-months 18 --max-drawdown 0.20

How it works (all thresholds and weights are constants below, so they can be inspected):
  1. Stock features as of the model date (last date of the Phase C predictions):
     model UP probability, 60-day momentum, GARCH next-day volatility forecast,
     trailing 1-year max drawdown, 20-day average traded value, data-quality counts.
  2. Risk filters: a stock is EXCLUDED, with a stated reason, if it breaches the
     minimum liquidity or the data-quality limits. A breach of the profile's
     volatility limit or of the investor's drawdown tolerance is FLAGGED: the
     stock stays in the list, its weight is halved for each flag, and the reason
     is shown.
  3. Score = weighted sum of five percentile-ranked components (0 = worst of the
     universe, 1 = best). The weight on the model's UP probability is small because
     Phases C and E found no reliable out-of-sample skill.
  4. Suggested weights over eligible stocks = blend of equal weight and
     score-proportional weight (tilt depends on profile), capped per stock.
  5. Risk summary for the suggested portfolio: forecast volatility, trailing
     drawdown versus tolerance, one-sigma range over the horizon. If the trailing
     1-year drawdown of the fully invested mix exceeds the investor's tolerance,
     the invested fraction is scaled down (the rest is cash) so that the trailing
     drawdown lands about at the tolerance. This assumes the next year resembles
     the past year, which is not guaranteed.
"""
import argparse
import json

import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.covariance import LedoitWolf

import config as cfg

DISCLAIMER = (
    "RESEARCH PROTOTYPE, NOT PERSONALISED FINANCIAL ADVICE. Forecasts are uncertain. "
    "The models in this project are purely for research and learning purpose. Users must independently assess suitability."
)

PROFILES = {
    "conservative": {
        "max_drawdown": 0.15, "max_vol": 0.24, "tilt": 0.25,
        "score_weights": {"prob_up": 0.05, "momentum": 0.10, "low_vol": 0.40,
                          "low_dd": 0.30, "liquidity": 0.15},
    },
    "balanced": {
        "max_drawdown": 0.25, "max_vol": 0.30, "tilt": 0.50,
        "score_weights": {"prob_up": 0.15, "momentum": 0.20, "low_vol": 0.30,
                          "low_dd": 0.20, "liquidity": 0.15},
    },
    "growth": {
        "max_drawdown": 0.35, "max_vol": 0.40, "tilt": 0.75,
        "score_weights": {"prob_up": 0.25, "momentum": 0.35, "low_vol": 0.10,
                          "low_dd": 0.10, "liquidity": 0.20},
    },
}

MIN_AVG_TRADED_VALUE = 5e8   # INR per day (20-day average of Close x Volume)
MAX_ZERO_VOLUME_DAYS_60 = 2
MOMENTUM_DAYS = 60
LIQ_DAYS = 20
DD_DAYS = 252
MAX_WEIGHT = 0.40
WEAK_SIGNAL = 0.05           # |P(UP) - 0.5| below this is flagged as a weak signal
SCORE_FLOOR = 0.10           # keeps the lowest-scored eligible stock from getting zero weight
PENALTY_PER_FLAG = 0.5       # weight multiplier for each volatility/drawdown flag

COMPONENT_TEXT = {
    "prob_up": ("higher model UP probability ({v:.1%})", "lower model UP probability ({v:.1%})"),
    "momentum": ("stronger 60-day momentum ({v:+.1%})", "weaker 60-day momentum ({v:+.1%})"),
    "low_vol": ("lower forecast volatility ({v:.1%} annualised)", "higher forecast volatility ({v:.1%} annualised)"),
    "low_dd": ("shallower trailing 1-year drawdown ({v:.1%})", "deeper trailing 1-year drawdown ({v:.1%})"),
    "liquidity": ("higher liquidity (INR {v:,.0f} crore/day)", "lower liquidity (INR {v:,.0f} crore/day)"),
}
COMPONENT_VALUE_COL = {"prob_up": "prob_up", "momentum": "momentum_60d", "low_vol": "forecast_vol",
                       "low_dd": "trailing_max_dd", "liquidity": "avg_traded_value_cr"}


# ------------------------------------------------------------------ stock features
def build_stock_table(panel, tp, feats, best, model_date, key_inds):
    rows = []
    for tic in cfg.TICKERS:
        p = panel[(panel["Ticker"] == tic) & (panel.index <= model_date)].sort_index()
        adj = p["Adj Close"]
        y = 100 * p["ret_log"].dropna()
        try:
            res = arch_model(y.values, mean="Constant", vol="GARCH", p=1, q=1,
                             dist="t", rescale=False).fit(disp="off")
            var = res.forecast(horizon=1, reindex=False).variance.values[-1, 0]
            vol = float(np.sqrt(var) * np.sqrt(cfg.TRADING_DAYS) / 100)
        except Exception:
            vol = float(y.tail(20).std() * np.sqrt(cfg.TRADING_DAYS) / 100)

        t = tp[tp["Ticker"] == tic].sort_index()
        prob = float(t[f"proba_{best}"].iloc[-1]) if len(t) and t.index[-1] == model_date else np.nan

        window = adj.tail(DD_DAYS + 1)
        traded = (p["Close"] * p["Volume"]).tail(LIQ_DAYS).mean()
        row = {
            "ticker": tic,
            "prob_up": prob,
            "model_confidence": abs(prob - 0.5) * 2 if not np.isnan(prob) else np.nan,
            "momentum_60d": float(adj.iloc[-1] / adj.iloc[-1 - MOMENTUM_DAYS] - 1),
            "forecast_vol": vol,
            "trailing_max_dd": float((window / window.cummax() - 1).min()),
            "avg_traded_value": float(traded),
            "avg_traded_value_cr": float(traded / 1e7),
            "zero_volume_days_60": int((p["Volume"].tail(60) == 0).sum()),
            "missing_values_252": int(p[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
                                      .tail(DD_DAYS).isna().sum().sum()),
        }
        f = feats[(feats["Ticker"] == tic) & (feats.index == model_date)]
        for k in key_inds:
            row[f"ind_{k}"] = float(f[k].iloc[0]) if len(f) else np.nan
        rows.append(row)
    return pd.DataFrame(rows).set_index("ticker")


# ------------------------------------------------------------------ engine
def cap_weights(w, cap):
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    cap = max(cap, 1.0 / len(w))
    for _ in range(20):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        free = ~over & (w < cap - 1e-12)
        if not free.any():
            break
        w[free] += excess * w[free] / w[free].sum()
    return w / w.sum()


def recommend(name, prm, stocks, max_dd):
    df = stocks.copy()
    n = len(df)

    def pct(s):
        return (s.rank(method="average") - 1) / (n - 1)

    comp = pd.DataFrame(index=df.index)
    comp["prob_up"] = pct(df["prob_up"])
    comp["momentum"] = pct(df["momentum_60d"])
    comp["low_vol"] = pct(-df["forecast_vol"])
    comp["low_dd"] = pct(df["trailing_max_dd"])
    comp["liquidity"] = pct(df["avg_traded_value"])
    sw = prm["score_weights"]
    df["score"] = sum(sw[k] * comp[k] for k in sw)
    for k in sw:
        df[f"score_{k}"] = comp[k]

    # ---- risk filters: hard exclusions (liquidity, data quality) and flags (vol, drawdown)
    hard = {t: [] for t in df.index}
    flags = {t: [] for t in df.index}
    for t, r in df.iterrows():
        if r["avg_traded_value"] < MIN_AVG_TRADED_VALUE:
            hard[t].append("average traded value below the liquidity minimum")
        if r["zero_volume_days_60"] > MAX_ZERO_VOLUME_DAYS_60 or r["missing_values_252"] > 0:
            hard[t].append("data-quality limit breached (missing values or zero-volume days)")
        if r["forecast_vol"] > prm["max_vol"]:
            flags[t].append(f"forecast volatility {r['forecast_vol']:.1%} above the "
                            f"{prm['max_vol']:.0%} limit for the {name} profile")
        if r["trailing_max_dd"] < -max_dd:
            flags[t].append(f"trailing 1-year drawdown {r['trailing_max_dd']:.1%} is worse "
                            f"than the {max_dd:.0%} tolerance")
    df["eligible"] = [len(hard[t]) == 0 for t in df.index]
    df["n_flags"] = [len(flags[t]) for t in df.index]
    df["exclusion_reasons"] = ["; ".join(hard[t]) for t in df.index]
    df["flag_reasons"] = ["; ".join(flags[t]) for t in df.index]

    # ---- suggested weights over eligible stocks (weight multiplied by 0.5 per flag)
    df["weight"] = 0.0
    elig = df[df["eligible"]]
    if len(elig):
        equal = np.ones(len(elig)) / len(elig)
        s = elig["score"].values + SCORE_FLOOR
        w = (1 - prm["tilt"]) * equal + prm["tilt"] * s / s.sum()
        w = w * PENALTY_PER_FLAG ** elig["n_flags"].values
        df.loc[elig.index, "weight"] = cap_weights(w, MAX_WEIGHT)

    # ---- ranking and reasons
    df = df.sort_values(["eligible", "score"], ascending=[False, False])
    df["rank"] = np.where(df["eligible"], np.arange(1, len(df) + 1), np.nan)
    texts = []
    for t, r in df.iterrows():
        parts = []
        if r["eligible"]:
            good = [COMPONENT_TEXT[k][0].format(v=_val(r, k)) for k in sw if r[f"score_{k}"] >= 0.75]
            bad = [COMPONENT_TEXT[k][1].format(v=_val(r, k)) for k in sw if r[f"score_{k}"] <= 0.25]
            parts.append(f"Included, score {r['score']:.2f}, weight {r['weight']:.1%} of the invested part.")
            if good:
                parts.append("Strengths: " + "; ".join(good) + ".")
            if bad:
                parts.append("Weaknesses: " + "; ".join(bad) + ".")
            if r["flag_reasons"]:
                parts.append("FLAGGED (weight halved per flag): " + r["flag_reasons"] + ".")
        else:
            parts.append("EXCLUDED: " + r["exclusion_reasons"] + ".")
        if r["model_confidence"] < WEAK_SIGNAL * 2:
            parts.append("Model signal is weak (UP probability within 5 points of 50%).")
        texts.append(" ".join(parts))
    df["reasons"] = texts
    return df


def _val(r, k):
    return r[COMPONENT_VALUE_COL[k]]


def portfolio_risk(df, rets, max_dd, horizon_months):
    elig = df[df["eligible"]]
    if elig.empty:
        return None
    tick = elig.index.tolist()
    w = elig["weight"].values
    win = rets[tick].tail(DD_DAYS)
    cov_lw = LedoitWolf().fit(win.values).covariance_
    sd = np.sqrt(np.diag(cov_lw))
    corr = cov_lw / np.outer(sd, sd)
    sig_d = elig["forecast_vol"].values / np.sqrt(cfg.TRADING_DAYS)
    vol_ann = float(np.sqrt(w @ (corr * np.outer(sig_d, sig_d)) @ w) * np.sqrt(cfg.TRADING_DAYS))
    pr = (win * w).sum(axis=1)
    eq = (1 + pr).cumprod()
    mdd_full = float((eq / eq.cummax() - 1).min())
    # Scale exposure down (rest in cash) if the trailing drawdown exceeds the tolerance.
    invested = 1.0 if mdd_full >= -max_dd else float(max_dd / abs(mdd_full))
    eq_s = (1 + invested * pr).cumprod()
    mdd_scaled = float((eq_s / eq_s.cummax() - 1).min())
    return {
        "invested_fraction": invested,
        "cash_fraction": 1.0 - invested,
        "forecast_annual_vol_fully_invested": vol_ann,
        "forecast_annual_vol_after_cash": vol_ann * invested,
        "trailing_1y_max_drawdown_fully_invested": mdd_full,
        "trailing_1y_max_drawdown_after_cash": mdd_scaled,
        "drawdown_tolerance": max_dd,
        "within_tolerance": bool(mdd_scaled >= -max_dd - 0.01),
        "horizon_months": horizon_months,
        "one_sigma_range_over_horizon": vol_ann * invested * np.sqrt(horizon_months / 12),
    }


# ------------------------------------------------------------------ report text
def render(name, prm, df, risk, model_date, best, max_dd, horizon, key_inds):
    L = []
    L.append(f"## Profile: {name}")
    L.append(f"Investor inputs: horizon {horizon} months, max acceptable drawdown {max_dd:.0%}, "
             f"universe {', '.join(cfg.TICKERS)}")
    L.append(f"Model date: {model_date.date()}  |  UP-probability model: {best} "
             f"(trained on data up to {cfg.VAL_END})")
    L.append(f"Score weights: {prm['score_weights']}  |  tilt toward score: {prm['tilt']:.0%}  |  "
             f"max weight per stock: {MAX_WEIGHT:.0%}")
    L.append(f"Exclusion filters: avg traded value >= INR {MIN_AVG_TRADED_VALUE / 1e7:,.0f} crore/day, "
             f"<= {MAX_ZERO_VOLUME_DAYS_60} zero-volume days in 60, no missing values. "
             f"Flags (weight halved each): forecast vol > {prm['max_vol']:.0%}, "
             f"trailing drawdown worse than {max_dd:.0%}")
    L.append("")
    show = df.reset_index()[["rank", "ticker", "eligible", "n_flags", "score", "weight",
                             "final_weight", "prob_up", "momentum_60d", "forecast_vol",
                             "trailing_max_dd", "avg_traded_value_cr"]]
    L.append(show.round(3).to_string(index=False))
    L.append("")
    L.append("Reasons:")
    for t, r in df.iterrows():
        L.append(f"  {t}: {r['reasons']}")
    L.append("")
    L.append("Key indicators (top Phase D indicators, latest values):")
    ind_cols = [f"ind_{k}" for k in key_inds]
    L.append(df[ind_cols].rename(columns=lambda c: c[4:]).round(4).to_string())
    L.append("")
    if risk is None:
        L.append("Risk summary: no stock passes the liquidity and data-quality filters. "
                 "Suggested allocation: stay in cash.")
    else:
        flag = "within" if risk["within_tolerance"] else "EXCEEDS"
        L.append("Risk summary for the suggested portfolio:")
        L.append(f"  invested {risk['invested_fraction']:.0%}, cash {risk['cash_fraction']:.0%} "
                 "(cash is added only if the trailing drawdown of the fully invested mix "
                 "exceeds your tolerance)")
        L.append(f"  fully invested: forecast volatility "
                 f"{risk['forecast_annual_vol_fully_invested']:.1%}, trailing 1-year max drawdown "
                 f"{risk['trailing_1y_max_drawdown_fully_invested']:.1%}")
        L.append(f"  after cash scaling: forecast volatility "
                 f"{risk['forecast_annual_vol_after_cash']:.1%}, trailing 1-year max drawdown "
                 f"{risk['trailing_1y_max_drawdown_after_cash']:.1%} ({flag} the {max_dd:.0%} tolerance)")
        L.append(f"  one-sigma range over {horizon} months: +/- "
                 f"{risk['one_sigma_range_over_horizon']:.1%}")
        L.append("  Drawdown scaling assumes the next year resembles the past year, "
                 "which is not guaranteed.")
    L.append("")
    L.append(DISCLAIMER)
    return L


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=list(PROFILES) + ["all"], default="all")
    ap.add_argument("--horizon-months", type=int, default=12)
    ap.add_argument("--max-drawdown", type=float, default=None,
                    help="override the profile's drawdown tolerance, e.g. 0.20")
    args = ap.parse_args()

    panel = pd.read_csv(cfg.DATA_PROCESSED / "panel.csv", index_col="Date", parse_dates=True)
    feats = pd.read_csv(cfg.DATA_FEATURES / "features.csv", index_col="Date", parse_dates=True)
    tp = pd.read_csv(cfg.OUT_TABLES / "test_predictions.csv", index_col="Date", parse_dates=True)
    best = (cfg.OUT_TABLES / "best_model.txt").read_text().strip()
    rank_tbl = pd.read_csv(cfg.OUT_TABLES / "indicator_ranking.csv")
    key_inds = (rank_tbl[rank_tbl["status"] == "SELECTED"]
                .sort_values("consensus_rank")["feature"].head(3).tolist())
    model_date = tp.index.max()

    stocks = build_stock_table(panel, tp, feats, best, model_date, key_inds)
    rets = (panel[panel.index <= model_date].reset_index()
            .pivot(index="Date", columns="Ticker", values="ret_simple")[cfg.TICKERS].dropna())

    names = list(PROFILES) if args.profile == "all" else [args.profile]
    report, summary = [f"# Stock recommendation report (model date {model_date.date()})", "", DISCLAIMER, ""], {}
    for name in names:
        prm = PROFILES[name]
        max_dd = args.max_drawdown if args.max_drawdown is not None else prm["max_drawdown"]
        df = recommend(name, prm, stocks, max_dd)
        risk = portfolio_risk(df, rets, max_dd, args.horizon_months)
        df["final_weight"] = df["weight"] * (risk["invested_fraction"] if risk else 0.0)
        df.drop(columns=["avg_traded_value"]).to_csv(cfg.OUT_TABLES / f"recommendation_{name}.csv")
        lines = render(name, prm, df, risk, model_date, best, max_dd, args.horizon_months, key_inds)
        report += lines + [""]
        summary[name] = {
            "model_date": str(model_date.date()), "model": best,
            "horizon_months": args.horizon_months, "max_drawdown": max_dd,
            "score_weights": prm["score_weights"], "tilt": prm["tilt"], "max_vol": prm["max_vol"],
            "weights": {t: float(w) for t, w in df["final_weight"].items()},
            "cash_weight": float(risk["cash_fraction"]) if risk else 1.0,
            "excluded": {t: r for t, r in df["exclusion_reasons"].items() if r},
            "flagged": {t: r for t, r in df["flag_reasons"].items() if r},
            "risk_summary": risk, "disclaimer": DISCLAIMER,
        }
        print("\n".join(lines) + "\n")

    (cfg.OUT_TABLES / "recommendation_summary.json").write_text(json.dumps(summary, indent=2))
    (cfg.OUT_TABLES / "recommendation_report.md").write_text("\n".join(report))
    print(f"Saved to {cfg.OUT_TABLES}")


if __name__ == "__main__":
    main()

