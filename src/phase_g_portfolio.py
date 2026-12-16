"""
Phase G: portfolio construction and back-testing.

Input : data/processed/panel.csv                 (daily returns)
        outputs/tables/forecasts_test.csv         (GARCH variance forecasts, Phase F)
        ^NSEI from Yahoo Finance                  (benchmark, downloaded here)
Output: outputs/tables/portfolio_assumptions.json
        outputs/tables/portfolio_performance.csv
        outputs/tables/portfolio_daily_returns.csv
        outputs/tables/portfolio_weights.csv
        outputs/tables/portfolio_rebalance_log.csv
        outputs/figures/portfolio_equity_curves.png
        outputs/figures/portfolio_drawdowns.png
        outputs/figures/portfolio_weights.png

Assumptions (also written to portfolio_assumptions.json):
  * Out-of-sample period = the test period used in Phases C to F.
  * Long-only, fully invested (no cash position), max weight per stock = MAX_WEIGHT.
  * Monthly rebalancing at the close of the last trading day of each month.
    Weights decided at the close of day t apply from day t+1.
  * Everything used at a rebalance date is known at that date: a rolling window
    of the last LOOKBACK daily returns, and the GARCH forecast made at that close.
  * Transaction cost = COST_PER_SIDE on every traded amount (includes slippage).
    Taxes and market impact are excluded.
  * Expected returns (max-Sharpe only): rolling sample mean, shrunk toward the
    cross-sectional mean. Phase F found return forecasts add nothing, so they
    are not used.
  * Covariance: Ledoit-Wolf shrinkage on the rolling window. The GARCH strategy
    keeps those correlations but replaces volatilities with GARCH forecasts.
  * Benchmark: NIFTY 50 price index (^NSEI), buy-and-hold, no costs. It excludes
    dividends, whereas stock returns use Adj Close, which flatters the portfolios.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

import config as cfg

INITIAL_CAPITAL = 1_000_000
LOOKBACK = 252
MAX_WEIGHT = 0.40
MU_SHRINK = 0.5          # 0 = raw sample means, 1 = all means equal
RF_ANNUAL = 0.06         # placeholder: replace with a risk-free rate you can cite
TD = cfg.TRADING_DAYS
COST = cfg.COST_PER_SIDE
BENCHMARK_TICKER = "^NSEI"


# ------------------------------------------------------------------ data
def load_returns():
    panel = pd.read_csv(cfg.DATA_PROCESSED / "panel.csv", index_col="Date", parse_dates=True)
    rets = panel.reset_index().pivot(index="Date", columns="Ticker", values="ret_simple")
    return rets[cfg.TICKERS].dropna().sort_index()


def load_forecast_variance():
    fc = pd.read_csv(cfg.OUT_TABLES / "forecasts_test.csv", index_col="Date", parse_dates=True)
    var = fc.reset_index().pivot(index="Date", columns="Ticker", values="garch_var")
    return var[cfg.TICKERS].sort_index()


def load_benchmark(first_day, last_day):
    try:
        b = yf.download(BENCHMARK_TICKER, start=first_day - pd.Timedelta(days=10),
                        end=last_day + pd.Timedelta(days=1), auto_adjust=False, progress=False)
        if isinstance(b.columns, pd.MultiIndex):
            b.columns = b.columns.get_level_values(0)
        return b["Close"].pct_change().dropna()
    except Exception as exc:  # network problems should not stop the back-test
        print(f"[warn] benchmark download failed: {exc}")
        return None


# ------------------------------------------------------------------ optimisers
def _solve(objective, n, x0):
    res = minimize(
        objective, x0, method="SLSQP", bounds=[(0.0, MAX_WEIGHT)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        options={"maxiter": 500, "ftol": 1e-12},
    )
    return res.x if res.success else x0


def min_variance(cov):
    n = len(cov)
    return _solve(lambda w: w @ cov @ w, n, np.ones(n) / n)


def max_sharpe(mu, cov):
    n = len(cov)
    rf_d = RF_ANNUAL / TD
    obj = lambda w: -(w @ mu - rf_d) / np.sqrt(w @ cov @ w)
    return _solve(obj, n, np.ones(n) / n)


# ------------------------------------------------------------------ strategies
def build_strategies(rets, fvar):
    n = rets.shape[1]
    fdates = fvar.index

    def window(d):
        return rets.loc[:d].tail(LOOKBACK)

    def lw_cov(d):
        return LedoitWolf().fit(window(d).values).covariance_

    def equal(d):
        return np.ones(n) / n

    def minvar(d):
        return min_variance(lw_cov(d))

    def sharpe(d):
        mu = window(d).mean().values
        mu = (1 - MU_SHRINK) * mu + MU_SHRINK * mu.mean()
        return max_sharpe(mu, lw_cov(d))

    def minvar_garch(d):
        cov = lw_cov(d)
        nxt = fdates[fdates > d]
        if len(nxt) == 0:          # no forecast available, fall back
            return min_variance(cov)
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        sig = np.sqrt(fvar.loc[nxt[0]].values) / 100.0   # percent -> decimal
        return min_variance(corr * np.outer(sig, sig))

    return {"equal_weight": equal, "min_variance": minvar,
            "max_sharpe": sharpe, "min_variance_garch": minvar_garch}


# ------------------------------------------------------------------ back-test
def backtest(name, target_fn, rets, oos_dates, pre_date, rebalance_dates):
    n = rets.shape[1]
    w = np.zeros(n)
    value = float(INITIAL_CAPITAL)
    equity = {pre_date: value}
    reb_log, w_log = [], []

    def trade(d, value, w):
        tgt = np.asarray(target_fn(d), dtype=float)
        turnover = float(np.abs(tgt - w).sum())
        cost_inr = value * COST * turnover
        reb_log.append({"Date": d, "Strategy": name, "turnover": turnover,
                        "cost_rate_pct": 100 * COST * turnover, "cost_inr": cost_inr})
        w_log.append({"Date": d, "Strategy": name, **dict(zip(rets.columns, tgt))})
        return value - cost_inr, tgt

    value, w = trade(pre_date, value, w)            # initial purchase
    for d in oos_dates:
        r = rets.loc[d].values
        gross = float(w @ r)
        value *= 1 + gross
        w = w * (1 + r) / (1 + gross)                # weights drift between rebalances
        if d in rebalance_dates and d != oos_dates[-1]:
            value, w = trade(d, value, w)
        equity[d] = value
    eq = pd.Series(equity)
    return eq, pd.DataFrame(reb_log), pd.DataFrame(w_log)


def performance(eq, reb):
    net = eq.pct_change().dropna()
    n = len(net)
    cum = eq.iloc[-1] / eq.iloc[0] - 1
    ann_ret = (1 + cum) ** (TD / n) - 1
    vol = net.std() * np.sqrt(TD)
    ex = net - RF_ANNUAL / TD
    sharpe = ex.mean() / net.std() * np.sqrt(TD)
    downside = np.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    sortino = ex.mean() / downside * np.sqrt(TD) if downside > 0 else np.nan
    mdd = (eq / eq.cummax() - 1).min()
    out = {
        "cumulative_return": cum, "annualised_return": ann_ret, "annualised_vol": vol,
        "sharpe": sharpe, "sortino": sortino, "max_drawdown": mdd,
        "final_value_inr": eq.iloc[-1],
    }
    if reb is not None and len(reb):
        out.update({
            "n_rebalances": len(reb) - 1,   # excludes the initial purchase
            "avg_turnover_per_rebalance": reb["turnover"].iloc[1:].mean() if len(reb) > 1 else 0.0,
            "total_cost_inr": reb["cost_inr"].sum(),
            "total_cost_pct_of_capital": 100 * reb["cost_inr"].sum() / INITIAL_CAPITAL,
        })
    else:
        out.update({"n_rebalances": 0, "avg_turnover_per_rebalance": 0.0,
                    "total_cost_inr": 0.0, "total_cost_pct_of_capital": 0.0})
    return out


# ------------------------------------------------------------------ main
def main():
    rets = load_returns()
    fvar = load_forecast_variance()
    test_start = fvar.index.min()
    oos_dates = rets.index[rets.index >= test_start]
    pre_date = rets.index[rets.index < test_start][-1]
    rebalance_dates = set(
        oos_dates.to_series().groupby([oos_dates.year, oos_dates.month]).max()
    )
    print(f"Out-of-sample: {oos_dates[0].date()} .. {oos_dates[-1].date()} "
          f"({len(oos_dates)} trading days), initial allocation at close of {pre_date.date()}")
    print(f"Monthly rebalance dates in the period: {len(rebalance_dates)}")

    strategies = build_strategies(rets, fvar)
    equity, rebs, wts = {}, {}, []
    for name, fn in strategies.items():
        print(f"Back-testing {name} ...")
        eq, reb, wl = backtest(name, fn, rets, oos_dates, pre_date, rebalance_dates)
        equity[name], rebs[name] = eq, reb
        wts.append(wl)

    # ---- benchmark
    bench = load_benchmark(oos_dates[0], oos_dates[-1])
    if bench is not None:
        b = bench.reindex(oos_dates)
        missing = int(b.isna().sum())
        if missing:
            print(f"[warn] {missing} benchmark days missing, treated as 0% return")
        b = b.fillna(0.0)
        eq_b = (1 + b).cumprod() * INITIAL_CAPITAL
        equity["nifty50_benchmark"] = pd.concat(
            [pd.Series({pre_date: float(INITIAL_CAPITAL)}), eq_b])
        rebs["nifty50_benchmark"] = None

    eq_df = pd.DataFrame(equity)
    net_df = eq_df.pct_change().dropna()
    net_df.to_csv(cfg.OUT_TABLES / "portfolio_daily_returns.csv", index_label="Date")

    perf_tbl = pd.DataFrame({n: performance(eq_df[n], rebs[n]) for n in eq_df.columns}).T
    perf_tbl.to_csv(cfg.OUT_TABLES / "portfolio_performance.csv", index_label="strategy")
    pd.concat(wts).to_csv(cfg.OUT_TABLES / "portfolio_weights.csv", index=False)
    pd.concat([r for r in rebs.values() if r is not None]).to_csv(
        cfg.OUT_TABLES / "portfolio_rebalance_log.csv", index=False)

    assumptions = {
        "initial_capital_inr": INITIAL_CAPITAL,
        "out_of_sample_period": [str(oos_dates[0].date()), str(oos_dates[-1].date())],
        "rebalancing": "monthly, last trading day of each month, at the close",
        "position_rules": f"long-only, fully invested, max weight {MAX_WEIGHT:.0%} per stock, no cash",
        "estimation_window_days": LOOKBACK,
        "covariance": "Ledoit-Wolf shrinkage on rolling window; GARCH strategy uses GARCH volatility forecasts with window correlations",
        "expected_returns": f"rolling sample mean shrunk {MU_SHRINK:.0%} toward cross-sectional mean (max-Sharpe only)",
        "transaction_cost_per_side": COST,
        "costs_note": "includes slippage; taxes and market impact excluded",
        "risk_free_rate_annual": RF_ANNUAL,
        "benchmark": f"{BENCHMARK_TICKER} price index, buy-and-hold, no costs",
        "stocks": cfg.TICKERS,
    }
    (cfg.OUT_TABLES / "portfolio_assumptions.json").write_text(json.dumps(assumptions, indent=2))

    # ---- figures
    fig, ax = plt.subplots(figsize=(11, 5))
    for c in eq_df.columns:
        ax.plot(eq_df.index, eq_df[c] / INITIAL_CAPITAL, label=c, lw=1.4,
                ls="--" if c == "nifty50_benchmark" else "-")
    ax.set_title("Growth of 1 (out-of-sample, net of costs)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(cfg.OUT_FIGURES / "portfolio_equity_curves.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    for c in eq_df.columns:
        ax.plot(eq_df.index, eq_df[c] / eq_df[c].cummax() - 1, label=c, lw=1.2)
    ax.set_title("Drawdown")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(cfg.OUT_FIGURES / "portfolio_drawdowns.png", dpi=110)
    plt.close(fig)

    wdf = pd.concat(wts)
    names = list(strategies.keys())
    fig, axes = plt.subplots(len(names), 1, figsize=(11, 2.8 * len(names)), sharex=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        g = wdf[wdf["Strategy"] == name].set_index("Date")[cfg.TICKERS]
        ax.stackplot(g.index, g.T.values, labels=cfg.TICKERS, step="post")
        ax.set_title(name, fontsize=10)
        ax.set_ylim(0, 1)
    np.atleast_1d(axes)[0].legend(fontsize=7, ncol=5, loc="upper left")
    fig.tight_layout()
    fig.savefig(cfg.OUT_FIGURES / "portfolio_weights.png", dpi=110)
    plt.close(fig)

    # ---- print
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", None)
    show = ["cumulative_return", "annualised_return", "annualised_vol", "sharpe", "sortino",
            "max_drawdown", "avg_turnover_per_rebalance", "total_cost_inr",
            "total_cost_pct_of_capital", "final_value_inr"]
    print("\nPerformance (out-of-sample, net of costs):")
    print(perf_tbl[show].astype(float).round(3).to_string())
    last = wdf.sort_values("Date").groupby("Strategy").tail(1).set_index("Strategy")
    print("\nWeights at the last rebalance:")
    print(last[cfg.TICKERS].round(3).to_string())
    print(f"\nAssumptions: capital INR {INITIAL_CAPITAL:,}, monthly rebalance, long-only, "
          f"max weight {MAX_WEIGHT:.0%}, cost {COST:.2%} per side, risk-free {RF_ANNUAL:.1%}, "
          "taxes and market impact excluded.")
    print(f"Saved tables to {cfg.OUT_TABLES}\nSaved figures to {cfg.OUT_FIGURES}")


if __name__ == "__main__":
    main()

