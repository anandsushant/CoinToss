"""
Phase F: time-series forecasting.

Input : data/processed/panel.csv, data/features/features.csv,
        outputs/tables/frozen_features.json
Output: outputs/tables/forecast_diagnostics.csv
        outputs/tables/forecast_returns_metrics.csv
        outputs/tables/forecast_volatility_metrics.csv
        outputs/tables/forecast_interval_coverage.csv
        outputs/tables/forecasts_test.csv          (reused by Phases G and H)
        outputs/figures/acf_pacf.png, forecast_returns_intervals.png,
        outputs/figures/forecast_volatility.png

Targets (horizon = 1 trading day):
  * return forecast : next-day log return, in percent (ARIMA, SARIMAX)
  * volatility      : next-day conditional variance (GARCH, GJR-GARCH)

Method:
  * The forecast for day d uses only information up to the close of day d-1.
  * Exogenous indicators for SARIMAX are shifted by one day, so the value used
    for day d is the one known at the close of d-1. They are scaled with
    statistics from pre-test data only.
  * Model order (ARIMA p, q <= 2) is chosen by BIC on pre-test data only.
  * Walk-forward: parameters are refitted every REFIT_EVERY days on an expanding
    window. Between refits the fixed parameters are applied to the data up to d-1.
  * Test forecast days start at the same date as the Phase C test period.

Baselines:
  * returns   : zero forecast, expanding historical mean
  * volatility: rolling 20-day variance, expanding-window variance
Volatility proxy: squared next-day return. QLIKE and RMSE of variance are used
because they rank forecasts consistently even with a noisy proxy.

Use in Phase G/H: return forecasts are expected to be no better than zero, so
they are not relied on for expected returns. Volatility forecasts feed the risk
(covariance) estimate and the recommendation engine's risk filters.
"""
import json
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import t as student_t
from sklearn.preprocessing import StandardScaler
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

import config as cfg

warnings.filterwarnings("ignore")

REFIT_EVERY = 10
MAX_PQ = 2
ALPHA = 0.05          # 95% prediction intervals
PLOT_DAYS = 120
ACF_LAGS = 25


# ------------------------------------------------------------------ data
def load_data():
    feats = pd.read_csv(cfg.DATA_FEATURES / "features.csv", index_col="Date", parse_dates=True)
    panel = pd.read_csv(cfg.DATA_PROCESSED / "panel.csv", index_col="Date", parse_dates=True)
    frozen = json.loads((cfg.OUT_TABLES / "frozen_features.json").read_text())["features"]
    data = {}
    for tic in cfg.TICKERS:
        f = feats[feats["Ticker"] == tic].sort_index()
        p = panel[panel["Ticker"] == tic].sort_index()
        d = pd.DataFrame({"ret": 100 * p["ret_log"].reindex(f.index)}, index=f.index)
        # Row d holds the indicator values known at the close of d-1.
        d = d.join(f[frozen].shift(1).add_prefix("x_")).dropna()
        data[tic] = d
    return data, frozen


# ------------------------------------------------------------------ ARIMA family
def select_order(y):
    best_bic, best = np.inf, (0, 0, 0)
    for p in range(MAX_PQ + 1):
        for q in range(MAX_PQ + 1):
            try:
                bic = ARIMA(y, order=(p, 0, q)).fit().bic
            except Exception:
                continue
            if bic < best_bic:
                best_bic, best = bic, (p, 0, q)
    return best


def walk_forward_arma(y, X, order, start):
    """One-step-ahead forecasts for rows start..n-1. X=None gives plain ARIMA."""
    n = len(y)
    mu, lo, hi = (np.full(n, np.nan) for _ in range(3))
    for blk in range(start, n, REFIT_EVERY):
        if X is None:
            res = ARIMA(y[:blk], order=order).fit()
        else:
            res = SARIMAX(y[:blk], exog=X[:blk], order=order, trend="c").fit(
                disp=False, maxiter=100)
        for i in range(blk, min(blk + REFIT_EVERY, n)):
            if X is None:
                fc = res.apply(y[:i]).get_forecast(steps=1)
            else:
                fc = res.apply(y[:i], exog=X[:i]).get_forecast(steps=1, exog=X[i : i + 1])
            mu[i] = np.asarray(fc.predicted_mean)[0]
            ci = np.asarray(fc.conf_int(alpha=ALPHA))[0]
            lo[i], hi[i] = ci[0], ci[1]
    return mu, lo, hi


# ------------------------------------------------------------------ GARCH family
def walk_forward_garch(y, start, o):
    """One-step-ahead conditional variance. o=0 GARCH(1,1), o=1 GJR-GARCH(1,1)."""
    n = len(y)
    var, mean, nu = (np.full(n, np.nan) for _ in range(3))

    def spec(series):
        return arch_model(series, mean="Constant", vol="GARCH", p=1, o=o, q=1,
                          dist="t", rescale=False)

    for blk in range(start, n, REFIT_EVERY):
        params = spec(y[:blk]).fit(disp="off").params
        for i in range(blk, min(blk + REFIT_EVERY, n)):
            f = spec(y[:i]).fix(params).forecast(horizon=1, reindex=False)
            var[i] = f.variance.values[-1, 0]
            mean[i] = f.mean.values[-1, 0]
            nu[i] = params["nu"]
    return var, mean, nu


# ------------------------------------------------------------------ metrics
def qlike(h, proxy):
    return float(np.mean(np.log(h) + proxy / h))


def main():
    data, frozen = load_data()
    xcols = [f"x_{f}" for f in frozen]
    diag_rows, frames = [], []
    acf_fig, acf_axes = plt.subplots(len(data), 3, figsize=(15, 3 * len(data)))

    for k, (tic, d) in enumerate(data.items()):
        t0 = time.time()
        dates = d.index
        test_start = dates[dates > cfg.VAL_END][0]
        start = int(np.where(dates >= test_start)[0][0])
        y = d["ret"].values
        pre = y[:start]
        print(f"\n{tic}: {len(y)} rows, {start} pre-test, {len(y) - start} test forecasts")

        # ---- diagnostics on pre-test data only
        adf_p = adfuller(pre)[1]
        lb_ret = acorr_ljungbox(pre, lags=[10])["lb_pvalue"].iloc[0]
        lb_sq = acorr_ljungbox(pre ** 2, lags=[10])["lb_pvalue"].iloc[0]
        order = select_order(pre)
        diag_rows.append({
            "ticker": tic, "pretest_obs": start, "adf_pvalue_returns": adf_p,
            "ljungbox_p_returns_lag10": lb_ret, "ljungbox_p_squared_returns_lag10": lb_sq,
            "arima_order_by_bic": str(order),
        })
        plot_acf(pre, lags=ACF_LAGS, ax=acf_axes[k, 0], title=f"{tic}: ACF of returns")
        plot_pacf(pre, lags=ACF_LAGS, ax=acf_axes[k, 1], method="ywm",
                  title=f"{tic}: PACF of returns")
        plot_acf(pre ** 2, lags=ACF_LAGS, ax=acf_axes[k, 2],
                 title=f"{tic}: ACF of squared returns")
        print(f"  ADF p = {adf_p:.4f}, Ljung-Box p (returns) = {lb_ret:.3f}, "
              f"(squared) = {lb_sq:.4f}, ARIMA order = {order}")

        # ---- exogenous indicators, scaled with pre-test statistics only
        scaler = StandardScaler().fit(d.iloc[:start][xcols])
        X = scaler.transform(d[xcols])

        # ---- walk-forward forecasts
        mu_a, lo_a, hi_a = walk_forward_arma(y, None, order, start)
        mu_s, lo_s, hi_s = walk_forward_arma(y, X, order, start)
        g_var, g_mean, g_nu = walk_forward_garch(y, start, o=0)
        j_var, _, _ = walk_forward_garch(y, start, o=1)

        idx = np.arange(start, len(y))
        q = student_t.ppf(1 - ALPHA / 2, g_nu[idx]) * np.sqrt((g_nu[idx] - 2) / g_nu[idx])
        sd = np.sqrt(g_var[idx])
        frames.append(pd.DataFrame({
            "Ticker": tic,
            "actual_ret": y[idx],
            "fc_zero": 0.0,
            "fc_hist_mean": [y[:i].mean() for i in idx],
            "fc_arima": mu_a[idx], "arima_lo": lo_a[idx], "arima_hi": hi_a[idx],
            "fc_sarimax": mu_s[idx], "sarimax_lo": lo_s[idx], "sarimax_hi": hi_s[idx],
            "garch_var": g_var[idx], "garch_mean": g_mean[idx],
            "garch_lo": g_mean[idx] - q * sd, "garch_hi": g_mean[idx] + q * sd,
            "gjr_var": j_var[idx],
            "roll20_var": [y[i - 20 : i].var(ddof=1) for i in idx],
            "expanding_var": [y[:i].var(ddof=1) for i in idx],
        }, index=dates[idx]))
        print(f"  done in {time.time() - t0:.0f}s")

    acf_fig.tight_layout()
    acf_fig.savefig(cfg.OUT_FIGURES / "acf_pacf.png", dpi=100)
    plt.close(acf_fig)

    fc = pd.concat(frames).sort_index()
    fc.index.name = "Date"
    fc.to_csv(cfg.OUT_TABLES / "forecasts_test.csv")
    diag = pd.DataFrame(diag_rows)
    diag.to_csv(cfg.OUT_TABLES / "forecast_diagnostics.csv", index=False)

    # ---------------------------------------------- return metrics
    ret_models = ["fc_zero", "fc_hist_mean", "fc_arima", "fc_sarimax"]
    rows = []
    for tic, g in list(fc.groupby("Ticker")) + [("ALL", fc)]:
        zero_rmse = np.sqrt(np.mean(g["actual_ret"] ** 2))
        for m in ret_models:
            e = g["actual_ret"] - g[m]
            rmse = float(np.sqrt(np.mean(e ** 2)))
            rows.append({"ticker": tic, "model": m.replace("fc_", ""),
                         "MAE": float(e.abs().mean()), "RMSE": rmse,
                         "RMSE_vs_zero": rmse / zero_rmse})
    ret_tbl = pd.DataFrame(rows)
    ret_tbl.to_csv(cfg.OUT_TABLES / "forecast_returns_metrics.csv", index=False)

    # ---------------------------------------------- volatility metrics
    vol_models = ["garch_var", "gjr_var", "roll20_var", "expanding_var"]
    rows = []
    for tic, g in list(fc.groupby("Ticker")) + [("ALL", fc)]:
        proxy = g["actual_ret"].values ** 2
        for m in vol_models:
            h = g[m].values
            rows.append({
                "ticker": tic, "model": m.replace("_var", ""),
                "QLIKE": qlike(h, proxy),
                "RMSE_variance": float(np.sqrt(np.mean((h - proxy) ** 2))),
                "avg_forecast_vol_annualised_pct": float(np.mean(np.sqrt(h)) * np.sqrt(cfg.TRADING_DAYS)),
            })
    vol_tbl = pd.DataFrame(rows)
    vol_tbl.to_csv(cfg.OUT_TABLES / "forecast_volatility_metrics.csv", index=False)

    # ---------------------------------------------- interval coverage
    rows = []
    for tic, g in list(fc.groupby("Ticker")) + [("ALL", fc)]:
        for m in ("arima", "sarimax", "garch"):
            inside = (g["actual_ret"] >= g[f"{m}_lo"]) & (g["actual_ret"] <= g[f"{m}_hi"])
            rows.append({"ticker": tic, "model": m, "coverage_95": float(inside.mean()),
                         "avg_width_pct": float((g[f"{m}_hi"] - g[f"{m}_lo"]).mean())})
    cov_tbl = pd.DataFrame(rows)
    cov_tbl.to_csv(cfg.OUT_TABLES / "forecast_interval_coverage.csv", index=False)

    # ---------------------------------------------- figures
    tickers = list(data.keys())
    fig, axes = plt.subplots(len(tickers), 1, figsize=(12, 3.2 * len(tickers)), sharex=False)
    for ax, tic in zip(np.atleast_1d(axes), tickers):
        g = fc[fc["Ticker"] == tic].tail(PLOT_DAYS)
        ax.plot(g.index, g["actual_ret"], color="grey", lw=0.8, label="actual return")
        ax.plot(g.index, g["fc_arima"], color="tab:blue", lw=1.2, label="ARIMA forecast")
        ax.fill_between(g.index, g["arima_lo"], g["arima_hi"], color="tab:blue",
                        alpha=0.15, label="ARIMA 95% interval")
        ax.plot(g.index, g["garch_lo"], color="tab:orange", lw=0.8, label="GARCH 95% interval")
        ax.plot(g.index, g["garch_hi"], color="tab:orange", lw=0.8)
        ax.set_title(f"{tic}: next-day return (%), last {PLOT_DAYS} test days", fontsize=10)
        ax.legend(fontsize=7, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(cfg.OUT_FIGURES / "forecast_returns_intervals.png", dpi=100)
    plt.close(fig)

    fig, axes = plt.subplots(len(tickers), 1, figsize=(12, 3.2 * len(tickers)))
    for ax, tic in zip(np.atleast_1d(axes), tickers):
        g = fc[fc["Ticker"] == tic]
        ax.plot(g.index, g["actual_ret"].abs(), color="lightgrey", lw=0.7, label="|actual return|")
        ax.plot(g.index, np.sqrt(g["garch_var"]), color="tab:orange", lw=1.2, label="GARCH vol forecast")
        ax.plot(g.index, np.sqrt(g["roll20_var"]), color="tab:green", lw=1.0, label="rolling 20d vol")
        ax.set_title(f"{tic}: daily volatility (%)", fontsize=10)
        ax.legend(fontsize=7, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(cfg.OUT_FIGURES / "forecast_volatility.png", dpi=100)
    plt.close(fig)

    # ---------------------------------------------- print
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    print("\nDiagnostics (pre-test data):")
    print(diag.round(4).to_string(index=False))
    print("\nReturn forecasts, pooled over all stocks (RMSE_vs_zero < 1 beats the zero forecast):")
    print(ret_tbl[ret_tbl["ticker"] == "ALL"].round(4).to_string(index=False))
    print("\nVolatility forecasts, pooled (lower QLIKE and RMSE_variance is better):")
    print(vol_tbl[vol_tbl["ticker"] == "ALL"].round(4).to_string(index=False))
    print("\nVolatility QLIKE by stock:")
    print(vol_tbl.pivot(index="ticker", columns="model", values="QLIKE").round(4).to_string())
    print("\n95% interval coverage (target 0.95):")
    print(cov_tbl.round(4).to_string(index=False))
    print(f"\nSaved tables to {cfg.OUT_TABLES}\nSaved figures to {cfg.OUT_FIGURES}")


if __name__ == "__main__":
    main()

