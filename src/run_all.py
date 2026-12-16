"""
Phase I (lightweight supervisor): run phases A to H in order, check that each
phase wrote fresh and well-formed outputs, flag inconsistencies, and write a
run summary for human review.

Usage (from the project root):
    python3 src/run_all.py                 # run everything
    python3 src/run_all.py --clean         # delete generated data and outputs first
    python3 src/run_all.py --start D       # rerun from phase D onward

A passing check means the outputs are present and consistent. It does not mean
the results are meaningful. Review run_summary.md before using any number.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg

SRC = Path(__file__).resolve().parent
LOG_DIR = cfg.ROOT / "outputs" / "logs"
T = cfg.OUT_TABLES
P = cfg.DATA_PROCESSED
F = cfg.DATA_FEATURES

PHASES = [
    ("A", "phase_a_data.py", [P / "panel.csv", P / "quality_report.csv", P / "return_summary.csv"]),
    ("B", "phase_b_indicators.py", [F / "features.csv", T / "indicator_documentation.csv"]),
    ("C", "phase_c_models.py", [T / "model_comparison_walkforward.csv", T / "model_comparison_test.csv",
                                T / "economic_test.csv", T / "test_predictions.csv", T / "best_model.txt"]),
    ("D", "phase_d_explain.py", [T / "indicator_ranking.csv", T / "frozen_features.json",
                                 T / "correlated_pairs.csv", T / "feature_selection_check.csv"]),
    ("E", "phase_e_nn.py", [T / "nn_config.json", T / "nn_seed_metrics.csv",
                            T / "nn_comparison_full_test.csv", T / "nn_comparison_common_test.csv",
                            T / "nn_economic_test.csv"]),
    ("F", "phase_f_forecast.py", [T / "forecasts_test.csv", T / "forecast_returns_metrics.csv",
                                  T / "forecast_volatility_metrics.csv", T / "forecast_interval_coverage.csv",
                                  T / "forecast_diagnostics.csv"]),
    ("G", "phase_g_portfolio.py", [T / "portfolio_performance.csv", T / "portfolio_weights.csv",
                                   T / "portfolio_daily_returns.csv", T / "portfolio_assumptions.json"]),
    ("H", "phase_h_recommend.py", [T / "recommendation_summary.json", T / "recommendation_report.md",
                                   T / "recommendation_balanced.csv"]),
]


def clean():
    for d in (P, F, cfg.OUT_TABLES, cfg.OUT_FIGURES, cfg.OUT_MODELS, LOG_DIR):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
    print("Deleted generated data, tables, figures, models and logs.")


def run_phase(letter, script, expected, run_start):
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(SRC / script)], cwd=cfg.ROOT,
                          capture_output=True, text=True)
    (LOG_DIR / f"phase_{letter}.log").write_text(
        proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    problems = []
    if proc.returncode != 0:
        problems.append(f"exit code {proc.returncode}")
    for f in expected:
        if not f.exists():
            problems.append(f"missing {f.name}")
        elif f.stat().st_mtime < run_start:
            problems.append(f"not rewritten in this run: {f.name}")
    return time.time() - t0, problems, proc


def run_checks():
    res = []

    def add(name, ok, msg=""):
        res.append((name, bool(ok), msg))

    def guarded(name, fn):
        try:
            fn(add)
        except Exception as exc:  # a failing check is a finding, not a crash
            add(name, False, f"could not run: {exc}")

    def schema(add):
        feats = pd.read_csv(F / "features.csv", index_col="Date", parse_dates=True)
        frozen = json.loads((T / "frozen_features.json").read_text())["features"]
        add("features: no missing values", not feats.isna().any().any())
        add("features: label is binary", set(feats["y_target"].unique()) <= {0, 1})
        add("features: frozen set exists and contains no label columns",
            all(f in feats.columns and not f.startswith("y_") for f in frozen),
            f"{len(frozen)} features")

    def dates(add):
        tp = pd.read_csv(T / "test_predictions.csv", index_col="Date", parse_dates=True)
        fc = pd.read_csv(T / "forecasts_test.csv", index_col="Date", parse_dates=True)
        pa = json.loads((T / "portfolio_assumptions.json").read_text())
        starts = {"C": str(tp.index.min().date()), "F": str(fc.index.min().date()),
                  "G": pa["out_of_sample_period"][0]}
        add("same test start date in phases C, F and G", len(set(starts.values())) == 1, str(starts))
        add("forecasts: no missing values in core columns",
            not fc[["actual_ret", "garch_var", "fc_arima", "fc_sarimax"]].isna().any().any())

    def portfolio(add):
        w = pd.read_csv(T / "portfolio_weights.csv")
        add("portfolio weights sum to 1 at every rebalance",
            np.allclose(w[cfg.TICKERS].sum(axis=1), 1, atol=1e-6))
        mx = w[cfg.TICKERS].max().max()
        add("portfolio weights respect the 40% cap", mx <= 0.40 + 1e-6, f"max {mx:.3f}")

    def recs(add):
        rs = json.loads((T / "recommendation_summary.json").read_text())
        for name, d in rs.items():
            total = sum(d["weights"].values()) + d["cash_weight"]
            add(f"recommendation {name}: weights plus cash equal 100%", abs(total - 1) < 1e-6,
                f"{total:.4f}")

    def leakage(add):
        t = pd.read_csv(T / "model_comparison_test.csv", index_col="model")
        add("phase C: no test ROC-AUC above 0.60 (leakage alarm)", (t["roc_auc"] <= 0.60).all(),
            f"max {t['roc_auc'].max():.3f}")
        n = pd.read_csv(T / "nn_comparison_common_test.csv", index_col=0)
        add("phase E: no test ROC-AUC above 0.60 (leakage alarm)", (n["roc_auc"] <= 0.60).all(),
            f"max {n['roc_auc'].max():.3f}")

    for name, fn in [("schema", schema), ("dates", dates), ("portfolio", portfolio),
                     ("recommendations", recs), ("leakage", leakage)]:
        guarded(name, fn)
    return res


def headline():
    L = []

    def attempt(label, fn):
        try:
            L.append(fn())
        except Exception as exc:
            L.append(f"{label}: unavailable ({exc})")

    attempt("Phase C", lambda: "Phase C test ROC-AUC: " + ", ".join(
        f"{k} {v:.3f}" for k, v in pd.read_csv(T / "model_comparison_test.csv",
                                               index_col="model")["roc_auc"].items()))
    attempt("Phase E", lambda: "Phase E test ROC-AUC (common rows): " + ", ".join(
        f"{k} {v:.3f}" for k, v in pd.read_csv(T / "nn_comparison_common_test.csv",
                                               index_col=0)["roc_auc"].items()))

    def fr():
        d = pd.read_csv(T / "forecast_returns_metrics.csv")
        d = d[d["ticker"] == "ALL"]
        return "Phase F return forecasts, RMSE vs zero forecast: " + ", ".join(
            f"{m} {v:.4f}" for m, v in zip(d["model"], d["RMSE_vs_zero"]))
    attempt("Phase F returns", fr)

    def fv():
        d = pd.read_csv(T / "forecast_volatility_metrics.csv")
        d = d[d["ticker"] == "ALL"]
        return "Phase F volatility QLIKE (lower is better): " + ", ".join(
            f"{m} {v:.3f}" for m, v in zip(d["model"], d["QLIKE"]))
    attempt("Phase F volatility", fv)

    def pg():
        d = pd.read_csv(T / "portfolio_performance.csv", index_col="strategy")
        return "Phase G out-of-sample (cumulative return / Sharpe / max drawdown): " + "; ".join(
            f"{k} {r.cumulative_return:+.1%} / {r.sharpe:.2f} / {r.max_drawdown:.1%}"
            for k, r in d.iterrows())
    attempt("Phase G", pg)
    return L


def write_summary(status, checks, notes):
    lines = [
        "# Run summary",
        f"Generated {datetime.now():%Y-%m-%d %H:%M:%S}, Python {sys.version.split()[0]}",
        "",
        "## Phases",
    ]
    for letter, script, dt, problems in status:
        lines.append(f"- Phase {letter} ({script}): {'OK' if not problems else 'PROBLEM: ' + '; '.join(problems)}"
                     f", {dt:.0f}s")
    lines += ["", "## Consistency checks"]
    for name, ok, msg in checks:
        lines.append(f"- [{'pass' if ok else 'FAIL'}] {name}" + (f" ({msg})" if msg else ""))
    lines += ["", "## Headline numbers", *[f"- {n}" for n in notes], "",
              "Supervisor output for human review. Passing checks do not mean the results are "
              "meaningful, and the models showed no reliable out-of-sample predictive power."]
    (cfg.ROOT / "outputs" / "run_summary.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true", help="delete generated data and outputs first")
    ap.add_argument("--start", choices=[p[0] for p in PHASES], default="A")
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if args.clean:
        if args.start != "A":
            sys.exit("--clean needs --start A, otherwise earlier outputs would be deleted.")
        clean()

    run_start = time.time()
    status = []
    todo = PHASES[[p[0] for p in PHASES].index(args.start):]
    for letter, script, expected in todo:
        print(f"Running phase {letter} ({script}) ...", flush=True)
        dt, problems, proc = run_phase(letter, script, expected, run_start)
        status.append((letter, script, dt, problems))
        print(f"  {'OK' if not problems else 'PROBLEM: ' + '; '.join(problems)} ({dt:.0f}s)")
        if problems:
            print(f"  See {LOG_DIR / f'phase_{letter}.log'}")
            print("  Last lines of error output:")
            print("\n".join("    " + s for s in proc.stderr.strip().splitlines()[-8:]))
            write_summary(status, [], [])
            sys.exit(f"Stopped at phase {letter}.")

    checks = run_checks()
    write_summary(status, checks, headline())
    print("\nConsistency checks:")
    for name, ok, msg in checks:
        print(f"  [{'pass' if ok else 'FAIL'}] {name}" + (f" ({msg})" if msg else ""))
    print(f"\nSummary written to {cfg.ROOT / 'outputs' / 'run_summary.md'}")


if __name__ == "__main__":
    main()

