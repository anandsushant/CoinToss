"""
Phase C: machine-learning market-direction prediction (next-day UP/DOWN).

Input : data/features/features.csv
Output: outputs/tables/model_comparison_walkforward.csv
        outputs/tables/model_comparison_test.csv
        outputs/tables/economic_test.csv
        outputs/tables/test_predictions.csv
        outputs/tables/best_model.txt
        outputs/figures/confusion_matrices_test.png
        outputs/models/<model>.joblib

Design:
  * One pooled model across the five stocks; Ticker is one-hot encoded.
  * Scaling and encoding live inside a scikit-learn Pipeline, so they are fitted
    on training rows only.
  * Walk-forward validation: the validation period is cut into N date blocks.
    For each block the model trains on everything before it (expanding window)
    and is scored on the block.
  * The best model is chosen from walk-forward results, NOT from the test set.
  * Final models train on all data up to VAL_END, then are scored once on test.
  * A 1-trading-day embargo is left between train and the scored period, because
    the label of the last training day uses the next day's close.
"""
import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

import config as cfg


# ------------------------------------------------------------------ data
def load_features():
    df = pd.read_csv(
        cfg.DATA_FEATURES / "features.csv", index_col="Date", parse_dates=True
    ).sort_index()
    feature_cols = [c for c in df.columns if c != "Ticker" and not c.startswith("y_")]
    assert not any(c.startswith("y_") for c in feature_cols), "label leaked into features"
    return df, feature_cols


def embargo_mask(df, start):
    """Rows strictly before the trading day preceding `start` (1-day embargo)."""
    dates = df.index.unique().sort_values()
    pos = dates.get_loc(start)
    return df.index < dates[pos - 1]


def walk_forward_folds(df):
    dates = df.index.unique().sort_values()
    val_dates = dates[(dates > cfg.TRAIN_END) & (dates <= cfg.VAL_END)]
    for block in np.array_split(val_dates, cfg.N_WF_FOLDS):
        start, end = block[0], block[-1]
        train_mask = embargo_mask(df, start)
        val_mask = (df.index >= start) & (df.index <= end)
        yield train_mask, val_mask


# ------------------------------------------------------------------ models
def make_models(num_cols):
    def prep():
        return ColumnTransformer(
            [
                ("num", StandardScaler(), num_cols),
                ("tic", OneHotEncoder(handle_unknown="ignore"), ["Ticker"]),
            ]
        )

    rs = cfg.RANDOM_STATE
    classifiers = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": LogisticRegression(C=0.1, max_iter=2000),
        "decision_tree": DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=50, random_state=rs
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=6, min_samples_leaf=50,
            n_jobs=-1, random_state=rs,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.03, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=10, eval_metric="logloss",
            n_jobs=-1, random_state=rs,
        ),
    }
    return {n: Pipeline([("prep", prep()), ("clf", c)]) for n, c in classifiers.items()}


# ------------------------------------------------------------------ metrics
def score(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    auc = roc_auc_score(y, proba) if len(np.unique(y)) > 1 else np.nan
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": auc,
    }


def perf(daily):
    eq = (1 + daily).cumprod()
    n = len(daily)
    ann_ret = eq.iloc[-1] ** (cfg.TRADING_DAYS / n) - 1
    ann_vol = daily.std() * np.sqrt(cfg.TRADING_DAYS)
    excess = daily.mean() - cfg.RISK_FREE_RATE / cfg.TRADING_DAYS
    sharpe = excess / daily.std() * np.sqrt(cfg.TRADING_DAYS) if daily.std() > 0 else np.nan
    mdd = (eq / eq.cummax() - 1).min()
    return ann_ret, ann_vol, sharpe, mdd


def economic_eval(test_df, pred, label):
    """Long-or-flat each stock at the close of t, earn the t+1 return, pay costs
    on every change of position. Equal weight across the five stocks."""
    d = test_df[["Ticker", "y_next_ret"]].copy()
    d["pos"] = np.asarray(pred, dtype=float)
    net_cols, turn_cols = [], []
    for tic, g in d.groupby("Ticker"):
        g = g.sort_index()
        turnover = g["pos"].diff().abs().fillna(g["pos"])
        net_cols.append((g["pos"] * g["y_next_ret"] - cfg.COST_PER_SIDE * turnover).rename(tic))
        turn_cols.append(turnover.rename(tic))
    daily = pd.concat(net_cols, axis=1).mean(axis=1)
    turnover = pd.concat(turn_cols, axis=1).mean(axis=1).mean()
    ann_ret, ann_vol, sharpe, mdd = perf(daily)
    return {
        "strategy": label,
        "annual_return_net": ann_ret,
        "annual_vol": ann_vol,
        "sharpe_rf0": sharpe,
        "max_drawdown": mdd,
        "avg_daily_turnover": turnover,
    }


# ------------------------------------------------------------------ main
def main():
    df, num_cols = load_features()
    models = make_models(num_cols)
    X_cols = num_cols + ["Ticker"]

    dates = df.index.unique().sort_values()
    test_start = dates[dates > cfg.VAL_END][0]
    train_mask = embargo_mask(df, test_start)
    test_mask = df.index >= test_start
    print(f"Rows: train(+val) {train_mask.sum()}, test {test_mask.sum()}")
    print(f"Feature range {dates.min().date()} .. {dates.max().date()}, "
          f"test starts {test_start.date()}")
    print(f"Number of features: {len(num_cols)}")

    # ---- walk-forward validation
    wf_rows = []
    for name, pipe in models.items():
        for k, (tr, va) in enumerate(walk_forward_folds(df), start=1):
            m = clone(pipe).fit(df.loc[tr, X_cols], df.loc[tr, "y_target"])
            proba = m.predict_proba(df.loc[va, X_cols])[:, 1]
            row = score(df.loc[va, "y_target"].values, proba)
            row.update(model=name, fold=k)
            wf_rows.append(row)
    wf = pd.DataFrame(wf_rows)
    metric_cols = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]
    wf_summary = wf.groupby("model")[metric_cols].agg(["mean", "std"])
    wf_summary.columns = [f"{a}_{b}" for a, b in wf_summary.columns]
    wf_summary.to_csv(cfg.OUT_TABLES / "model_comparison_walkforward.csv")

    # Best model by walk-forward ROC-AUC, baseline excluded.
    cand = wf_summary.drop(index="majority_baseline")
    best = cand["roc_auc_mean"].idxmax()
    (cfg.OUT_TABLES / "best_model.txt").write_text(best + "\n")

    # ---- final fit and one-shot test evaluation
    y_test = df.loc[test_mask, "y_target"].values
    test_rows, preds, probas, cms = [], {}, {}, {}
    for name, pipe in models.items():
        m = clone(pipe).fit(df.loc[train_mask, X_cols], df.loc[train_mask, "y_target"])
        joblib.dump(m, cfg.OUT_MODELS / f"{name}.joblib")
        proba = m.predict_proba(df.loc[test_mask, X_cols])[:, 1]
        probas[name] = proba
        preds[name] = (proba >= 0.5).astype(int)
        cms[name] = confusion_matrix(y_test, preds[name], labels=[0, 1])
        row = score(y_test, proba)
        row["model"] = name
        test_rows.append(row)
    test_tbl = pd.DataFrame(test_rows).set_index("model")
    test_tbl.to_csv(cfg.OUT_TABLES / "model_comparison_test.csv")

    # ---- test predictions (reused later)
    pred_df = df.loc[test_mask, ["Ticker", "y_target", "y_next_ret"]].copy()
    for name, p in probas.items():
        pred_df[f"proba_{name}"] = p
    pred_df.to_csv(cfg.OUT_TABLES / "test_predictions.csv")

    # ---- confusion matrices figure
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.6))
    for ax, (name, cm) in zip(axes, cms.items()):
        ConfusionMatrixDisplay(cm, display_labels=["DOWN", "UP"]).plot(
            ax=ax, colorbar=False
        )
        ax.set_title(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(cfg.OUT_FIGURES / "confusion_matrices_test.png", dpi=110)
    plt.close(fig)

    # ---- economic check on test
    test_df = df.loc[test_mask]
    econ = [economic_eval(test_df, np.ones(len(test_df)), "buy_and_hold_all_stocks")]
    for name in models:
        econ.append(economic_eval(test_df, preds[name], f"long_or_flat_{name}"))
    econ = pd.DataFrame(econ).set_index("strategy")
    econ.to_csv(cfg.OUT_TABLES / "economic_test.csv")

    # ---- print
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    print("\nTest class balance (share UP): "
          f"{y_test.mean():.3f}   n = {len(y_test)}")
    print("\nWalk-forward validation (mean over folds):")
    print(wf_summary[[f"{m}_mean" for m in metric_cols]].round(3).to_string())
    print(f"\nBest model by walk-forward ROC-AUC: {best}")
    print("\nTest-period metrics (scored once):")
    print(test_tbl[metric_cols].round(3).to_string())
    print("\nEconomic check on test (net of costs, rf = 0):")
    print(econ.round(3).to_string())
    print("\nConfusion matrices (rows = actual DOWN/UP, cols = predicted DOWN/UP):")
    for name, cm in cms.items():
        print(f"  {name}: {cm.tolist()}")
    print(f"\nSaved tables to {cfg.OUT_TABLES}")


if __name__ == "__main__":
    main()

