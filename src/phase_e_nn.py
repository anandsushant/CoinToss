"""
Phase E: neural-network prediction of next-day UP/DOWN using the frozen indicators.

Input : data/features/features.csv
        outputs/tables/frozen_features.json   (Phase D)
        outputs/tables/best_model.txt, test_predictions.csv   (Phase C)
Output: outputs/tables/nn_config.json, nn_seed_metrics.csv,
        nn_comparison_full_test.csv, nn_comparison_common_test.csv,
        nn_economic_test.csv, nn_test_predictions.csv
        outputs/figures/nn_learning_curves.png
        outputs/models/mlp_seed0.pt, gru_seed0.pt

Protocol:
  Stage 1: fit on the training period, early-stop on validation loss, record the
           best epoch. Scaler fitted on training rows only.
  Stage 2: refit on train+val for that many epochs (scaler refitted on train+val),
           then score the untouched test period once.
  Each model is repeated over several random seeds. Seed-averaged probabilities
  are used for the comparison tables.
  GRU windows are built inside each split and per stock, so no window crosses a
  split boundary. The first SEQ_LEN-1 rows of each split per stock are lost, so
  the GRU is compared on the common test rows.
"""
import copy
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler

import config as cfg
from phase_c_models import economic_eval, embargo_mask, load_features, score
from phase_d_explain import make_xgb

# ------------------------------------------------------------------ settings
SEEDS = [0, 1, 2, 3, 4]
HIDDEN = (32, 16)
DROPOUT = 0.3
WEIGHT_DECAY = 1e-3      # L2 regularisation through Adam
LR = 1e-3
BATCH_SIZE = 128
MAX_EPOCHS = 200
PATIENCE = 15            # stop after this many epochs without validation improvement
MIN_FINAL_EPOCHS = 5
RUN_GRU = True
SEQ_LEN = 30
GRU_HIDDEN = 32
METRICS = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc"]


# ------------------------------------------------------------------ models
def make_mlp(d):
    return nn.Sequential(
        nn.Linear(d, HIDDEN[0]), nn.ReLU(), nn.Dropout(DROPOUT),
        nn.Linear(HIDDEN[0], HIDDEN[1]), nn.ReLU(), nn.Dropout(DROPOUT),
        nn.Linear(HIDDEN[1], 1),  # sigmoid is applied inside the loss / at prediction
    )


class GRUNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.gru = nn.GRU(d, GRU_HIDDEN, batch_first=True)
        self.drop = nn.Dropout(DROPOUT)
        self.out = nn.Linear(GRU_HIDDEN, 1)

    def forward(self, x):
        _, h = self.gru(x)
        return self.out(self.drop(h[-1]))


def make_gru(d):
    return GRUNet(d)


# ------------------------------------------------------------------ training
def fit_model(make_model, Xtr, ytr, Xva, yva, seed, fixed_epochs=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model(Xtr.shape[-1])
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()
    xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    xv = yv = None
    if Xva is not None:
        xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva)

    best_loss, best_state, best_epoch, wait, history = np.inf, None, 0, 0, []
    for epoch in range(1, (fixed_epochs or MAX_EPOCHS) + 1):
        model.train()
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), BATCH_SIZE):
            idx = perm[i : i + BATCH_SIZE]
            opt.zero_grad()
            loss_fn(model(xt[idx]).squeeze(1), yt[idx]).backward()
            opt.step()
        if xv is None:
            continue
        model.eval()
        with torch.no_grad():
            tl = loss_fn(model(xt).squeeze(1), yt).item()
            vl = loss_fn(model(xv).squeeze(1), yv).item()
        history.append((epoch, tl, vl))
        if vl < best_loss - 1e-4:
            best_loss, best_epoch, wait = vl, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_epoch, history


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X)).squeeze(1)).numpy()


def run_kind(name, make_model, s1, s2):
    Xtr, ytr, Xva, yva = s1
    Xfin, yfin, Xte, yte = s2
    probas, rows, hist0 = [], [], None
    for seed in SEEDS:
        m1, best_ep, hist = fit_model(make_model, Xtr, ytr, Xva, yva, seed)
        if seed == SEEDS[0]:
            hist0 = (hist, best_ep)
        n_ep = max(best_ep, MIN_FINAL_EPOCHS)
        m2, _, _ = fit_model(make_model, Xfin, yfin, None, None, seed, fixed_epochs=n_ep)
        p = predict(m2, Xte)
        probas.append(p)
        row = score(yte.astype(int), p)
        row.update(model=name, seed=seed, best_epoch=best_ep, final_epochs=n_ep)
        rows.append(row)
        if seed == SEEDS[0]:
            torch.save(m2.state_dict(), cfg.OUT_MODELS / f"{name}_seed{seed}.pt")
        print(f"  {name} seed {seed}: best epoch {best_ep:3d}  "
              f"test AUC {row['roc_auc']:.3f}  accuracy {row['accuracy']:.3f}")
    return np.mean(probas, axis=0), rows, hist0


# ------------------------------------------------------------------ sequences
def make_seqs(frame, cols, scaler, L):
    """Windows of L consecutive rows, built per stock inside ONE split."""
    xs, ys, idx = [], [], []
    for tic, g in frame.groupby("Ticker"):
        g = g.sort_index()
        if len(g) < L:
            continue
        Z = scaler.transform(g[cols]).astype(np.float32)
        w = np.lib.stride_tricks.sliding_window_view(Z, (L, Z.shape[1]))[:, 0]
        xs.append(w)
        ys.append(g["y_target"].values[L - 1 :])
        idx.append(pd.MultiIndex.from_arrays(
            [g.index[L - 1 :], [tic] * (len(g) - L + 1)], names=["Date", "Ticker"]))
    X = np.ascontiguousarray(np.concatenate(xs), dtype=np.float32)
    y = np.ascontiguousarray(np.concatenate(ys), dtype=np.float32)
    return X, y, idx[0].append(idx[1:])


def f32(a):
    return np.ascontiguousarray(a, dtype=np.float32)


# ------------------------------------------------------------------ main
def main():
    df, _ = load_features()
    frozen = json.loads((cfg.OUT_TABLES / "frozen_features.json").read_text())["features"]
    best_conv = (cfg.OUT_TABLES / "best_model.txt").read_text().strip()
    print(f"Frozen features ({len(frozen)}): {frozen}")

    dates = df.index.unique().sort_values()
    val_dates = dates[(dates > cfg.TRAIN_END) & (dates <= cfg.VAL_END)]
    val_start = val_dates[0]
    test_start = dates[dates > cfg.VAL_END][0]

    tr = df[embargo_mask(df, val_start)]
    va = df[(df.index >= val_start) & (df.index < val_dates[-1])]
    fin = df[embargo_mask(df, test_start)]
    te = df[df.index >= test_start]
    print(f"Rows: train {len(tr)}, validation {len(va)}, final-train {len(fin)}, test {len(te)}")

    # ---- MLP data
    sc1 = StandardScaler().fit(tr[frozen])
    sc2 = StandardScaler().fit(fin[frozen])
    mlp_s1 = (f32(sc1.transform(tr[frozen])), f32(tr["y_target"]),
              f32(sc1.transform(va[frozen])), f32(va["y_target"]))
    mlp_s2 = (f32(sc2.transform(fin[frozen])), f32(fin["y_target"]),
              f32(sc2.transform(te[frozen])), f32(te["y_target"]))

    pred = te[["Ticker", "y_target", "y_next_ret"]].set_index("Ticker", append=True)
    pred.index.names = ["Date", "Ticker"]

    # ---- conventional models for comparison
    pred["proba_majority_baseline"] = float(fin["y_target"].mean())
    pc = pd.read_csv(cfg.OUT_TABLES / "test_predictions.csv",
                     index_col="Date", parse_dates=True).set_index("Ticker", append=True)
    pc.index.names = ["Date", "Ticker"]
    pred[f"proba_{best_conv}_phaseC"] = pc[f"proba_{best_conv}"]
    xgb = make_xgb().fit(fin[frozen], fin["y_target"])
    pred["proba_xgboost_frozen"] = xgb.predict_proba(te[frozen])[:, 1]

    # ---- MLP
    print("\nTraining MLP ...")
    mlp_p, seed_rows, hist0 = run_kind("mlp", make_mlp, mlp_s1, mlp_s2)
    pred["proba_mlp_avg"] = mlp_p
    hists = {"mlp": hist0}

    # ---- GRU
    if RUN_GRU:
        print("\nTraining GRU ...")
        Xtr_s, ytr_s, _ = make_seqs(tr, frozen, sc1, SEQ_LEN)
        Xva_s, yva_s, _ = make_seqs(va, frozen, sc1, SEQ_LEN)
        Xfin_s, yfin_s, _ = make_seqs(fin, frozen, sc2, SEQ_LEN)
        Xte_s, yte_s, te_idx = make_seqs(te, frozen, sc2, SEQ_LEN)
        gru_p, rows, h = run_kind(
            "gru", make_gru, (Xtr_s, ytr_s, Xva_s, yva_s), (Xfin_s, yfin_s, Xte_s, yte_s))
        seed_rows += rows
        hists["gru"] = h
        pred["proba_gru_avg"] = pd.Series(gru_p, index=te_idx)

    # ---- tables
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(cfg.OUT_TABLES / "nn_seed_metrics.csv", index=False)
    seed_summary = seed_df.groupby("model")[METRICS + ["best_epoch"]].agg(["mean", "std"])

    def table(frame, cols):
        out = {c.replace("proba_", ""): score(frame["y_target"].values, frame[c].values)
               for c in cols}
        return pd.DataFrame(out).T

    proba_cols = [c for c in pred.columns if c.startswith("proba_")]
    full_cols = [c for c in proba_cols if c != "proba_gru_avg"]
    full_tbl = table(pred, full_cols)
    full_tbl.to_csv(cfg.OUT_TABLES / "nn_comparison_full_test.csv")

    common = pred.dropna(subset=proba_cols)
    common_tbl = table(common, proba_cols)
    common_tbl.to_csv(cfg.OUT_TABLES / "nn_comparison_common_test.csv")

    econ_frame = common.reset_index(level="Ticker")
    econ = [economic_eval(econ_frame, np.ones(len(econ_frame)), "buy_and_hold_all_stocks")]
    for c in proba_cols:
        econ.append(economic_eval(
            econ_frame, (econ_frame[c].values >= 0.5).astype(int),
            f"long_or_flat_{c.replace('proba_', '')}"))
    econ = pd.DataFrame(econ).set_index("strategy")
    econ.to_csv(cfg.OUT_TABLES / "nn_economic_test.csv")
    pred.to_csv(cfg.OUT_TABLES / "nn_test_predictions.csv")

    # ---- config for the report
    config_out = {
        "input_features": frozen,
        "mlp": {"hidden_layers": list(HIDDEN), "activation": "ReLU", "dropout": DROPOUT,
                "output": "sigmoid (BCEWithLogitsLoss)"},
        "gru": {"run": RUN_GRU, "sequence_length": SEQ_LEN, "hidden_units": GRU_HIDDEN,
                "dropout_on_output": DROPOUT},
        "optimiser": "Adam", "learning_rate": LR, "l2_weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE, "max_epochs": MAX_EPOCHS,
        "early_stopping": f"stop after {PATIENCE} epochs without validation-loss improvement; "
                          "weights restored to the best epoch",
        "final_fit": "refit on train+val for the best epoch count found in stage 1",
        "seeds": SEEDS,
        "scaling": "StandardScaler fitted on training rows only (refitted on train+val for the final fit)",
        "best_epochs_by_seed": {m: g["best_epoch"].tolist() for m, g in seed_df.groupby("model")},
    }
    (cfg.OUT_TABLES / "nn_config.json").write_text(json.dumps(config_out, indent=2))

    # ---- learning curves
    fig, axes = plt.subplots(1, len(hists), figsize=(5.8 * len(hists), 3.9))
    for ax, (name, (hist, best)) in zip(np.atleast_1d(axes), hists.items()):
        h = np.array(hist)
        ax.plot(h[:, 0], h[:, 1], label="train loss")
        ax.plot(h[:, 0], h[:, 2], label="validation loss")
        ax.axvline(best, ls="--", c="grey", label=f"best epoch {best}")
        ax.axhline(np.log(2), ls=":", c="k", lw=0.8, label="coin-flip loss (0.693)")
        ax.set_title(f"{name.upper()} learning curve (seed {SEEDS[0]})")
        ax.set_xlabel("epoch")
        ax.set_ylabel("binary cross-entropy")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(cfg.OUT_FIGURES / "nn_learning_curves.png", dpi=110)
    plt.close(fig)

    # ---- print
    pd.set_option("display.width", 230)
    pd.set_option("display.max_columns", None)
    print("\nNeural-network test metrics across seeds (mean, std):")
    print(seed_summary.round(3).to_string())
    print(f"\nTest comparison, full test set (n = {len(pred)}):")
    print(full_tbl.round(3).to_string())
    print(f"\nTest comparison, common rows used for the GRU (n = {len(common)}):")
    print(common_tbl.round(3).to_string())
    print("\nEconomic check on common rows (net of costs, rf = 0):")
    print(econ.round(3).to_string())
    print("\nOverfitting check: open outputs/figures/nn_learning_curves.png. "
          "If validation loss bottoms out early and then rises while train loss keeps "
          "falling, the network is memorising noise.")
    print(f"\nSaved tables to {cfg.OUT_TABLES}")


if __name__ == "__main__":
    main()

