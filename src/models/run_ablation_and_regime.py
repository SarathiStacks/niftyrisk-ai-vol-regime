from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

import sys
sys.path.append(str(Path(__file__).resolve().parent))
from train_hybrid_bigru import (
    DATA_PATH, SEQ_LEN, BATCH_SIZE, EPOCHS, LR, WEIGHT_DECAY, PATIENCE,
    TRAIN_END, VAL_END, DEVICE,
    VolatilityDataset, make_sequences, HybridMultiTaskBiGRU,
    QLIKELoss, FocalLoss, compute_qlike_np
)

SEED = 42
PRED_PATH = Path("data/processed/test_predictions.parquet")

# Cumulative feature groups for ablation study
BASE_RETURNS = ["log_ret", "abs_ret", "ret_sq", "rv_5d", "rv_10d", "rv_21d", "garch_vol", "egarch_vol"]
RANGE_VOL    = ["vol_parkinson", "vol_gk", "vol_yz_21d"]
VIX_FEATS    = ["vix_close", "vix_chg", "vix_rv_spread", "vix_garch_spread"]
VOLUME_FEATS = ["vol_ratio_20d", "vol_zscore_20d"]
CS_FEATS     = ["cs_dispersion", "cs_avg_corr_21d", "cs_corr_chg_5d"]

ABLATION_STAGES = [
    ("1. Returns + RV + GARCH", BASE_RETURNS),
    ("2. + Range Vol (PK/GK/YZ)", BASE_RETURNS + RANGE_VOL),
    ("3. + India VIX", BASE_RETURNS + RANGE_VOL + VIX_FEATS),
    ("4. + Volume Shocks", BASE_RETURNS + RANGE_VOL + VIX_FEATS + VOLUME_FEATS),
    ("5. + Cross-Sectional (Full)", BASE_RETURNS + RANGE_VOL + VIX_FEATS + VOLUME_FEATS + CS_FEATS),
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def eval_metrics(y_true, y_pred):
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    qlike = compute_qlike_np(y_true, y_pred)
    return rmse, mae, qlike


def train_bigru_subset(df, feat_cols):
    set_seed(SEED)
    train_mask = df.index <= pd.Timestamp(TRAIN_END)

    scaler = StandardScaler()
    scaler.fit(df.loc[train_mask, feat_cols].values)
    X_scaled = scaler.transform(df[feat_cols].values)

    X_seq, garch_seq, y_vol_seq, y_reg_seq, seq_dates = make_sequences(X_scaled, df, SEQ_LEN)
    tr_idx = seq_dates <= pd.Timestamp(TRAIN_END)
    va_idx = (seq_dates > pd.Timestamp(TRAIN_END)) & (seq_dates <= pd.Timestamp(VAL_END))
    te_idx = seq_dates > pd.Timestamp(VAL_END)

    train_ds = VolatilityDataset(X_seq[tr_idx], garch_seq[tr_idx], y_vol_seq[tr_idx], y_reg_seq[tr_idx])
    val_ds = VolatilityDataset(X_seq[va_idx], garch_seq[va_idx], y_vol_seq[va_idx], y_reg_seq[va_idx])
    test_ds = VolatilityDataset(X_seq[te_idx], garch_seq[te_idx], y_vol_seq[te_idx], y_reg_seq[te_idx])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    counts = np.bincount(y_reg_seq[tr_idx], minlength=3)
    class_weights = torch.tensor(len(y_reg_seq[tr_idx]) / (3.0 * np.maximum(counts, 1)), dtype=torch.float32).to(DEVICE)

    model = HybridMultiTaskBiGRU(input_dim=len(feat_cols)).to(DEVICE)
    qlike_fn = QLIKELoss()
    focal_fn = FocalLoss(gamma=1.5, weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0

    for _ in range(EPOCHS):
        model.train()
        for bx, bg, bv, br in train_loader:
            bx, bg, bv, br = bx.to(DEVICE), bg.to(DEVICE), bv.to(DEVICE), br.to(DEVICE)
            optimizer.zero_grad()
            pv, rl, _ = model(bx, bg)
            loss = qlike_fn(pv, bv) + 0.5 * focal_fn(rl, br)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, bg, bv, br in val_loader:
                bx, bg, bv, br = bx.to(DEVICE), bg.to(DEVICE), bv.to(DEVICE), br.to(DEVICE)
                pv, rl, _ = model(bx, bg)
                val_loss += (qlike_fn(pv, bv) + 0.5 * focal_fn(rl, br)).item() * len(bx)
        val_loss /= len(val_ds)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    preds = []
    with torch.no_grad():
        for bx, bg, _, _ in test_loader:
            bx, bg = bx.to(DEVICE), bg.to(DEVICE)
            pv, _, _ = model(bx, bg)
            preds.append(pv.cpu().numpy())
    return np.concatenate(preds), y_vol_seq[te_idx], seq_dates[te_idx]


def run_ablation(df):
    print("=" * 72)
    print("TEST 2: CUMULATIVE FEATURE ABLATION (Linear OLS vs. Hybrid BiGRU+Attn)")
    print("=" * 72)
    train_mask = df.index <= pd.Timestamp(TRAIN_END)

    rows = []
    for stage_name, cols in ABLATION_STAGES:
        # BiGRU on this feature subset
        gru_pred, y_test, test_dates = train_bigru_subset(df, cols)
        g_rmse, g_mae, g_qlike = eval_metrics(y_test, gru_pred)

        # Linear Regression (HAR-RV extended) on exact same feature subset
        lin = LinearRegression()
        lin.fit(df.loc[train_mask, cols].values, df.loc[train_mask, "target_vol_next"].values)
        lin_pred = np.clip(lin.predict(df.loc[test_dates, cols].values), 1e-5, None)
        l_rmse, l_mae, l_qlike = eval_metrics(y_test, lin_pred)

        rows.append({
            "Stage": stage_name,
            "Feats": len(cols),
            "Linear RMSE": round(l_rmse, 5),
            "BiGRU RMSE": round(g_rmse, 5),
            "Diff (BiGRU-Lin)": round(g_rmse - l_rmse, 5),
            "Linear QLIKE": round(l_qlike, 5),
            "BiGRU QLIKE": round(g_qlike, 5),
        })
        print(f"{stage_name:<28} | Lin RMSE: {l_rmse:.5f} | BiGRU RMSE: {g_rmse:.5f} | Diff: {g_rmse - l_rmse:+.5f}")

    res_df = pd.DataFrame(rows).set_index("Stage")
    print("\n" + res_df.to_string())


def run_regime_breakdown(df):
    print("\n" + "=" * 72)
    print("TEST 3: ERROR BREAKDOWN BY ACTUAL MARKET REGIME (Test Set: 2024–2026)")
    print("=" * 72)
    if not PRED_PATH.exists():
        print(f"Missing {PRED_PATH}. Skipping regime breakdown.")
        return

    pred_df = pd.read_parquet(PRED_PATH)

    # Fit standard HAR-RV for direct apples-to-apples comparison
    train_mask = df.index <= pd.Timestamp(TRAIN_END)
    har_cols = ["vol_gk", "rv_5d", "rv_10d", "rv_21d"]
    har = LinearRegression()
    har.fit(df.loc[train_mask, har_cols].values, df.loc[train_mask, "target_vol_next"].values)
    pred_df["har_vol"] = np.clip(har.predict(df.loc[pred_df.index, har_cols].values), 1e-5, None)

    regime_names = {0: "Calm (0)", 1: "Normal (1)", 2: "Stressed (2)"}
    rows = []
    for r_id, r_name in regime_names.items():
        sub = pred_df[pred_df["target_regime"] == r_id]
        y = sub["target_vol_next"].values
        garch_rmse, _, garch_q = eval_metrics(y, sub["garch_vol"].values)
        har_rmse, _, har_q = eval_metrics(y, sub["har_vol"].values)
        gru_rmse, _, gru_q = eval_metrics(y, sub["hybrid_vol"].values)
        rows.append({
            "Regime": r_name,
            "Days": len(sub),
            "GARCH RMSE": round(garch_rmse, 5),
            "HAR-RV RMSE": round(har_rmse, 5),
            "BiGRU RMSE": round(gru_rmse, 5),
            "BiGRU vs HAR %": round((gru_rmse - har_rmse) / har_rmse * 100, 2),
            "HAR QLIKE": round(har_q, 4),
            "BiGRU QLIKE": round(gru_q, 4),
        })

    print(pd.DataFrame(rows).set_index("Regime").to_string())


def main():
    df = pd.read_parquet(DATA_PATH)
    run_ablation(df)
    run_regime_breakdown(df)


if __name__ == "__main__":
    main()