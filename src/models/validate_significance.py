from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from scipy import stats

# Import your existing model, dataset, and losses cleanly
import sys
sys.path.append(str(Path(__file__).resolve().parent))
from train_hybrid_bigru import (
    DATA_PATH, SEQ_LEN, BATCH_SIZE, EPOCHS, LR, WEIGHT_DECAY, PATIENCE,
    TRAIN_END, VAL_END, FEATURE_COLS, DEVICE,
    VolatilityDataset, make_sequences, HybridMultiTaskBiGRU,
    QLIKELoss, FocalLoss, compute_qlike_np
)

SEEDS = [42, 100, 2024, 7, 99]
HAR_FEATURES = ["vol_gk", "rv_5d", "rv_10d", "rv_21d"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def diebold_mariano_test(y_true, pred_model, pred_bench, loss="se", h=1):
    """
    Two-sided Diebold-Mariano test comparing model vs benchmark forecast errors.
    Loss differential d_t = L(e_model) - L(e_bench).
      - Negative DM stat => model has LOWER error than benchmark.
      - p < 0.05 => statistically significant difference at 5% level.
    """
    e1 = y_true - pred_model
    e2 = y_true - pred_bench
    if loss == "se":
        d = e1 ** 2 - e2 ** 2
    elif loss == "ae":
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError("loss must be 'se' or 'ae'")

    T = len(d)
    d_mean = np.mean(d)
    d_centered = d - d_mean

    # Autocovariance (for h=1, lag=0 variance; uses Bartlett weights if h>1)
    gamma0 = np.dot(d_centered, d_centered) / T
    var_d = gamma0
    for k in range(1, h):
        gamma_k = np.dot(d_centered[k:], d_centered[:-k]) / T
        var_d += 2.0 * (1.0 - k / h) * gamma_k

    dm_stat = d_mean / np.sqrt(var_d / T)
    p_value = 2.0 * (1.0 - stats.norm.cdf(np.abs(dm_stat)))
    return float(dm_stat), float(p_value)


def train_and_eval_one_seed(seed, df, X_seq, garch_seq, y_vol_seq, y_reg_seq, tr_idx, va_idx, te_idx):
    set_seed(seed)

    train_ds = VolatilityDataset(X_seq[tr_idx], garch_seq[tr_idx], y_vol_seq[tr_idx], y_reg_seq[tr_idx])
    val_ds = VolatilityDataset(X_seq[va_idx], garch_seq[va_idx], y_vol_seq[va_idx], y_reg_seq[va_idx])
    test_ds = VolatilityDataset(X_seq[te_idx], garch_seq[te_idx], y_vol_seq[te_idx], y_reg_seq[te_idx])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    counts = np.bincount(y_reg_seq[tr_idx], minlength=3)
    class_weights = torch.tensor(len(y_reg_seq[tr_idx]) / (3.0 * np.maximum(counts, 1)), dtype=torch.float32).to(DEVICE)

    model = HybridMultiTaskBiGRU(input_dim=len(FEATURE_COLS)).to(DEVICE)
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
    return np.concatenate(preds)


def main():
    df = pd.read_parquet(DATA_PATH)
    train_mask = df.index <= pd.Timestamp(TRAIN_END)

    scaler = StandardScaler()
    scaler.fit(df.loc[train_mask, FEATURE_COLS].values)
    X_scaled = scaler.transform(df[FEATURE_COLS].values)

    X_seq, garch_seq, y_vol_seq, y_reg_seq, seq_dates = make_sequences(X_scaled, df, SEQ_LEN)
    tr_idx = seq_dates <= pd.Timestamp(TRAIN_END)
    va_idx = (seq_dates > pd.Timestamp(TRAIN_END)) & (seq_dates <= pd.Timestamp(VAL_END))
    te_idx = seq_dates > pd.Timestamp(VAL_END)

    test_dates = seq_dates[te_idx]
    y_test = y_vol_seq[te_idx]

    # 1. Fit HAR-RV on exact same train/test dates
    har = LinearRegression()
    har.fit(df.loc[train_mask, HAR_FEATURES].values, df.loc[train_mask, "target_vol_next"].values)
    har_pred = np.clip(har.predict(df.loc[test_dates, HAR_FEATURES].values), 1e-5, None)
    har_rmse = np.sqrt(np.mean((y_test - har_pred) ** 2))
    har_mae = np.mean(np.abs(y_test - har_pred))
    har_qlike = compute_qlike_np(y_test, har_pred)

    # 2. Run 5-seed BiGRU + Attention
    rmses, maes, qlikes = [], [], []
    all_preds = []
    print(f"Running 5-seed validation on {DEVICE} ({len(y_test)} test days)...\n")
    for s in SEEDS:
        pv = train_and_eval_one_seed(s, df, X_seq, garch_seq, y_vol_seq, y_reg_seq, tr_idx, va_idx, te_idx)
        rmse = np.sqrt(np.mean((y_test - pv) ** 2))
        mae = np.mean(np.abs(y_test - pv))
        qlike = compute_qlike_np(y_test, pv)
        rmses.append(rmse)
        maes.append(mae)
        qlikes.append(qlike)
        all_preds.append(pv)
        print(f"Seed {s:<4} | RMSE: {rmse:.5f} | MAE: {mae:.5f} | QLIKE: {qlike:.5f}")

    # Average ensemble prediction across the 5 seeds
    mean_pred = np.mean(all_preds, axis=0)

    print("\n=== 5-SEED STABILITY SUMMARY ===")
    print(f"HAR-RV (Baseline)  | RMSE: {har_rmse:.5f} | MAE: {har_mae:.5f} | QLIKE: {har_qlike:.5f}")
    print(f"BiGRU+Attn (Mean)  | RMSE: {np.mean(rmses):.5f} ± {np.std(rmses):.5f} | MAE: {np.mean(maes):.5f} ± {np.std(maes):.5f} | QLIKE: {np.mean(qlikes):.5f} ± {np.std(qlikes):.5f}")

    # 3. Diebold-Mariano Test (5-seed mean prediction vs HAR-RV)
    dm_se, p_se = diebold_mariano_test(y_test, mean_pred, har_pred, loss="se", h=1)
    dm_ae, p_ae = diebold_mariano_test(y_test, mean_pred, har_pred, loss="ae", h=1)

    print("\n=== DIEBOLD-MARIANO TEST: BiGRU+Attn (5-Seed Mean) vs. HAR-RV ===")
    print(f"Squared Error (RMSE): DM = {dm_se:+.3f} | p-value = {p_se:.4f} | {'SIGNIFICANT (p<0.05)' if p_se < 0.05 else 'NOT significant (p>=0.05)'}")
    print(f"Absolute Error (MAE): DM = {dm_ae:+.3f} | p-value = {p_ae:.4f} | {'SIGNIFICANT (p<0.05)' if p_ae < 0.05 else 'NOT significant (p>=0.05)'}")
    print("(Note: Negative DM stat means BiGRU+Attn has lower error than HAR-RV.)")


if __name__ == "__main__":
    main()