from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, classification_report

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATA_PATH = Path("data/processed/master_with_garch.parquet")
OUT_PRED_PATH = Path("data/processed/test_predictions.parquet")
MODEL_DIR = Path("outputs")
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "best_hybrid_bigru.pt"

SEQ_LEN = 20
BATCH_SIZE = 32
EPOCHS = 60
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 10

TRAIN_END = "2021-12-31"
VAL_END = "2023-12-31"

FEATURE_COLS = [
    "log_ret", "abs_ret", "ret_sq",
    "rv_5d", "rv_10d", "rv_21d",
    "vol_parkinson", "vol_gk", "vol_yz_21d",
    "vol_ratio_20d", "vol_zscore_20d",
    "vix_close", "vix_chg", "vix_rv_spread",
    "cs_dispersion", "cs_avg_corr_21d", "cs_corr_chg_5d",
    "garch_vol", "egarch_vol", "vix_garch_spread",
]


class VolatilityDataset(Dataset):
    def __init__(self, X, garch_base, y_vol, y_regime):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.garch_base = torch.tensor(garch_base, dtype=torch.float32)
        self.y_vol = torch.tensor(y_vol, dtype=torch.float32)
        self.y_regime = torch.tensor(y_regime, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.garch_base[idx], self.y_vol[idx], self.y_regime[idx]


def make_sequences(df_scaled: np.ndarray, df_raw: pd.DataFrame, seq_len: int):
    X, garch_base, y_vol, y_regime, dates = [], [], [], [], []
    garch_vals = df_raw["garch_vol"].values
    vol_vals = df_raw["target_vol_next"].values
    reg_vals = df_raw["target_regime"].values
    idx_dates = df_raw.index

    for i in range(seq_len - 1, len(df_raw)):
        X.append(df_scaled[i - seq_len + 1 : i + 1])
        garch_base.append(garch_vals[i])
        y_vol.append(vol_vals[i])
        y_regime.append(reg_vals[i])
        dates.append(idx_dates[i])

    return (
        np.array(X),
        np.array(garch_base),
        np.array(y_vol),
        np.array(y_regime),
        pd.DatetimeIndex(dates),
    )


class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, gru_out):
        # gru_out: (batch, seq_len, hidden_dim)
        scores = self.attn(gru_out).squeeze(-1)        # (batch, seq_len)
        weights = torch.softmax(scores, dim=1)         # (batch, seq_len)
        context = torch.sum(gru_out * weights.unsqueeze(-1), dim=1)
        return context, weights


class HybridMultiTaskBiGRU(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.attention = TemporalAttention(hidden_dim * 2)
        self.dropout = nn.Dropout(dropout)

        # Residual Volatility Head (predicts delta added to garch_vol)
        self.vol_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, 1),
        )

        # Regime Classification Head (Calm / Normal / Stressed)
        self.regime_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(32, 3),
        )

    def forward(self, x, garch_base):
        out, _ = self.gru(x)
        out = self.norm(out)
        context, attn_weights = self.attention(out)
        context = self.dropout(context)

        delta_vol = self.vol_head(context).squeeze(-1)
        pred_vol = F.softplus(garch_base + delta_vol) + 1e-5
        regime_logits = self.regime_head(context)
        return pred_vol, regime_logits, attn_weights


class QLIKELoss(nn.Module):
    def forward(self, y_pred, y_true):
        eps = 1e-8
        v_true = torch.clamp(y_true, min=eps) ** 2
        v_pred = torch.clamp(y_pred, min=eps) ** 2
        return torch.mean(torch.log(v_pred) + v_true / v_pred)


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 1.5, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce_loss)
        return torch.mean(((1 - pt) ** self.gamma) * ce_loss)


def compute_qlike_np(y_true, y_pred):
    eps = 1e-8
    v_true = np.clip(y_true, eps, None) ** 2
    v_pred = np.clip(y_pred, eps, None) ** 2
    return float(np.mean(np.log(v_pred) + v_true / v_pred))


def main():
    print(f"Using device: {DEVICE}")
    df = pd.read_parquet(DATA_PATH)

    # Fit scaler STRICTLY on training dates
    train_mask = df.index <= pd.Timestamp(TRAIN_END)
    scaler = StandardScaler()
    scaler.fit(df.loc[train_mask, FEATURE_COLS].values)
    X_scaled_all = scaler.transform(df[FEATURE_COLS].values)

    X_seq, garch_seq, y_vol_seq, y_reg_seq, seq_dates = make_sequences(
        X_scaled_all, df, SEQ_LEN
    )

    tr_idx = seq_dates <= pd.Timestamp(TRAIN_END)
    va_idx = (seq_dates > pd.Timestamp(TRAIN_END)) & (seq_dates <= pd.Timestamp(VAL_END))
    te_idx = seq_dates > pd.Timestamp(VAL_END)

    print(f"Sequences -> Train: {tr_idx.sum()} | Val: {va_idx.sum()} | Test: {te_idx.sum()}")

    train_ds = VolatilityDataset(X_seq[tr_idx], garch_seq[tr_idx], y_vol_seq[tr_idx], y_reg_seq[tr_idx])
    val_ds = VolatilityDataset(X_seq[va_idx], garch_seq[va_idx], y_vol_seq[va_idx], y_reg_seq[va_idx])
    test_ds = VolatilityDataset(X_seq[te_idx], garch_seq[te_idx], y_vol_seq[te_idx], y_reg_seq[te_idx])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Class weights for imbalanced regimes
    counts = np.bincount(y_reg_seq[tr_idx], minlength=3)
    class_weights = torch.tensor(len(y_reg_seq[tr_idx]) / (3.0 * np.maximum(counts, 1)), dtype=torch.float32).to(DEVICE)

    model = HybridMultiTaskBiGRU(input_dim=len(FEATURE_COLS)).to(DEVICE)
    qlike_fn = QLIKELoss()
    focal_fn = FocalLoss(gamma=1.5, weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        tr_loss = 0.0
        for bx, bg, bv, br in train_loader:
            bx, bg, bv, br = bx.to(DEVICE), bg.to(DEVICE), bv.to(DEVICE), br.to(DEVICE)
            optimizer.zero_grad()
            pred_vol, reg_logits, _ = model(bx, bg)
            loss_vol = qlike_fn(pred_vol, bv)
            loss_reg = focal_fn(reg_logits, br)
            # Balance QLIKE + Focal Loss
            loss = loss_vol + 0.5 * loss_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            tr_loss += loss.item() * len(bx)
        tr_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, bg, bv, br in val_loader:
                bx, bg, bv, br = bx.to(DEVICE), bg.to(DEVICE), bv.to(DEVICE), br.to(DEVICE)
                pred_vol, reg_logits, _ = model(bx, bg)
                loss = qlike_fn(pred_vol, bv) + 0.5 * focal_fn(reg_logits, br)
                val_loss += loss.item() * len(bx)
        val_loss /= len(val_ds)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            patience_counter += 1

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f}")

        if patience_counter >= PATIENCE:
            print(f"Early stopping at epoch {epoch}.")
            break

    # Evaluate on Test Set
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True))
    model.eval()
    preds_vol, preds_prob, attn_list = [], [], []
    with torch.no_grad():
        for bx, bg, _, _ in test_loader:
            bx, bg = bx.to(DEVICE), bg.to(DEVICE)
            pv, rl, aw = model(bx, bg)
            preds_vol.append(pv.cpu().numpy())
            preds_prob.append(torch.softmax(rl, dim=1).cpu().numpy())
            attn_list.append(aw.cpu().numpy())

    pred_vol = np.concatenate(preds_vol)
    pred_prob = np.concatenate(preds_prob)
    pred_regime = np.argmax(pred_prob, axis=1)
    attn_weights = np.concatenate(attn_list)

    test_dates = seq_dates[te_idx]
    test_true_vol = y_vol_seq[te_idx]
    test_true_reg = y_reg_seq[te_idx]
    test_garch = df.loc[test_dates, "garch_vol"].values
    test_egarch = df.loc[test_dates, "egarch_vol"].values

    print("\n=== TEST SET COMPARISON (2024–2026) ===")
    for name, pv in [
        ("GARCH(1,1)", test_garch),
        ("EGARCH(1,1)", test_egarch),
        ("Hybrid BiGRU+Attn", pred_vol),
    ]:
        rmse = np.sqrt(np.mean((test_true_vol - pv) ** 2))
        mae = np.mean(np.abs(test_true_vol - pv))
        qlike = compute_qlike_np(test_true_vol, pv)
        print(f"{name:<18} | RMSE: {rmse:.5f} | MAE: {mae:.5f} | QLIKE: {qlike:.5f}")

    macro_f1 = f1_score(test_true_reg, pred_regime, average="macro")
    try:
        stressed_auc = roc_auc_score((test_true_reg == 2).astype(int), pred_prob[:, 2])
    except Exception:
        stressed_auc = float("nan")

    print(f"\nRegime Macro F1: {macro_f1:.4f} | Stressed ROC-AUC: {stressed_auc:.4f}")
    print(classification_report(test_true_reg, pred_regime, target_names=["Calm", "Normal", "Stressed"]))

    # Save test predictions for Step 5 (Explainability) & Step 6 (Backtest)
    out_df = pd.DataFrame(
        {
            "close": df.loc[test_dates, "close"].values,
            "log_ret": df.loc[test_dates, "log_ret"].values,
            "target_vol_next": test_true_vol,
            "target_regime": test_true_reg,
            "garch_vol": test_garch,
            "egarch_vol": test_egarch,
            "hybrid_vol": pred_vol,
            "prob_calm": pred_prob[:, 0],
            "prob_normal": pred_prob[:, 1],
            "prob_stressed": pred_prob[:, 2],
            "pred_regime": pred_regime,
        },
        index=test_dates,
    )
    out_df.to_parquet(OUT_PRED_PATH)
    np.save(MODEL_DIR / "test_attn_weights.npy", attn_weights)
    print(f"\n[DONE] Saved predictions -> {OUT_PRED_PATH}")


if __name__ == "__main__":
    main()