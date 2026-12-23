from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from scipy import stats

DATA_PATH = Path("data/processed/master_with_garch.parquet")
PRED_PATH = Path("data/processed/test_predictions.parquet")
TRAIN_END = "2021-12-31"

FEATURE_COLS = [
    "log_ret", "abs_ret", "ret_sq",
    "rv_5d", "rv_10d", "rv_21d",
    "vol_parkinson", "vol_gk", "vol_yz_21d",
    "vol_ratio_20d", "vol_zscore_20d",
    "vix_close", "vix_chg", "vix_rv_spread",
    "cs_dispersion", "cs_avg_corr_21d", "cs_corr_chg_5d",
    "garch_vol", "egarch_vol", "vix_garch_spread",
]


def qlike_loss_vec(y_true, y_pred):
    eps = 1e-8
    v_true = np.clip(y_true, eps, None) ** 2
    v_pred = np.clip(y_pred, eps, None) ** 2
    return np.log(v_pred) + v_true / v_pred


def dm_test(y_true, pred_model, pred_bench, loss="se"):
    """
    Two-sided Diebold-Mariano test (h=1).
    Negative DM stat => pred_model has LOWER loss than pred_bench.
    """
    if loss == "se":
        d = (y_true - pred_model) ** 2 - (y_true - pred_bench) ** 2
    elif loss == "qlike":
        d = qlike_loss_vec(y_true, pred_model) - qlike_loss_vec(y_true, pred_bench)
    else:
        raise ValueError("loss must be 'se' or 'qlike'")

    T = len(d)
    d_mean = np.mean(d)
    var_d = np.var(d, ddof=0)
    dm_stat = d_mean / np.sqrt(var_d / T)
    p_value = 2.0 * (1.0 - stats.norm.cdf(np.abs(dm_stat)))
    return float(dm_stat), float(p_value)


def main():
    df = pd.read_parquet(DATA_PATH)
    pred_df = pd.read_parquet(PRED_PATH)

    train = df.loc[:TRAIN_END]
    test_dates = pred_df.index

    # Fit Full-Feature Linear OLS (all 20 features) on train only
    lin = LinearRegression()
    lin.fit(train[FEATURE_COLS].values, train["target_vol_next"].values)
    lin_pred = np.clip(lin.predict(df.loc[test_dates, FEATURE_COLS].values), 1e-5, None)

    y_test = pred_df["target_vol_next"].values
    bigru_pred = pred_df["hybrid_vol"].values

    lin_rmse = np.sqrt(np.mean((y_test - lin_pred) ** 2))
    lin_mae = np.mean(np.abs(y_test - lin_pred))
    lin_qlike = np.mean(qlike_loss_vec(y_test, lin_pred))

    print("=== FULL-FEATURE LINEAR (20 feats) ROW FOR MAIN TABLE ===")
    print(f"Linear OLS (Full 20) | RMSE: {lin_rmse:.5f} | MAE: {lin_mae:.5f} | QLIKE: {lin_qlike:.5f}")

    dm_se, p_se = dm_test(y_test, bigru_pred, lin_pred, loss="se")
    dm_ql, p_ql = dm_test(y_test, bigru_pred, lin_pred, loss="qlike")

    print("\n=== DIEBOLD-MARIANO TEST: BiGRU+Attn vs. Full-Feature Linear OLS ===")
    print(f"RMSE (SE) : DM = {dm_se:+.3f} | p = {p_se:.4f} | {'SIGNIFICANT (p<0.05)' if p_se < 0.05 else 'NOT significant (p>=0.05)'}")
    print(f"QLIKE     : DM = {dm_ql:+.3f} | p = {p_ql:.4f} | {'SIGNIFICANT (p<0.05)' if p_ql < 0.05 else 'NOT significant (p>=0.05)'}")
    print("(Negative DM stat means BiGRU+Attn has lower loss than Full-Feature Linear OLS.)")


if __name__ == "__main__":
    main()