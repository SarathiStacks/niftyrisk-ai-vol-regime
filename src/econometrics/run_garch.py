from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from arch import arch_model

warnings.filterwarnings("ignore")

PROCESSED_DIR = Path("data/processed")
IN_PATH = PROCESSED_DIR / "master_features.parquet"
OUT_PATH = PROCESSED_DIR / "master_with_garch.parquet"

ROLLING_WINDOW = 500   # ~2 trading years of history per fit
REFIT_EVERY = 20       # Refit parameters monthly (every 20 trading days) for speed
TRADING_DAYS = 252


def compute_qlike(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Quasi-Likelihood loss on annualized variance (penalizes under-prediction heavily)."""
    eps = 1e-8
    v_true = np.clip(y_true, eps, None) ** 2
    v_pred = np.clip(y_pred, eps, None) ** 2
    return float(np.mean(np.log(v_pred) + v_true / v_pred))


def rolling_garch_forecast(
    returns_pct: np.ndarray,
    vol_type: str = "GARCH",
    window: int = ROLLING_WINDOW,
    refit_every: int = REFIT_EVERY,
) -> np.ndarray:
    """
    Strictly out-of-sample 1-step-ahead volatility forecasts (annualized decimal).
    At index i, only data from [i - window : i] is used to forecast volatility at i+1.
    """
    n = len(returns_pct)
    forecasts = np.full(n, np.nan)
    last_res = None

    for i in range(window, n):
        train_slice = returns_pct[i - window : i]

        # Refit periodically or if no previous fit exists
        if last_res is None or (i - window) % refit_every == 0:
            try:
                am = arch_model(
                    train_slice,
                    mean="Zero",
                    vol=vol_type,
                    p=1,
                    o=0 if vol_type == "GARCH" else 1,
                    q=1,
                    dist="normal",
                )
                last_res = am.fit(disp="off", show_warning=False)
            except Exception:
                # Fallback to simple sample std if optimizer fails on a rare window
                forecasts[i] = (np.std(train_slice) / 100.0) * np.sqrt(TRADING_DAYS)
                continue

        # Generate 1-step-ahead conditional variance forecast (in %^2)
        try:
            fcast = last_res.forecast(horizon=1, reindex=False)
            daily_var_pct = fcast.variance.values[-1, 0]
            daily_vol_dec = np.sqrt(max(daily_var_pct, 1e-8)) / 100.0
            forecasts[i] = daily_vol_dec * np.sqrt(TRADING_DAYS)
        except Exception:
            forecasts[i] = (np.std(train_slice) / 100.0) * np.sqrt(TRADING_DAYS)

    return forecasts


def main():
    print("--- 1. Loading Master Features ---")
    df = pd.read_parquet(IN_PATH)
    rets_pct = (df["log_ret"].values) * 100.0

    print(f"--- 2. Running Rolling GARCH(1,1) (window={ROLLING_WINDOW}, refit={REFIT_EVERY}d) ---")
    df["garch_vol"] = rolling_garch_forecast(rets_pct, vol_type="GARCH")

    print(f"--- 3. Running Rolling EGARCH(1,1) (window={ROLLING_WINDOW}, refit={REFIT_EVERY}d) ---")
    df["egarch_vol"] = rolling_garch_forecast(rets_pct, vol_type="EGARCH")

    # Drop the initial warm-up window where GARCH has no forecast
    df_out = df.dropna(subset=["garch_vol", "egarch_vol"]).copy()

    # Add spread features: how much implied VIX disagrees with GARCH
    df_out["vix_garch_spread"] = df_out["vix_close"] - df_out["garch_vol"]
    df_out["garch_residual_target"] = df_out["target_vol_next"] - df_out["garch_vol"]

    df_out.to_parquet(OUT_PATH)
    print(f"\n[DONE] Saved {len(df_out)} rows x {df_out.shape[1]} columns -> {OUT_PATH}")

    # Evaluate baseline on the Test Split (2024-01-01 onwards)
    test_df = df_out.loc["2024-01-01":]
    if not test_df.empty:
        y = test_df["target_vol_next"].values
        g = test_df["garch_vol"].values
        eg = test_df["egarch_vol"].values

        print("\n=== BENCHMARK SCORES TO BEAT (Test Set: 2024–2026) ===")
        for name, pred in [("GARCH(1,1)", g), ("EGARCH(1,1)", eg)]:
            rmse = np.sqrt(np.mean((y - pred) ** 2))
            mae = np.mean(np.abs(y - pred))
            qlike = compute_qlike(y, pred)
            print(f"{name:<12} | RMSE: {rmse:.5f} | MAE: {mae:.5f} | QLIKE: {qlike:.5f}")


if __name__ == "__main__":
    main()