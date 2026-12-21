from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
CONSTITUENTS_DIR = RAW_DIR / "constituents"
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_END_DATE = "2021-12-31"
TRADING_DAYS = 252


def load_ohlcv_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["Open", "High", "Low", "Close"])


def compute_parkinson(df: pd.DataFrame) -> pd.Series:
    hl = np.log(df["High"] / df["Low"])
    var = (hl ** 2) / (4.0 * np.log(2.0))
    return np.sqrt(var * TRADING_DAYS)


def compute_garman_klass(df: pd.DataFrame) -> pd.Series:
    hl = np.log(df["High"] / df["Low"])
    co = np.log(df["Close"] / df["Open"])
    var = 0.5 * (hl ** 2) - (2.0 * np.log(2.0) - 1.0) * (co ** 2)
    return np.sqrt(np.clip(var, 0, None) * TRADING_DAYS)


def compute_yang_zhang(df: pd.DataFrame, window: int = 21) -> pd.Series:
    log_ho = np.log(df["High"] / df["Open"])
    log_lo = np.log(df["Low"] / df["Open"])
    log_co = np.log(df["Close"] / df["Open"])
    log_oc = np.log(df["Open"] / df["Close"].shift(1))

    rs_var = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)
    open_var = log_oc.rolling(window).var()
    close_var = log_co.rolling(window).var()
    rs_mean = rs_var.rolling(window).mean()

    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    yz_var = open_var + k * close_var + (1 - k) * rs_mean
    return np.sqrt(np.clip(yz_var, 0, None) * TRADING_DAYS)


def compute_cross_sectional_features(index_dates: pd.DatetimeIndex) -> pd.DataFrame:
    csv_files = sorted(CONSTITUENTS_DIR.glob("*.csv"))
    if not csv_files:
        print("[WARN] No constituent CSVs found. Skipping cross-sectional features.")
        return pd.DataFrame(index=index_dates)

    close_dict = {}
    for f in csv_files:
        try:
            cdf = load_ohlcv_csv(f)
            close_dict[f.stem] = cdf["Close"]
        except Exception:
            continue

    closes = pd.DataFrame(close_dict).reindex(index_dates).ffill()
    # Keep stocks with at least 80% valid history
    closes = closes.dropna(axis=1, thresh=int(len(closes) * 0.8))
    rets = np.log(closes / closes.shift(1))

    cs = pd.DataFrame(index=index_dates)
    cs["cs_dispersion"] = rets.std(axis=1) * np.sqrt(TRADING_DAYS)

    # Rolling 21-day average pairwise correlation (sampled cleanly for speed)
    avg_corrs = []
    window = 21
    for i in range(len(rets)):
        if i < window:
            avg_corrs.append(np.nan)
            continue
        sub = rets.iloc[i - window : i].dropna(axis=1)
        if sub.shape[1] < 5:
            avg_corrs.append(np.nan)
            continue
        corr_mat = sub.corr().values
        upper_idx = np.triu_indices_from(corr_mat, k=1)
        avg_corrs.append(np.nanmean(corr_mat[upper_idx]))

    cs["cs_avg_corr_21d"] = avg_corrs
    cs["cs_corr_chg_5d"] = cs["cs_avg_corr_21d"].diff(5)
    print(f"[OK] Computed cross-sectional features using {closes.shape[1]} stocks.")
    return cs


def main():
    print("--- 1. Loading Core Indices ---")
    nifty = load_ohlcv_csv(RAW_DIR / "nifty50_index.csv")
    vix = load_ohlcv_csv(RAW_DIR / "india_vix.csv")

    df = pd.DataFrame(index=nifty.index)
    df["close"] = nifty["Close"]
    df["log_ret"] = np.log(nifty["Close"] / nifty["Close"].shift(1))
    df["abs_ret"] = df["log_ret"].abs()
    df["ret_sq"] = df["log_ret"] ** 2

    # Rolling Realized Volatility (annualized)
    for w in [5, 10, 21]:
        df[f"rv_{w}d"] = df["log_ret"].rolling(w).std() * np.sqrt(TRADING_DAYS)

    # Range-based Volatility Estimators
    df["vol_parkinson"] = compute_parkinson(nifty)
    df["vol_gk"] = compute_garman_klass(nifty)
    df["vol_yz_21d"] = compute_yang_zhang(nifty, window=21)

    # Volume features (guard against 0-volume index days)
    vol = nifty["Volume"].replace(0, np.nan)
    vol_ma20 = vol.rolling(20).mean()
    vol_std20 = vol.rolling(20).std()
    df["vol_ratio_20d"] = (vol / vol_ma20).fillna(1.0)
    df["vol_zscore_20d"] = ((vol - vol_ma20) / vol_std20).fillna(0.0)

    # India VIX features
    vix_aligned = vix["Close"].reindex(df.index).ffill()
    df["vix_close"] = vix_aligned / 100.0  # decimal annualized (e.g., 15.0 -> 0.15)
    df["vix_chg"] = df["vix_close"].diff()
    df["vix_rv_spread"] = df["vix_close"] - df["rv_21d"]

    print("--- 2. Computing Cross-Sectional Stress Signals ---")
    cs = compute_cross_sectional_features(df.index)
    df = df.join(cs)

    print("--- 3. Building Leakage-Free Targets (t+1) ---")
    # Next-day realized volatility target (Garman-Klass smoothed slightly or raw next-day)
    df["target_vol_next"] = df["vol_gk"].shift(-1)

    # Fit regime quantile thresholds STRICTLY on the training set
    train_mask = df.index <= pd.Timestamp(TRAIN_END_DATE)
    q33, q67 = df.loc[train_mask, "target_vol_next"].quantile([0.33, 0.67]).values
    print(f"[OK] Train-set regime thresholds -> Calm <= {q33:.4f} | Normal <= {q67:.4f} | Stressed > {q67:.4f}")

    def assign_regime(v):
        if pd.isna(v):
            return np.nan
        if v <= q33:
            return 0  # Calm
        elif v <= q67:
            return 1  # Normal
        return 2      # Stressed

    df["target_regime"] = df["target_vol_next"].apply(assign_regime)

    # Drop rows with NaN from rolling windows or the final t+1 shift
    df_clean = df.dropna().copy()
    df_clean["target_regime"] = df_clean["target_regime"].astype(int)

    out_path = PROCESSED_DIR / "master_features.parquet"
    df_clean.to_parquet(out_path)
    print(f"\n[DONE] Saved {len(df_clean)} rows x {df_clean.shape[1]} columns -> {out_path}")
    print("\nRegime distribution:")
    print(df_clean["target_regime"].value_counts().sort_index().rename({0: "Calm", 1: "Normal", 2: "Stressed"}))


if __name__ == "__main__":
    main()