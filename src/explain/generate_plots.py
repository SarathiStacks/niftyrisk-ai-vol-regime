from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

PRED_PATH = Path("data/processed/test_predictions.parquet")
ATTN_PATH = Path("outputs/test_attn_weights.npy")
FIG_DIR = Path("outputs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_parquet(PRED_PATH)
    attn = np.load(ATTN_PATH)  # (N_test, seq_len=20)

    # 1. Actual vs GARCH vs Hybrid Volatility
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(df.index, df["target_vol_next"], label="Actual (Garman-Klass Next-Day)", color="gray", alpha=0.55, lw=1.0)
    ax.plot(df.index, df["garch_vol"], label="GARCH(1,1)", color="tab:orange", alpha=0.85, lw=1.3, linestyle="--")
    ax.plot(df.index, df["hybrid_vol"], label="Hybrid BiGRU + Attention", color="tab:blue", lw=1.6)
    ax.set_title("Nifty 50 Next-Day Volatility Forecast (Out-of-Sample: 2024–2026)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Annualized Volatility")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_volatility_comparison.png", dpi=200)
    plt.close()

    # 2. Nifty 50 Close overlaid with Predicted Regime Probability (Stressed)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(df.index, df["close"], color="black", lw=1.2, label="Nifty 50 Close")
    stressed_days = df[df["pred_regime"] == 2]
    ax1.scatter(stressed_days.index, stressed_days["close"], color="red", s=14, label="Predicted Stressed Day", zorder=5)
    ax1.set_title("Nifty 50 & Predicted Stressed Regimes (2024–2026)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Index Level")
    ax1.legend()

    ax2.fill_between(df.index, 0, df["prob_stressed"], color="crimson", alpha=0.45, label="P(Stressed)")
    ax2.axhline(0.5, color="darkred", linestyle="--", lw=0.8)
    ax2.set_ylabel("Stressed Prob")
    ax2.set_ylim(0, 1)
    ax2.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_regime_timeline.png", dpi=200)
    plt.close()

    # 3. Temporal Attention Weights (Average across all test days vs Top 20 Stressed days)
    top_stress_idx = np.argsort(df["prob_stressed"].values)[-20:]
    days_ago = np.arange(-attn.shape[1] + 1, 1)  # -19 to 0 (today)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(days_ago, attn.mean(axis=0), marker="o", label="All Test Days (avg)", color="tab:blue")
    ax.plot(days_ago, attn[top_stress_idx].mean(axis=0), marker="s", label="Top 20 Stressed Days (avg)", color="crimson")
    ax.set_title("Temporal Attention Weights Across 20-Day Lookback Window", fontsize=12, fontweight="bold")
    ax.set_xlabel("Trading Days Ago (0 = Most Recent Day)")
    ax.set_ylabel("Average Attention Weight")
    ax.set_xticks(days_ago)
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_attention_weights.png", dpi=200)
    plt.close()

    print(f"[DONE] Saved 3 diagnostic plots -> {FIG_DIR}")


if __name__ == "__main__":
    main()