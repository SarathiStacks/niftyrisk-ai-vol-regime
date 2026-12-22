from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

PRED_PATH = Path("data/processed/test_predictions.parquet")
FIG_DIR = Path("outputs/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

TARGET_VOL = 0.12     # 12% annualized target portfolio volatility
MAX_WEIGHT = 1.0      # Long-only, no leverage (0% to 100% Nifty 50)
TX_COST_BPS = 5.0     # 5 bps (0.05%) per side for Indian STT/brokerage/slippage
TRADING_DAYS = 252


def compute_metrics(returns: pd.Series, name: str):
    equity = (1 + returns).cumprod()
    total_ret = equity.iloc[-1] - 1.0
    n_years = len(returns) / TRADING_DAYS
    cagr = (equity.iloc[-1] ** (1.0 / n_years)) - 1.0
    ann_vol = returns.std() * np.sqrt(TRADING_DAYS)
    sharpe = (returns.mean() / returns.std()) * np.sqrt(TRADING_DAYS) if returns.std() > 0 else 0.0

    downside = returns[returns < 0]
    sortino = (returns.mean() / downside.std()) * np.sqrt(TRADING_DAYS) if len(downside) > 0 and downside.std() > 0 else 0.0

    running_max = equity.cummax()
    drawdown = (equity / running_max) - 1.0
    max_dd = drawdown.min()

    return {
        "Strategy": name,
        "Total Return %": total_ret * 100,
        "CAGR %": cagr * 100,
        "Ann Vol %": ann_vol * 100,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown %": max_dd * 100,
    }, equity, drawdown


def run_vol_target(df: pd.DataFrame, vol_col: str):
    # Weight chosen at close of day t based on forecast for t+1
    weights = np.clip(TARGET_VOL / np.clip(df[vol_col].values, 1e-4, None), 0.0, MAX_WEIGHT)
    # Shift weight forward by 1 day so day t+1 return is multiplied by day t decision (no look-ahead)
    weights_s = pd.Series(weights, index=df.index).shift(1).fillna(0.0)
    simple_ret = np.exp(df["log_ret"]) - 1.0

    turnover = weights_s.diff().abs().fillna(weights_s.iloc[0])
    cost = turnover * (TX_COST_BPS / 10000.0)
    strat_ret = (weights_s * simple_ret) - cost
    return strat_ret, weights_s


def main():
    df = pd.read_parquet(PRED_PATH)
    bh_ret = np.exp(df["log_ret"]) - 1.0

    garch_ret, _ = run_vol_target(df, "garch_vol")
    egarch_ret, _ = run_vol_target(df, "egarch_vol")
    hybrid_ret, hybrid_w = run_vol_target(df, "hybrid_vol")

    results = []
    equities = {}
    drawdowns = {}

    for name, rets in [
        ("Buy & Hold Nifty 50", bh_ret),
        ("GARCH(1,1) Vol-Target", garch_ret),
        ("EGARCH(1,1) Vol-Target", egarch_ret),
        ("Hybrid BiGRU+Attn Vol-Target", hybrid_ret),
    ]:
        metrics, eq, dd = compute_metrics(rets, name)
        results.append(metrics)
        equities[name] = eq
        drawdowns[name] = dd

    res_df = pd.DataFrame(results).set_index("Strategy")
    print("\n=== BACKTEST RESULTS (2024–2026 | Target Vol=12% | Cost=5 bps) ===")
    print(res_df.round(3).to_string())

    # Plot Equity Curves & Drawdowns
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for name, eq in equities.items():
        lw = 2.0 if "Hybrid" in name else 1.3
        ls = "--" if "GARCH" in name else "-"
        ax1.plot(eq.index, eq.values, label=name, lw=lw, linestyle=ls)
    ax1.set_title("Volatility-Targeting Strategy: Equity Curve (₹1 invested in 2024)", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Portfolio Value")
    ax1.legend()

    for name, dd in drawdowns.items():
        lw = 1.8 if "Hybrid" in name else 1.1
        ls = "--" if "GARCH" in name else "-"
        ax2.plot(dd.index, dd.values * 100, label=name, lw=lw, linestyle=ls)
    ax2.set_title("Drawdown Comparison (%)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_backtest_equity_drawdown.png", dpi=200)
    plt.close()

    # Print latest actionable recommendation
    latest_date = df.index[-1].strftime("%Y-%m-%d")
    latest_vol = df["hybrid_vol"].iloc[-1] * 100
    latest_w = hybrid_w.iloc[-1] * 100
    latest_reg = ["Calm", "Normal", "Stressed"][int(df["pred_regime"].iloc[-1])]
    print(f"\n=== LATEST SIGNAL ({latest_date}) ===")
    print(f"Forecasted Volatility: {latest_vol:.2f}% annualized")
    print(f"Predicted Regime:      {latest_reg} (Stressed Prob: {df['prob_stressed'].iloc[-1]*100:.1f}%)")
    print(f"Recommended Exposure:  {latest_w:.1f}% Nifty 50 / {100 - latest_w:.1f}% Cash")
    print(f"\n[DONE] Saved backtest chart -> {FIG_DIR / '04_backtest_equity_drawdown.png'}")


if __name__ == "__main__":
    main()