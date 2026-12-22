from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="NiftyRisk-AI | Quantitative Risk Terminal",
    page_icon="📈",
    layout="wide",
)

# Subtle dark-desk CSS styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 10px;
        padding: 12px 16px;
    }
    .regime-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PRED_PATH = Path("data/processed/test_predictions.parquet")
ATTN_PATH = Path("outputs/test_attn_weights.npy")
TRADING_DAYS = 252


@st.cache_data
def load_data():
    df = pd.read_parquet(PRED_PATH)
    attn = np.load(ATTN_PATH) if ATTN_PATH.exists() else None
    return df, attn


def compute_qlike(y_true, y_pred):
    eps = 1e-8
    v_true = np.clip(y_true, eps, None) ** 2
    v_pred = np.clip(y_pred, eps, None) ** 2
    return float(np.mean(np.log(v_pred) + v_true / v_pred))


def run_vol_target(df: pd.DataFrame, vol_col: str, target_vol: float, cost_bps: float, cash_yield_ann: float):
    w = np.clip(target_vol / np.clip(df[vol_col].values, 1e-4, None), 0.0, 1.0)
    w_s = pd.Series(w, index=df.index).shift(1).fillna(0.0)
    simple_ret = np.exp(df["log_ret"]) - 1.0
    daily_cash_ret = (1.0 + cash_yield_ann) ** (1.0 / TRADING_DAYS) - 1.0

    turnover = w_s.diff().abs().fillna(w_s.iloc[0])
    cost = turnover * (cost_bps / 10000.0)
    strat_ret = (w_s * simple_ret) + ((1.0 - w_s) * daily_cash_ret) - cost
    return strat_ret, w_s


def compute_metrics(returns: pd.Series, name: str):
    eq = (1.0 + returns).cumprod()
    total_ret = (eq.iloc[-1] - 1.0) * 100.0
    n_years = max(len(returns) / TRADING_DAYS, 1e-6)
    cagr = (eq.iloc[-1] ** (1.0 / n_years) - 1.0) * 100.0
    ann_vol = returns.std() * np.sqrt(TRADING_DAYS) * 100.0
    sharpe = (returns.mean() / returns.std()) * np.sqrt(TRADING_DAYS) if returns.std() > 0 else 0.0
    down = returns[returns < 0]
    sortino = (returns.mean() / down.std()) * np.sqrt(TRADING_DAYS) if len(down) > 0 and down.std() > 0 else 0.0
    dd = (eq / eq.cummax() - 1.0) * 100.0
    return {
        "Strategy": name,
        "Total Return (%)": round(total_ret, 2),
        "CAGR (%)": round(cagr, 2),
        "Ann Vol (%)": round(ann_vol, 2),
        "Sharpe": round(sharpe, 3),
        "Sortino": round(sortino, 3),
        "Max Drawdown (%)": round(dd.min(), 2),
    }, eq, dd


def main():
    if not PRED_PATH.exists():
        st.error(f"Missing `{PRED_PATH}`. Please run Steps 1–4 first.")
        return

    df_full, attn_full = load_data()

    # ---------------- Sidebar Controls ----------------
    st.sidebar.title("Control Panel")
    st.sidebar.caption("Adjust risk parameters to simulate live trading scenarios.")

    target_vol = st.sidebar.slider("Target Annualized Volatility (%)", 6, 25, 12) / 100.0
    cost_bps = st.sidebar.slider("Transaction Cost (bps per side)", 0, 20, 5)
    cash_yield = st.sidebar.slider("Idle Cash Yield (% p.a., Liquid Fund)", 0.0, 8.0, 0.0, step=0.5) / 100.0

    st.sidebar.divider()
    st.sidebar.subheader("Position Sizing Calculator")
    capital = st.sidebar.number_input("Trading Capital (₹)", min_value=10000, max_value=100000000, value=100000, step=10000)

    st.sidebar.divider()
    st.sidebar.subheader("Backtest Date Range")
    min_d, max_d = df_full.index.min().date(), df_full.index.max().date()
    date_range = st.sidebar.date_input("Select window", value=(min_d, max_d), min_value=min_d, max_value=max_d)

    if isinstance(date_range, tuple) and len(date_range) == 2:
        mask = (df_full.index.date >= date_range[0]) & (df_full.index.date <= date_range[1])
    else:
        mask = np.ones(len(df_full), dtype=bool)

    df = df_full.loc[mask].copy()
    attn = attn_full[mask] if attn_full is not None and len(attn_full) == len(df_full) else None

    if len(df) < 10:
        st.warning("Please select a wider date range (at least 10 trading days).")
        return

    # ---------------- Header & Latest Signal ----------------
    latest = df_full.iloc[-1]
    latest_date = df_full.index[-1].strftime("%Y-%m-%d")
    latest_vol = float(latest["hybrid_vol"])
    reg_id = int(latest["pred_regime"])
    reg_name, reg_color = [("Calm", "#2ecc71"), ("Normal", "#f39c12"), ("Stressed", "#e74c3c")][reg_id]
    latest_w = min(target_vol / max(latest_vol, 1e-4), 1.0)

    # Expected 1-day 1-sigma swing in ₹
    daily_vol = latest_vol / np.sqrt(TRADING_DAYS)
    nifty_alloc = capital * latest_w
    cash_alloc = capital * (1.0 - latest_w)
    one_day_risk_rs = nifty_alloc * daily_vol

    st.title("NiftyRisk-AI: Quantitative Volatility & Regime Terminal")
    st.markdown(
        f"Hybrid **GARCH(1,1) + BiGRU-Attention** | Latest Signal: **{latest_date}** &nbsp; "
        f"<span class='regime-badge' style='background:{reg_color}22; color:{reg_color}; border:1px solid {reg_color};'>"
        f"● {reg_name.upper()} REGIME</span>",
        unsafe_allow_html=True,
    )
    st.write("")

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Forecasted Vol (Ann.)", f"{latest_vol * 100:.2f}%")
        st.caption(f"±{daily_vol * 100:.2f}% / day")
    with c2:
        st.metric("P(Stressed Regime)", f"{latest['prob_stressed'] * 100:.1f}%")
    with c3:
        st.metric("Nifty 50 Exposure", f"{latest_w * 100:.1f}%")
        st.caption(f"₹{nifty_alloc:,.0f}")
    with c4:
        st.metric("Cash / Liquid Fund", f"{(1 - latest_w) * 100:.1f}%")
        st.caption(f"₹{cash_alloc:,.0f}")
    with c5:
        st.metric("Est. 1-Day Risk (1σ)", f"₹{one_day_risk_rs:,.0f}")
        st.caption("On invested capital")

    st.write("")

    # ---------------- Interactive Tabs ----------------
    tab1, tab2, tab3 = st.tabs(["📊 Backtest & Exposure", "📈 Volatility Forecast", "🚨 Regimes & Attention"])

    # ---- TAB 1: Backtest ----
    with tab1:
        bh_ret = np.exp(df["log_ret"]) - 1.0
        garch_ret, _ = run_vol_target(df, "garch_vol", target_vol, cost_bps, cash_yield)
        egarch_ret, _ = run_vol_target(df, "egarch_vol", target_vol, cost_bps, cash_yield)
        hybrid_ret, hybrid_w = run_vol_target(df, "hybrid_vol", target_vol, cost_bps, cash_yield)

        rows, equities, drawdowns = [], {}, {}
        for name, rets in [
            ("Buy & Hold Nifty 50", bh_ret),
            ("Hybrid BiGRU+Attn Vol-Target", hybrid_ret),
            ("GARCH(1,1) Vol-Target", garch_ret),
            ("EGARCH(1,1) Vol-Target", egarch_ret),
        ]:
            m, eq, dd = compute_metrics(rets, name)
            rows.append(m)
            equities[name] = eq
            drawdowns[name] = dd

        fig_bt = make_subplots(
            rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.06,
            row_heights=[0.50, 0.28, 0.22],
            subplot_titles=("Equity Curve (₹1 Invested)", "Drawdown (%)", "Hybrid Model Nifty 50 Exposure (%)"),
        )
        colors = {
            "Buy & Hold Nifty 50": "#4da6ff",
            "Hybrid BiGRU+Attn Vol-Target": "#ff6b6b",
            "GARCH(1,1) Vol-Target": "#2ecc71",
            "EGARCH(1,1) Vol-Target": "#f1c40f",
        }
        for name in equities:
            fig_bt.add_trace(
                go.Scatter(x=equities[name].index, y=equities[name], name=name, line=dict(color=colors[name], width=2 if "Hybrid" in name else 1.4)),
                row=1, col=1,
            )
            fig_bt.add_trace(
                go.Scatter(x=drawdowns[name].index, y=drawdowns[name], name=name, showlegend=False, line=dict(color=colors[name], width=1.4)),
                row=2, col=1,
            )
        fig_bt.add_trace(
            go.Scatter(x=hybrid_w.index, y=hybrid_w * 100, name="Nifty % Weight", fill="tozeroy", line=dict(color="#ff6b6b", width=1.2), showlegend=False),
            row=3, col=1,
        )
        fig_bt.update_layout(height=700, hovermode="x unified", margin=dict(t=40, b=20))
        st.plotly_chart(fig_bt, use_container_width=True)

        st.subheader("Live Performance Summary")
        metrics_df = pd.DataFrame(rows).set_index("Strategy")
        st.dataframe(metrics_df, use_container_width=True)

        st.download_button(
            "Download Backtest Signals (CSV)",
            data=df.to_csv().encode("utf-8"),
            file_name="niftyrisk_signals.csv",
            mime="text/csv",
        )

    # ---- TAB 2: Volatility Forecast ----
    with tab2:
        y = df["target_vol_next"].values
        m_cols = st.columns(3)
        for col, label, pred in zip(
            m_cols,
            ["GARCH(1,1)", "EGARCH(1,1)", "Hybrid BiGRU+Attn"],
            [df["garch_vol"].values, df["egarch_vol"].values, df["hybrid_vol"].values],
        ):
            rmse = np.sqrt(np.mean((y - pred) ** 2))
            qlike = compute_qlike(y, pred)
            col.metric(f"{label} RMSE", f"{rmse:.5f}", f"QLIKE: {qlike:.4f}", delta_color="off")

        fig_vol = go.Figure()
        fig_vol.add_trace(go.Scatter(x=df.index, y=df["target_vol_next"] * 100, name="Actual (Garman-Klass)", line=dict(color="gray", width=1)))
        fig_vol.add_trace(go.Scatter(x=df.index, y=df["garch_vol"] * 100, name="GARCH(1,1)", line=dict(color="#f39c12", dash="dash")))
        fig_vol.add_trace(go.Scatter(x=df.index, y=df["egarch_vol"] * 100, name="EGARCH(1,1)", line=dict(color="#2ecc71", dash="dot")))
        fig_vol.add_trace(go.Scatter(x=df.index, y=df["hybrid_vol"] * 100, name="Hybrid BiGRU+Attn", line=dict(color="#4da6ff", width=2)))
        fig_vol.update_layout(yaxis_title="Annualized Volatility (%)", height=480, hovermode="x unified")
        st.plotly_chart(fig_vol, use_container_width=True)

    # ---- TAB 3: Regimes & Attention ----
    with tab3:
        fig_reg = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
            row_heights=[0.6, 0.4],
            subplot_titles=("Nifty 50 Index with Stressed Regime Alerts", "Regime Probability Distribution"),
        )
        fig_reg.add_trace(go.Scatter(x=df.index, y=df["close"], name="Nifty 50 Close", line=dict(color="white", width=1.4)), row=1, col=1)
        st_days = df[df["pred_regime"] == 2]
        fig_reg.add_trace(go.Scatter(x=st_days.index, y=st_days["close"], mode="markers", name="Stressed Alert", marker=dict(color="#e74c3c", size=6)), row=1, col=1)

        fig_reg.add_trace(go.Scatter(x=df.index, y=df["prob_calm"] * 100, name="P(Calm)", stackgroup="one", line=dict(color="#2ecc71", width=0.5)), row=2, col=1)
        fig_reg.add_trace(go.Scatter(x=df.index, y=df["prob_normal"] * 100, name="P(Normal)", stackgroup="one", line=dict(color="#f39c12", width=0.5)), row=2, col=1)
        fig_reg.add_trace(go.Scatter(x=df.index, y=df["prob_stressed"] * 100, name="P(Stressed)", stackgroup="one", line=dict(color="#e74c3c", width=0.5)), row=2, col=1)
        fig_reg.update_yaxes(title_text="Prob (%)", range=[0, 100], row=2, col=1)
        fig_reg.update_layout(height=580, hovermode="x unified", margin=dict(t=40, b=20))
        st.plotly_chart(fig_reg, use_container_width=True)

        if attn is not None and len(attn) > 0:
            st.subheader("Temporal Attention Weights (20-Day Lookback)")
            days_ago = np.arange(-attn.shape[1] + 1, 1)
            avg_all = attn.mean(axis=0)
            top_n = min(20, len(attn))
            top_idx = np.argsort(df["prob_stressed"].values)[-top_n:]
            avg_stress = attn[top_idx].mean(axis=0)

            fig_att = go.Figure()
            fig_att.add_trace(go.Scatter(x=days_ago, y=avg_all, mode="lines+markers", name="All Days (avg)", line=dict(color="#4da6ff")))
            fig_att.add_trace(go.Scatter(x=days_ago, y=avg_stress, mode="lines+markers", name=f"Top {top_n} Stressed Days", line=dict(color="#e74c3c")))
            fig_att.update_layout(xaxis_title="Trading Days Ago (0 = Most Recent)", yaxis_title="Attention Weight", height=360, hovermode="x unified")
            st.plotly_chart(fig_att, use_container_width=True)


if __name__ == "__main__":
    main()